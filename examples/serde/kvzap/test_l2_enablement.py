# SPDX-License-Identifier: Apache-2.0
"""Check a kvzap_heuristic L2 adapter JSON through StorageManager, without vLLM.

Run with: python -m examples.serde.kvzap.test_l2_enablement [CONFIG_JSON]
Defaults to l2_adapter_kvzap_heuristic.json at the repository root. Writes one
synthetic chunk in the multiprocess L1 layout ``[2, L, T, H * head_dim]``,
waits for it to reach ``base_path``, clears L1, prefetches it back and checks
that kept tokens are exact and pruned tokens are zero, or the mean of the
pruned tokens with ``"fill": "mean"``. Leaves one file at
``base_path``. No model, server or GPU is required.
"""

# Standard
from collections.abc import Callable
from pathlib import Path
import argparse
import json
import time
import uuid

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters.config import (
    add_l2_adapters_args,
    parse_args_to_l2_adapters_config,
)
from lmcache.v1.distributed.serde import HeuristicKVZapSerializer
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of

# Qwen2.5-32B geometry per TP=2 rank, with fewer layers to keep the check fast.
NUM_LAYERS = 8
NUM_KV_HEADS = 4
NUM_TOKENS = 256


def wait_until(predicate: Callable[[], bool], description: str) -> None:
    """Poll ``predicate`` for up to 30 seconds.

    Raises:
        TimeoutError: If the condition does not hold in time.
    """
    deadline = time.monotonic() + 30
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(0.05)


def check_l2_fs_with_kvzap(config_path: Path) -> None:
    """Round-trip one chunk through the configured fs adapter and kvzap serde.

    Raises:
        AssertionError: If a store, load or data check fails.
        ValueError: If the config is not an fs adapter with kvzap_heuristic.
    """
    adapter_spec = json.loads(config_path.read_text())
    serde_spec = adapter_spec.get("serde", {})
    if adapter_spec.get("type") != "fs" or serde_spec.get("type") != "kvzap_heuristic":
        raise ValueError("Expected an fs adapter with kvzap_heuristic serde")
    disk_path = Path(adapter_spec["base_path"]).expanduser().resolve()
    disk_path.mkdir(parents=True, exist_ok=True)
    head_dim = int(serde_spec.get("head_dim", 128))
    serializer = HeuristicKVZapSerializer(
        keep_ratio=float(serde_spec.get("keep_ratio", 0.5)),
        window_size=int(serde_spec.get("window_size", 32)),
        head_dim=head_dim,
        fill=str(serde_spec.get("fill", "zero")),
    )

    shape = torch.Size([2, NUM_LAYERS, NUM_TOKENS, NUM_KV_HEADS * head_dim])
    torch.manual_seed(0)
    original = torch.randn(shape, dtype=torch.bfloat16)
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[original.dtype])
    geometry = serializer.geometry(layout)
    raw_bytes = original.numel() * original.element_size()
    key = ObjectKey(chunk_hash=uuid.uuid4().bytes, model_name="kvzap", kv_rank=0)
    stored_file = disk_path / encode_fs_filename(key)

    parser = add_l2_adapters_args(argparse.ArgumentParser())
    l2_args = parser.parse_args(["--l2-adapter", json.dumps(adapter_spec)])
    manager = StorageManager(
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=max(128 << 20, raw_bytes * 4),
                    init_size_in_bytes=max(128 << 20, raw_bytes * 4),
                    use_lazy=False,
                    shm_name="",
                )
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            l2_adapter_config=parse_args_to_l2_adapters_config(l2_args),
            prefetch_policy="skip_l1",
        )
    )
    try:
        reserved = manager.reserve_write([key], layout)
        tensor = reserved[key].tensor
        assert tensor is not None, "L1 allocation failed"
        tensor.view(original.dtype).view(shape).copy_(original)
        manager.finish_write([key], l1_owners_of(reserved))

        wait_until(stored_file.is_file, "Serialized chunk did not reach disk")
        wait_until(
            lambda: manager.report_status()["store_controller"]["in_flight_task_count"]
            == 0,
            "Store controller did not finish",
        )
        stored = stored_file.stat().st_size
        assert stored == geometry.serialized_size, (stored, geometry)
        print(
            f"Raw chunk {raw_bytes:,} B | on-disk {stored:,} B "
            f"({stored / raw_bytes:.2%}) | kept {geometry.num_kept}/{NUM_TOKENS} "
            "tokens per (layer, head)"
        )

        manager.clear(force=True)
        spec = PrefetchTaskSpec(
            key_groups=[
                GroupedObjectKeys(keys=[key], object_group_id=0, layout_desc=layout)
            ]
        )
        handle = manager.submit_prefetch_task(spec)
        assert manager.wait_prefetch_status(handle, timeout=30), "L2 load timed out"
        result = manager.query_prefetch_status(handle)
        assert result is not None and result.l2_hit_count == 1, "Expected a disk hit"
        with manager.read_prefetched_results(
            [key], l1_owners=result.l1_owners
        ) as objects:
            assert objects is not None
            restored_tensor = objects[0].tensor
            assert restored_tensor is not None
            restored = restored_tensor.view(original.dtype).view(
                2, NUM_LAYERS, NUM_TOKENS, NUM_KV_HEADS, head_dim
            )
            source = original.view_as(restored)
            # Random vectors never equal their fill, so exact equality
            # identifies the kept tokens under either fill.
            kept = restored.eq(source).all(dim=-1)
            assert torch.all(kept[0].sum(dim=1) == geometry.num_kept), (
                "Kept values changed or wrong token count"
            )
            pruned = (~kept).unsqueeze(-1)
            if geometry.mean_fill:
                pruned_mean = (source.float() * pruned).sum(dim=2) / pruned.sum(dim=2)
                expected = pruned_mean.unsqueeze(2).expand_as(source)
                assert torch.allclose(
                    restored.float()[pruned.expand_as(source)],
                    expected[pruned.expand_as(source)],
                    rtol=1e-2,
                    atol=1e-2,
                ), "Pruned slots are not the pruned-token mean"
            else:
                assert torch.count_nonzero(restored[pruned.expand_as(source)]) == 0
        manager.finish_read_prefetched([key], l1_owners=result.l1_owners)
        print("PASS: JSON config -> kvzap serialize -> disk -> deserialize -> L1")
    finally:
        manager.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "l2_adapter_kvzap_heuristic.json",
    )
    check_l2_fs_with_kvzap(cli.parse_args().config)
