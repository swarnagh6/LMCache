# SPDX-License-Identifier: Apache-2.0
"""Tests for the ``kvzap_heuristic`` token-pruning serde.

Objects use the multiprocess L1 layouts the LMCache server builds for vLLM
chunks: split ``[2, L, T, H * D]`` and fused ``[L, T, H * 2 * D]``.
"""

# Standard
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast
import time
import uuid

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2AdapterConfig
from lmcache.v1.distributed.serde import (
    HeuristicKVZapDeserializer,
    HeuristicKVZapSerializer,
    SerdeConfig,
    create_serde_processor,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.memory_management import MemoryObj

# Test helpers
from tests.v1.distributed.utils import single_row_spec

_KEY = ObjectKey(chunk_hash=b"\x00" * 32, model_name="test", kv_rank=0)
_HEAD_DIM = 16


@dataclass
class _Obj:
    """MemoryObj stand-in exposing the accessors the serde uses."""

    tensor: torch.Tensor
    shapes: list[torch.Size]

    def get_shapes(self) -> list[torch.Size]:
        return self.shapes

    def get_dtypes(self) -> list[torch.dtype]:
        return [self.tensor.dtype]


def _kv_obj(kv: torch.Tensor) -> MemoryObj:
    return cast(MemoryObj, _Obj(tensor=kv, shapes=[kv.shape]))


def _byte_obj(size: int) -> MemoryObj:
    buf = torch.full((size,), 0xAB, dtype=torch.uint8)
    return cast(MemoryObj, _Obj(tensor=buf, shapes=[buf.shape]))


def _random_kv(
    num_layers: int,
    num_tokens: int,
    num_heads: int,
    dtype: torch.dtype,
    fused: bool = False,
) -> torch.Tensor:
    """Random KV in the split ``[2, L, T, H*D]`` or fused ``[L, T, H*2*D]`` layout."""
    torch.manual_seed(0)
    if fused:
        return torch.randn(num_layers, num_tokens, num_heads * 2 * _HEAD_DIM).to(dtype)
    return torch.randn(2, num_layers, num_tokens, num_heads * _HEAD_DIM).to(dtype)


def _as_split(kv: torch.Tensor, num_heads: int) -> torch.Tensor:
    """View any supported layout as ``[2, L, T, H, D]`` (K first)."""
    if kv.dim() == 4 and kv.shape[0] == 1:
        kv = kv.squeeze(0)
    if kv.dim() == 3:
        layers, tokens, _ = kv.shape
        return kv.view(layers, tokens, num_heads, 2, _HEAD_DIM).permute(3, 0, 1, 2, 4)
    return kv.view(*kv.shape[:3], num_heads, _HEAD_DIM)


def _round_trip(
    serializer: HeuristicKVZapSerializer, kv: torch.Tensor
) -> tuple[int, int, torch.Tensor]:
    """Serialize then deserialize ``kv``; return (estimate, written, restored)."""
    layout = MemoryLayoutDesc(shapes=[kv.shape], dtypes=[kv.dtype])
    estimate = serializer.estimate_serialized_size(layout)
    buf = _byte_obj(estimate)
    written = serializer.serialize(_kv_obj(kv), buf, _KEY)
    restored = torch.full_like(kv, 7)
    HeuristicKVZapDeserializer().deserialize(buf, _kv_obj(restored), _KEY)
    return estimate, written, restored


def _kept_mask(restored: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Per (K/V, layer, token, head): whether the vector came back non-zero."""
    return _as_split(restored, num_heads).ne(0).any(dim=-1)


def _check_mean_fill(
    original: torch.Tensor, restored: torch.Tensor, num_heads: int, num_kept: int
) -> None:
    """Assert the mean-fill contract on a restored chunk.

    Kept vectors are bit-exact, K and V keep the same tokens, every
    (layer, head) keeps ``num_kept`` tokens, and each pruned slot holds the
    mean of that (layer, head)'s pruned original vectors.
    """
    orig = _as_split(original, num_heads)
    rest = _as_split(restored, num_heads)
    kept = rest.eq(orig).all(dim=-1)
    assert torch.equal(kept[0], kept[1])
    assert torch.all(kept[0].sum(dim=1) == num_kept)
    pruned = (~kept).unsqueeze(-1)
    pruned_mean = (orig.float() * pruned).sum(dim=2) / pruned.sum(dim=2)
    expected = torch.where(
        kept.unsqueeze(-1), orig.float(), pruned_mean.unsqueeze(2).expand_as(orig)
    )
    tolerance = 1e-5 if original.dtype == torch.float32 else 1e-2
    assert torch.allclose(rest.float(), expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize(
    ("fused", "leading_singleton"),
    [(False, False), (True, False), (True, True)],
    ids=["split", "fused", "fused-singleton"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("num_tokens", [256, 100])
def test_round_trip_keeps_budget_window_and_values(
    dtype: torch.dtype, num_tokens: int, fused: bool, leading_singleton: bool
) -> None:
    """Kept vectors are bit-exact, pruned ones are zero, sizes are exact."""
    num_layers, num_heads, window = 3, 4, 32
    keep_ratio = 0.25
    kv = _random_kv(num_layers, num_tokens, num_heads, dtype, fused)
    if leading_singleton:
        kv = kv.unsqueeze(0)
    serializer = HeuristicKVZapSerializer(keep_ratio, window, _HEAD_DIM)

    estimate, written, restored = _round_trip(serializer, kv)

    assert written == estimate
    # Whole 4 KiB blocks, so the fs adapter can store and load with O_DIRECT.
    assert estimate % 4096 == 0
    kept = _kept_mask(restored, num_heads)
    # K and V share the same kept positions.
    assert torch.equal(kept[0], kept[1])
    expected_kept = int(num_tokens * keep_ratio)
    assert torch.all(kept[0].sum(dim=1) == expected_kept)
    # The recent window is clamped to the budget.
    assert torch.all(kept[0][:, -min(window, expected_kept) :, :])
    mask = kept.unsqueeze(-1).expand(-1, -1, -1, -1, _HEAD_DIM)
    kv5 = _as_split(kv, num_heads)
    restored5 = _as_split(restored, num_heads)
    assert torch.equal(restored5[mask], kv5[mask])
    assert torch.count_nonzero(restored5[~mask]) == 0
    raw = kv.numel() * kv.element_size()
    assert written < raw * (keep_ratio + 0.05)


@pytest.mark.parametrize(
    ("fused", "leading_singleton"),
    [(False, False), (True, False), (True, True)],
    ids=["split", "fused", "fused-singleton"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_tokens", [256, 100])
def test_mean_fill_restores_pruned_tokens_as_their_mean(
    dtype: torch.dtype, num_tokens: int, fused: bool, leading_singleton: bool
) -> None:
    """Mean fill keeps kept tokens exact and fills pruned slots with their mean.

    It stores one mean K and V per (layer, head) on top of the zero-fill
    payload, and stays a whole number of 4 KiB blocks.
    """
    num_layers, num_heads, window, keep_ratio = 3, 4, 32, 0.25
    kv = _random_kv(num_layers, num_tokens, num_heads, dtype, fused)
    if leading_singleton:
        kv = kv.unsqueeze(0)
    layout = MemoryLayoutDesc(shapes=[kv.shape], dtypes=[kv.dtype])
    zero_fill = HeuristicKVZapSerializer(keep_ratio, window, _HEAD_DIM)
    mean_fill = HeuristicKVZapSerializer(keep_ratio, window, _HEAD_DIM, fill="mean")

    estimate, written, restored = _round_trip(mean_fill, kv)

    assert written == estimate
    assert estimate % 4096 == 0
    means_bytes = 2 * num_layers * num_heads * _HEAD_DIM * kv.element_size()
    assert (
        zero_fill.geometry(layout).payload_end + means_bytes
        == mean_fill.geometry(layout).payload_end
    )
    _check_mean_fill(kv, restored, num_heads, int(num_tokens * keep_ratio))


def test_mean_fill_is_lossless_when_nothing_is_pruned() -> None:
    """With every token kept there is nothing to fill: the chunk is exact."""
    kv = _random_kv(2, 256, 2, torch.bfloat16, fused=True)
    serializer = HeuristicKVZapSerializer(1.0, 32, _HEAD_DIM, fill="mean")

    _, _, restored = _round_trip(serializer, kv)

    assert torch.equal(restored, kv)


@pytest.mark.parametrize(
    ("fused", "leading_singleton"),
    [(False, False), (True, False), (True, True)],
    ids=["split", "fused", "fused-singleton"],
)
@pytest.mark.parametrize("fill", ["zero", "mean"])
def test_protected_prefix_layers_are_lossless_and_tail_is_pruned(
    fused: bool, leading_singleton: bool, fill: str
) -> None:
    """Leading layers come back bit-exact; the rest follow the keep ratio.

    The serialized size grows by exactly the dense prefix K/V, rounded to
    whole 4 KiB blocks.
    """
    num_layers, num_tokens, num_heads, window, keep_ratio = 4, 256, 4, 32, 0.25
    prefix = 2
    kv = _random_kv(num_layers, num_tokens, num_heads, torch.bfloat16, fused)
    if leading_singleton:
        kv = kv.unsqueeze(0)
    layout = MemoryLayoutDesc(shapes=[kv.shape], dtypes=[kv.dtype])
    unprotected = HeuristicKVZapSerializer(keep_ratio, window, _HEAD_DIM, fill=fill)
    protected = HeuristicKVZapSerializer(
        keep_ratio, window, _HEAD_DIM, fill=fill, protected_prefix_layers=prefix
    )

    estimate, written, restored = _round_trip(protected, kv)

    assert written == estimate
    assert estimate % 4096 == 0
    orig5 = _as_split(kv, num_heads)
    rest5 = _as_split(restored, num_heads)
    assert torch.equal(rest5[:, :prefix], orig5[:, :prefix])
    num_kept = int(num_tokens * keep_ratio)
    tail_orig = orig5[:, prefix:]
    tail_rest = rest5[:, prefix:]
    if fill == "mean":
        _check_mean_fill(tail_orig, tail_rest, num_heads, num_kept)
    else:
        kept = tail_rest.ne(0).any(dim=-1)
        assert torch.all(kept[0].sum(dim=1) == num_kept)
        assert torch.equal(tail_rest[kept], tail_orig[kept])
        assert torch.count_nonzero(tail_rest[~kept]) == 0
    # Fewer pruned layers carry indices, kept vectors and means; the prefix
    # adds its dense K/V.
    elem = kv.element_size()
    dense_bytes = 2 * prefix * num_heads * num_tokens * _HEAD_DIM * elem
    pruned_bytes_per_layer = (
        unprotected.geometry(layout).payload_bytes
        + unprotected.geometry(layout).means_bytes
    ) // num_layers
    geo = protected.geometry(layout)
    assert geo.payload_bytes + geo.means_bytes == pruned_bytes_per_layer * (
        num_layers - prefix
    )
    assert geo.payload_end - geo.dense_offset == dense_bytes
    assert written < kv.numel() * elem


def test_protected_prefix_beyond_layer_count_stores_chunk_losslessly() -> None:
    """A prefix covering every layer is capped and round-trips exactly."""
    kv = _random_kv(3, 128, 2, torch.bfloat16, fused=True)
    serializer = HeuristicKVZapSerializer(
        0.25, 8, _HEAD_DIM, fill="mean", protected_prefix_layers=10
    )

    _, _, restored = _round_trip(serializer, kv)

    assert torch.equal(restored, kv)


@pytest.mark.parametrize("fused", [False, True], ids=["split", "fused"])
def test_keeps_lowest_key_norm_history_tokens(fused: bool) -> None:
    """Outside the window, the tokens with the smallest key norm are kept.

    Values get the reverse norms, so selecting by value norm would fail.
    """
    num_tokens, window, keep_ratio = 64, 8, 0.25
    kv = torch.ones_like(_random_kv(1, num_tokens, 1, torch.float32, fused))
    norms = torch.randperm(num_tokens).float() + 1.0
    split = _as_split(kv, 1)
    split[0, 0, :, 0] *= norms.view(-1, 1)
    split[1, 0, :, 0] *= (num_tokens + 1 - norms).view(-1, 1)
    serializer = HeuristicKVZapSerializer(keep_ratio, window, _HEAD_DIM)

    _, _, restored = _round_trip(serializer, kv)

    kept = _kept_mask(restored, 1)[0, 0, :, 0]
    history_budget = int(num_tokens * keep_ratio) - window
    expected = torch.zeros(num_tokens, dtype=torch.bool)
    expected[-window:] = True
    expected[torch.topk(norms[:-window], history_budget, largest=False).indices] = True
    assert torch.equal(kept, expected)


@pytest.mark.parametrize(
    ("keep_ratio", "num_tokens"), [(1.0, 256), (0.5, 32), (0.5, 16)]
)
def test_lossless_when_budget_or_window_covers_chunk(
    keep_ratio: float, num_tokens: int
) -> None:
    """A full budget, or a chunk no longer than the window, round-trips exactly."""
    kv = _random_kv(2, num_tokens, 2, torch.bfloat16)
    serializer = HeuristicKVZapSerializer(keep_ratio, 32, _HEAD_DIM)

    _, _, restored = _round_trip(serializer, kv)

    assert torch.equal(restored, kv)


def test_deserialize_rejects_mismatched_destination() -> None:
    """A payload restored into a different layout raises instead of corrupting."""
    kv = _random_kv(2, 64, 2, torch.bfloat16)
    serializer = HeuristicKVZapSerializer(0.5, 8, _HEAD_DIM)
    layout = MemoryLayoutDesc(shapes=[kv.shape], dtypes=[kv.dtype])
    buf = _byte_obj(serializer.estimate_serialized_size(layout))
    serializer.serialize(_kv_obj(kv), buf, _KEY)

    for wrong in (
        torch.zeros(2, 2, 32, 2 * _HEAD_DIM, dtype=torch.bfloat16),
        torch.zeros(2, 64, 2 * 2 * _HEAD_DIM, dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError, match="does not match"):
            HeuristicKVZapDeserializer().deserialize(buf, _kv_obj(wrong), _KEY)


@pytest.mark.parametrize(
    "shape",
    [
        torch.Size([4, 64, 3 * _HEAD_DIM]),
        torch.Size([2, 4, 64, 2 * _HEAD_DIM + 1]),
        torch.Size([3, 4, 64, 2 * _HEAD_DIM]),
    ],
)
def test_rejects_unsupported_layout(shape: torch.Size) -> None:
    """Hidden sizes that are not whole K/V heads, and non-K/V leading dims."""
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[torch.bfloat16])
    with pytest.raises(ValueError):
        HeuristicKVZapSerializer(head_dim=_HEAD_DIM).estimate_serialized_size(layout)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_heads": 8},
        {"keep_ratio": 0.0},
        {"keep_ratio": 1.5},
        {"head_dim": 0},
        {"fill": "median"},
        {"protected_prefix_layers": -1},
    ],
)
def test_factory_rejects_invalid_config(kwargs: dict[str, object]) -> None:
    """Stale geometry keys and out-of-range values fail at server start-up."""
    with pytest.raises(ValueError):
        create_serde_processor(SerdeConfig(type="kvzap_heuristic", kwargs=kwargs))


def _wait(predicate: Callable[[], bool], what: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError(what)
        time.sleep(0.05)


@pytest.mark.parametrize(
    ("fused", "leading_singleton", "fill"),
    [
        (False, False, "zero"),
        (True, False, "zero"),
        (True, True, "zero"),
        (True, True, "mean"),
    ],
    ids=["split", "fused", "fused-singleton", "fused-singleton-mean"],
)
def test_fs_l2_round_trip_through_storage_manager(
    tmp_path: Path, fused: bool, leading_singleton: bool, fill: str
) -> None:
    """L1 write -> prune -> disk -> clear L1 -> prefetch -> restore.

    The on-disk file must be exactly the serializer's estimate, and the
    restored chunk must equal the original on every kept token, with pruned
    tokens zero-filled or mean-filled as configured.
    """
    num_layers, num_tokens, num_heads = 4, 256, 2
    keep_ratio, window = 0.5, 32
    fs_cfg = FSL2AdapterConfig(
        base_path=str(tmp_path),
        relative_tmp_dir=None,
        read_ahead_size=None,
        use_odirect=False,
    )
    serde_kwargs: dict[str, object] = {
        "keep_ratio": keep_ratio,
        "window_size": window,
        "head_dim": _HEAD_DIM,
        "fill": fill,
    }
    fs_cfg.serde_config = SerdeConfig(type="kvzap_heuristic", kwargs=serde_kwargs)
    manager = StorageManager(
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=64 << 20,
                    init_size_in_bytes=64 << 20,
                    use_lazy=False,
                    shm_name="",
                )
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            l2_adapter_config=L2AdaptersConfig(adapters=[fs_cfg]),  # type: ignore[list-item]
            prefetch_policy="skip_l1",
        )
    )
    original = _random_kv(num_layers, num_tokens, num_heads, torch.bfloat16, fused)
    if leading_singleton:
        original = original.unsqueeze(0)
    layout = MemoryLayoutDesc(shapes=[original.shape], dtypes=[original.dtype])
    key = ObjectKey(chunk_hash=uuid.uuid4().bytes, model_name="kvzap", kv_rank=0)
    expected_size = HeuristicKVZapSerializer(
        keep_ratio, window, _HEAD_DIM, fill=fill
    ).estimate_serialized_size(layout)
    try:
        reserved = manager.reserve_write([key], layout)
        tensor = reserved[key].tensor
        assert tensor is not None
        tensor.view(original.dtype).view(original.shape).copy_(original)
        manager.finish_write([key], l1_owners_of(reserved))

        def stored_files() -> list[Path]:
            return [p for p in tmp_path.iterdir() if p.is_file() and p.suffix != ".tmp"]

        _wait(lambda: len(stored_files()) == 1, "chunk never reached disk")
        _wait(
            lambda: manager.report_status()["store_controller"]["in_flight_task_count"]
            == 0,
            "store controller did not settle",
        )
        assert stored_files()[0].stat().st_size == expected_size

        manager.clear(force=True)
        handle = manager.submit_prefetch_task(single_row_spec([key], layout))
        assert manager.wait_prefetch_status(handle, timeout=15)
        result = manager.query_prefetch_status(handle)
        assert result is not None
        assert result.l2_hit_count == 1

        with manager.read_prefetched_results(
            [key], l1_owners=result.l1_owners
        ) as objects:
            assert objects is not None
            restored_tensor = objects[0].tensor
            assert restored_tensor is not None
            restored = restored_tensor.view(original.dtype).view(original.shape)
            num_kept = int(num_tokens * keep_ratio)
            if fill == "mean":
                _check_mean_fill(original, restored, num_heads, num_kept)
            else:
                kept = _kept_mask(restored, num_heads)
                assert torch.all(kept[0].sum(dim=1) == num_kept)
                mask = kept.unsqueeze(-1).expand(-1, -1, -1, -1, _HEAD_DIM)
                assert torch.equal(
                    _as_split(restored, num_heads)[mask],
                    _as_split(original, num_heads)[mask],
                )
        manager.finish_read_prefetched([key], l1_owners=result.l1_owners)
    finally:
        manager.close()
