# SPDX-License-Identifier: Apache-2.0
"""Test JSON-configured KVZap serde through StorageManager and filesystem L2.

Run with: python -m examples.serde.kvzap.test_l2_enablement
Reads l2_adapter_kvzap_heuristic.json from the repository root, independent
of the working directory. Leaves one uniquely named data file at base_path.
No model, server or GPU is required.
"""

# Standard
from collections.abc import Callable
from pathlib import Path
import argparse
import json
import struct
import threading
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
from lmcache.v1.distributed.serde import get_registered_serde_types
from lmcache.v1.distributed.serde.kvzap_heuristic_serde import (
    HEADER_FORMAT,
    HEADER_SIZE,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of


def wait_until(predicate: Callable[[], bool], description: str) -> None:
    """Wait up to ten seconds for a disk or controller condition.

    Args:
        predicate: Condition indicating completion.
        description: Operation included in the timeout diagnostic.

    Raises:
        TimeoutError: If the operation does not complete within ten seconds.
    """
    deadline = time.monotonic() + 10
    notifier = threading.Event()
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        notifier.wait(0.02)


def test_l2_fs_with_kvzap() -> None:
    """Verify registered serde, async disk I/O, restored values and L1 cleanup.

    Raises:
        AssertionError: If a store, load or data-integrity check fails.
        TimeoutError: If asynchronous I/O does not finish within ten seconds.
    """
    assert "kvzap_heuristic" in get_registered_serde_types()
    config_path = (
        Path(__file__).resolve().parents[3] / "l2_adapter_kvzap_heuristic.json"
    )
    with config_path.open() as config_file:
        adapter_spec = json.load(config_file)  # will use this to load the specific adapter specification for serde.
        serde_spec = adapter_spec.get("serde", {})
        if (
            adapter_spec.get("type") != "fs" # fs adapter mean s we are informing that kv objects are stored as files on a disk in the "base_path".
            or serde_spec.get("type") != "kvzap_heuristic" #kvzap heursitc means we specify to use the custom serde that wil prune the kv tokens based on the L2 norm and while fetching back from l2 to l1 it will replace the evicted tokens with 0.
        ):
            raise ValueError("This check requires an fs adapter with kvzap_heuristic serde")
        disk_path = Path(adapter_spec["base_path"]).expanduser().resolve()
        num_layers = serde_spec.get("num_layers", 32)
        num_heads = serde_spec.get("num_heads", 8)
        head_dim = serde_spec.get("head_dim", 128)
        seq_len = 256 #256 is how many vectors there are; 128 is how many numbers are inside each vector.
        window_size = serde_spec.get("window_size", 32)
        expected_kept = max(1, int(seq_len * serde_spec.get("keep_ratio", 0.5)))
        if expected_kept >= seq_len or seq_len <= window_size: # retain all the tokens if the sequence is smaller than the window size.
            expected_kept = seq_len
        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[serde_spec.get("dtype", "bfloat16")]
        shape = torch.Size([2, num_layers, num_heads, seq_len, head_dim]) # generates the overall size of the tensor with batch size 2, number of layers, number of heads, sequence length, and head dimension.
        torch.manual_seed(0)
        original = torch.randn(shape, dtype=dtype) #returns a tensr filled with random numbers  to generate a summy KV cache chunk.
        raw_bytes = original.numel() * original.element_size() # nume1 counts all numeric elements in the tensor and element_suze - bytes per element BPF16 2 bytes.
        layout = MemoryLayoutDesc(shapes=[shape], dtypes=[dtype]) #Creates metadata describing the object’s tensor shape and dtype. The lists allow layouts containing multiple buffers; this test describes one. It contains no actual KV values.
        key = ObjectKey(
            chunk_hash=uuid.uuid4().bytes, model_name="kvzap-test", kv_rank=0
        ) #creates an id for the cache object - uuid is 16 byte UUID identified. rank = 0 since no gpu selected and model name is a label for this test.
        keys = [key] #stores the keys in a list.
        stored_file = disk_path / encode_fs_filename(key)
        parser = add_l2_adapters_args(argparse.ArgumentParser())
        args = parser.parse_args(["--l2-adapter", json.dumps(adapter_spec)]) #to accept adapter configuaration in the form of a JSON as an arg.
        config = StorageManagerConfig(
            l1_manager_config=L1ManagerConfig( #describes the memroy pool.
                memory_config=L1MemoryManagerConfig( # configuration for the L1 memory manager.
                    size_in_bytes=max(128 << 20, raw_bytes * 4), # total size of the memory pool.
                    init_size_in_bytes=max(128 << 20, raw_bytes * 4), # initial allocation size.
                    use_lazy=False, # whether to use lazy allocation.
                    shm_name="", # shared memory name, empty means no shared memory.
                )
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"), # the eviction policy to remove tokens in L1 if capacity fills
            l2_adapter_config=parse_args_to_l2_adapters_config(args),
            prefetch_policy="skip_l1",
        )
        manager = StorageManager(config) #creates the L1 memory manager, storage controller , fs adapterand invoke the kvzap serde. 
        try:
            reserved = manager.reserve_write(keys, layout)
            assert key in reserved, "L1 allocation failed"
            tensor = reserved[key].tensor
            assert tensor is not None
            tensor.view(dtype).reshape(shape).copy_(original)
            manager.finish_write(keys, l1_owners_of(reserved)) #marks writing complete and makes L1 objects available to be used by the seri-alizer.

            wait_until(
                stored_file.is_file, # check if the serialized KV data has been written to disk
                "Serialized KV data did not reach disk; check serde task errors",
            )

            def store_finished() -> bool:
                """Return whether the store controller has released its buffers."""
                status = manager.report_status()["store_controller"]
                return (
                    status["in_flight_task_count"] == 0
                    and status["pending_keys_count"] == 0
                )

            wait_until(store_finished, "Store controller did not finish") # . File existence alone is not the same as the storage controller having completed and released its temporary buffers.
            payload = bytearray(stored_file.read_bytes()) #reads the complete disk file into a writable byte array. This is a direct inspection of the serialized bytes, not an LMCache load.
            header = struct.unpack_from(HEADER_FORMAT, payload) #decodes the header at offset 0.
            assert header == (b"KVZP", 1, num_layers, num_heads, seq_len, head_dim)
            (num_kept,) = struct.unpack_from("<H", payload, HEADER_SIZE) #reads the retained-token count immediately after the header. <H means little-endian unsigned 16-bit integer. The comma extracts the single value from the returned tuple. The next assertion checks it against the expected count.
            assert num_kept == expected_kept
            index_count = num_layers * num_heads * num_kept
            packed_bytes = 2 * index_count * head_dim * dtype.itemsize
            assert len(payload) == HEADER_SIZE + 2 + index_count * 2 + packed_bytes
            print(
                f"Uncompressed: {raw_bytes:,} bytes | On-disk L2 size: "
                f"{len(payload):,} bytes ({len(payload) / raw_bytes:.2%})"
            ) #verifies the  serizlied files on the disk and compares that with uncompressed raw bytes.

            manager.clear(force=True) # clears all L1 objects.
            assert manager.report_status()["l1_manager"]["total_object_count"] == 0
            spec = PrefetchTaskSpec(
                key_groups=[
                    GroupedObjectKeys(keys=keys, object_group_id=0, layout_desc=layout)
                ] # description of the load to preftech from l2 cache. It groups the keys and associates them with a layout descriptor.
            )
            handle = manager.submit_prefetch_task(spec) #do async prefetch from l2.
            assert manager.wait_prefetch_status(handle, timeout=10), "L2 load timed out" 
            result = manager.query_prefetch_status(handle)
            assert result is not None
            assert result.l2_hit_count == 1, "Expected one disk hit"
            assert result.l1_hit_count == 0, "Load was served from L1 instead of disk"

            with manager.read_prefetched_results( # reads the prefteched kv tesnors from l2 in l1 memory.
                keys, l1_owners=result.l1_owners
            ) as objects:
                assert objects is not None and len(objects) == 1
                restored_tensor = objects[0].tensor
                assert restored_tensor is not None
                restored = restored_tensor.view(dtype).reshape(shape)
                indices = torch.frombuffer( #reads the retained token indiices from the disk payload
                    payload, dtype=torch.uint16, count=index_count, offset=HEADER_SIZE + 2
                ).to(torch.int64).reshape(num_layers, num_heads, num_kept) #and converts intp indexing compatible shape.
                assert torch.all((indices >= 0) & (indices < seq_len))
                assert torch.all(indices.diff(dim=-1) > 0)
                retained = torch.zeros(num_layers, num_heads, seq_len, dtype=torch.bool)
                retained.scatter_(2, indices, True)
                assert torch.all(retained.sum(dim=-1) == num_kept)
                recent_count = min(window_size, num_kept) #ensures that quality and postiion of every retained vector is correct;y retained and the one pruned is masked as 0.
                if recent_count > 0:
                    assert torch.all(retained[:, :, -recent_count:])
                for component in range(2):
                    assert torch.equal(
                        restored[component][retained], original[component][retained]
                    ), "Retained KV values changed"
                    assert torch.count_nonzero(restored[component][~retained]) == 0
            manager.finish_read_prefetched(keys, l1_owners=result.l1_owners)
            wait_until(
                lambda: manager.report_status()["l1_manager"]["memory_used_bytes"] == 0,
                "L1 buffers were not released after the disk round-trip",
            ) # waits for L1 buffers to be released after the reading them and cleanup.
            print("PASS: JSON config -> factory -> async serde -> disk -> L1")
            print("PASS: retained values, recent window, zero filling and L1 cleanup")
        finally:
            manager.close()


if __name__ == "__main__":
    test_l2_fs_with_kvzap()