import struct
import numpy as np
import torch
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.serde import (
    AsyncSerdeProcessor,
    Deserializer,
    Serializer,
    register_serde_factory,
)
from lmcache.v1.memory_management import MemoryObj

# Header format: Magic (4s), Version (I), NumLayers (I), NumHeads (I), SeqLen (I), HeadDim (I)
HEADER_FORMAT = "<4sIIIII"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
MAGIC_BYTES = b"KVZP"
VERSION = 1


class HeuristicKVZapSerializer(Serializer):
    """
    Prunes low-importance KV tokens per (layer, head) using inverse Key L2 norms
    while preserving a recent sliding window intact.
    """

    def __init__(
        self,
        keep_ratio: float = 0.5,
        window_size: int = 32,
        num_layers: int = 32,
        num_heads: int = 8,
        head_dim: int = 128,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.keep_ratio = keep_ratio
        self.window_size = window_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.elem_size = torch.tensor([], dtype=dtype).element_size()

    def estimate_serialized_size(self, layout_desc: MemoryLayoutDesc) -> int:
        """Return an upper bound in bytes for the source layout's serialized data.

        Args:
            layout_desc: Shapes and dtypes of the source KV buffers.

        Returns:
            Capacity for unpruned KV data, token indices and framing overhead.
        """
        # Upper bound: 100% of tokens kept + header + uint16 index map overhead
        raw_bytes = sum(
            shape.numel() * torch.empty((), dtype=dtype).element_size()
            for shape, dtype in zip(
                layout_desc.shapes, layout_desc.dtypes, strict=True
            )
        )
        seq_len = raw_bytes // (2 * self.num_layers * self.num_heads * self.head_dim * self.elem_size)
        max_index_bytes = self.num_layers * self.num_heads * max(seq_len, 1) * 2
        return HEADER_SIZE + max_index_bytes + raw_bytes + 1024

    def _compute_keep_indices(self, keys: torch.Tensor) -> torch.Tensor:
        """
        keys shape: [num_layers, num_heads, seq_len, head_dim]
        Returns sorted kept token indices of shape [num_layers, num_heads, num_kept].
        """
        L, H, S, D = keys.shape
        num_keep = max(1, int(S * self.keep_ratio))

        if num_keep >= S or S <= self.window_size:
            return torch.arange(S, device=keys.device).view(1, 1, S).expand(L, H, S)

        # Ensure recent sliding window is always preserved
        recent_count = min(self.window_size, num_keep)
        history_budget = num_keep - recent_count
        history_len = S - recent_count

        recent_indices = torch.arange(S - recent_count, S, device=keys.device).view(1, 1, -1).expand(L, H, -1)

        if history_budget <= 0:
            return recent_indices

        # Heuristic: Inverse Key L2 norm on historical tokens (lower norm -> higher importance)
        history_keys = keys[:, :, :history_len, :].float()
        importance_scores = -torch.linalg.vector_norm(history_keys, dim=-1)  # [L, H, history_len] computes the vector norm

        _, top_hist_idx = torch.topk(importance_scores, k=history_budget, dim=-1, largest=True, sorted=False)
        top_hist_idx, _ = torch.sort(top_hist_idx, dim=-1)

        return torch.cat([top_hist_idx, recent_indices], dim=-1)

    def serialize(self, src, dst, key) -> int:
        # View raw buffer as [2 (K/V), num_layers, num_heads, seq_len, head_dim]
        src_buffer = src.byte_array if isinstance(src, MemoryObj) else src
        src_view = np.frombuffer(src_buffer, dtype=np.uint8)
        kv_tensor = torch.from_numpy(src_view).view(self.dtype)

        tokens_per_kv = self.num_layers * self.num_heads * self.head_dim
        seq_len = kv_tensor.numel() // (2 * tokens_per_kv)
        kv_tensor = kv_tensor.view(2, self.num_layers, self.num_heads, seq_len, self.head_dim)

        keys = kv_tensor[0]    # [L, H, S, D]
        values = kv_tensor[1]  # [L, H, S, D]

        # 1. Select important token indices per (layer, head)
        keep_idx = self._compute_keep_indices(keys)  # [L, H, K_kept]
        num_kept = keep_idx.shape[-1]

        # 2. Gather retained K and V vectors
        gather_idx = keep_idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
        pruned_k = torch.gather(keys, dim=2, index=gather_idx)
        pruned_v = torch.gather(values, dim=2, index=gather_idx)
        packed_kv = torch.stack([pruned_k, pruned_v], dim=0).contiguous()

        # 3. Write Header to dst
        dst_buffer = dst.byte_array if isinstance(dst, MemoryObj) else dst
        dst_view = np.frombuffer(dst_buffer, dtype=np.uint8)
        struct.pack_into(
            HEADER_FORMAT,
            dst_view,
            0,
            MAGIC_BYTES,
            VERSION,
            self.num_layers,
            self.num_heads,
            seq_len,
            self.head_dim,
        )
        offset = HEADER_SIZE

        # 4. Write num_kept (uint16) + keep_idx array (uint16)
        struct.pack_into("<H", dst_view, offset, num_kept)
        offset += 2

        idx_bytes = keep_idx.to(torch.uint16).numpy().tobytes()
        dst_view[offset : offset + len(idx_bytes)] = np.frombuffer(idx_bytes, dtype=np.uint8)
        offset += len(idx_bytes)

        # 5. Write packed KV payload
        kv_bytes = packed_kv.view(torch.uint8).numpy().tobytes()
        dst_view[offset : offset + len(kv_bytes)] = np.frombuffer(kv_bytes, dtype=np.uint8)
        offset += len(kv_bytes)

        return offset


class HeuristicKVZapDeserializer(Deserializer):
    """
    Reconstructs full-shape KV cache buffers by scatter-filling retained tokens
    back into their original sequence positions (leaving evicted slots zeroed).
    """

    def __init__(self, dtype: torch.dtype = torch.bfloat16):
        self.dtype = dtype

    def deserialize(self, src, dst, key) -> None:
        src_buffer = src.byte_array if isinstance(src, MemoryObj) else src
        src_view = np.frombuffer(src_buffer, dtype=np.uint8)

        # 1. Parse Header
        magic, version, num_layers, num_heads, seq_len, head_dim = struct.unpack_from(
            HEADER_FORMAT, src_view, 0
        )
        if magic != MAGIC_BYTES or version != VERSION:
            raise ValueError(f"Invalid KVzap payload header: {magic} v{version}")
        offset = HEADER_SIZE

        # 2. Parse keep_idx map
        (num_kept,) = struct.unpack_from("<H", src_view, offset)
        offset += 2

        idx_num_elems = num_layers * num_heads * num_kept
        idx_byte_len = idx_num_elems * 2
        keep_idx_np = np.frombuffer(
            src_view[offset : offset + idx_byte_len], dtype=np.uint16
        ).reshape(num_layers, num_heads, num_kept)
        keep_idx = torch.from_numpy(keep_idx_np.astype(np.int64))
        offset += idx_byte_len

        # 3. Parse packed KV vectors
        payload_bytes = (
            2 * num_layers * num_heads * num_kept * head_dim * self.dtype.itemsize
        )
        packed_kv = (
            torch.from_numpy(src_view[offset : offset + payload_bytes].copy())
            .view(self.dtype)
            .view(2, num_layers, num_heads, num_kept, head_dim)
        )

        # 4. Zero-initialize dst and scatter-restore retained tokens
        dst_buffer = dst.byte_array if isinstance(dst, MemoryObj) else dst
        dst_view = np.frombuffer(dst_buffer, dtype=np.uint8)
        dst_view.fill(0)

        dst_tensor = (
            torch.from_numpy(dst_view)
            .view(self.dtype)
            .view(2, num_layers, num_heads, seq_len, head_dim)
        )

        scatter_idx = keep_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        dst_tensor[0].scatter_(dim=2, index=scatter_idx, src=packed_kv[0])
        dst_tensor[1].scatter_(dim=2, index=scatter_idx, src=packed_kv[1])


def create_kvzap_heuristic_serde(config: dict) -> AsyncSerdeProcessor:
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map[config.get("dtype", "bfloat16")]

    serializer = HeuristicKVZapSerializer(
        keep_ratio=config.get("keep_ratio", 0.5),
        window_size=config.get("window_size", 32),
        num_layers=config.get("num_layers", 32),
        num_heads=config.get("num_heads", 8),
        head_dim=config.get("head_dim", 128),
        dtype=dtype,
    )
    deserializer = HeuristicKVZapDeserializer(dtype=dtype)
    return AsyncSerdeProcessor(
        serializer, deserializer, max_workers=config.get("max_workers", 1)
    )


register_serde_factory("kvzap_heuristic", create_kvzap_heuristic_serde)
