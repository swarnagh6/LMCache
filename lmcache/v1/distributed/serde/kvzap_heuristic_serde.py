# SPDX-License-Identifier: Apache-2.0
"""KVZap-style token-pruning serde driven by an inverse key L2-norm heuristic.

On store, each KV chunk keeps a fixed number of tokens per (layer, KV head):
the most recent ``window_size`` tokens plus the historical tokens with the
lowest key L2 norm (lower key norm correlates with higher attention mass).
On load, the kept K/V vectors are scattered back to their original token
positions and every pruned slot is filled according to ``fill``:

- ``"zero"`` (default): pruned slots are zero.
- ``"mean"``: pruned slots hold the mean K and mean V of that
  (layer, KV head)'s pruned tokens in the chunk, stored alongside the kept
  vectors (``2 * head_dim`` extra values per (layer, KV head)).

The serde operates on the two multiprocess L1 object layouts the LMCache
server builds for vLLM non-MLA attention::

    split : [2, num_layers, num_tokens, num_kv_heads * head_dim]
    fused : [num_layers, num_tokens, num_kv_heads * 2 * head_dim]

The fused layout may also have a leading singleton plane dimension:
``[1, num_layers, num_tokens, num_kv_heads * 2 * head_dim]``.

The fused layout comes from vLLM's unified KV cache, where each head stores
``[K (head_dim) | V (head_dim)]`` in one content dimension. MLA caches are
not supported: a single-plane MLA buffer is indistinguishable from a fused
one by shape, so ``head_dim`` must not divide its width.
``num_layers``, ``num_tokens`` and ``num_kv_heads`` are read from each
object's layout, so the same config works for any model, tensor-parallel
rank or partial last chunk. Only ``head_dim`` must be configured.

The kept-token count depends only on the layout and config, so
``estimate_serialized_size`` is exact. Every serialized object of a given
layout has the same size, which keeps the serde usable on L2 adapters that
require the loaded size to equal the stored size (s3, valkey, nixl, ...).

Filled slots are not masked out of attention, so neither fill reproduces
real eviction. A zero key still scores 0, so zero-filled slots take softmax
weight while contributing nothing, which shrinks every head's output. A
mean-filled slot acts as a copy of the pruned tokens' average, which keeps
the output's scale but under-weights pruned tokens that matched the query
strongly. Mean fill approximates eviction more closely; only masking in the
attention kernel is exact.

Serialized format (little endian)::

    header   : magic "KVZP", version u16, elem_size u16, fused u16,
               fill u16 (0 zero, 1 mean), num_layers u32, num_kv_heads u32,
               num_tokens u32, head_dim u32, num_kept u32 (32 bytes)
    indices  : uint16[num_layers, num_kv_heads, num_kept], ascending
    padding  : to a 16-byte boundary
    kept     : dtype[2, num_layers, num_kv_heads, num_kept, head_dim]
    means    : dtype[2, num_layers, num_kv_heads, head_dim], mean fill only
    padding  : zeros up to a multiple of 4096 bytes (O_DIRECT block size)

The fill field was a zero reserved field before mean fill existed, so files
written earlier load as zero fill. With a protected prefix, version 3
appends a u32 prefix layer count to the header. Indices, payload, and means
cover only the remaining layers. Dense prefix K/V follows the means as
``dtype[2, protected_layers, num_kv_heads, num_tokens, head_dim]`` before the
final padding. The layer order is the order in the single KV object.
"""

# Standard
from dataclasses import dataclass
import struct

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.serde.async_processor import AsyncSerdeProcessor
from lmcache.v1.distributed.serde.base import Deserializer, SerdeProcessor, Serializer
from lmcache.v1.distributed.serde.factory import register_serde_factory
from lmcache.v1.memory_management import MemoryObj

MAGIC_BYTES = b"KVZP"
VERSION = 2
HEADER_FORMAT = "<4sHHHHIIIII"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
_PREFIX_VERSION = 3
_PREFIX_FORMAT = "<I"
_PREFIX_SIZE = struct.calcsize(_PREFIX_FORMAT)
_PAYLOAD_ALIGN = 16
# The serialized size is padded to a whole disk block so the fs adapter can
# use O_DIRECT, which requires block-multiple transfer lengths.
_SIZE_ALIGN = 4096
# Header codes of the fill modes, in config-name order.
FILL_MODES = ("zero", "mean")
# Indices are stored as uint16, which bounds the chunk length.
_MAX_TOKENS = 1 << 16


@dataclass(frozen=True)
class KVZapChunkGeometry:
    """Geometry of one KV chunk and its pruned serialized form.

    Attributes:
        num_layers: Number of attention layers in the chunk.
        num_kv_heads: Number of KV heads held by this object (per TP rank).
        num_tokens: Number of tokens in the chunk.
        head_dim: Per-head hidden dimension.
        num_kept: Tokens kept per (unprotected layer, KV head).
        elem_size: Bytes per KV element.
        fused: Whether K and V share one plane (``[L, T, H * 2 * D]``)
            instead of two (``[2, L, T, H * D]``).
        mean_fill: Whether pruned slots are filled with stored means.
        protected_prefix_layers: Leading layers stored densely.
    """

    num_layers: int
    num_kv_heads: int
    num_tokens: int
    head_dim: int
    num_kept: int
    elem_size: int
    fused: bool
    mean_fill: bool
    protected_prefix_layers: int = 0

    @property
    def tail_layers(self) -> int:
        """Number of layers encoded with token selection."""
        return self.num_layers - self.protected_prefix_layers

    @property
    def header_size(self) -> int:
        """Size of the version-specific header."""
        return HEADER_SIZE + (_PREFIX_SIZE if self.protected_prefix_layers else 0)

    @property
    def kv_shape(self) -> tuple[int, ...]:
        """Shape of the L1 KV object this geometry describes."""
        if self.fused:
            return (
                self.num_layers,
                self.num_tokens,
                self.num_kv_heads * 2 * self.head_dim,
            )
        return (2, self.num_layers, self.num_tokens, self.num_kv_heads * self.head_dim)

    @property
    def index_bytes(self) -> int:
        """Size in bytes of the uint16 kept-index array."""
        return self.tail_layers * self.num_kv_heads * self.num_kept * 2

    @property
    def payload_offset(self) -> int:
        """Byte offset of the packed K/V payload."""
        end = self.header_size + self.index_bytes
        return (end + _PAYLOAD_ALIGN - 1) // _PAYLOAD_ALIGN * _PAYLOAD_ALIGN

    @property
    def payload_bytes(self) -> int:
        """Size in bytes of the packed kept K/V vectors."""
        return (
            2
            * self.tail_layers
            * self.num_kv_heads
            * self.num_kept
            * self.head_dim
            * self.elem_size
        )

    @property
    def means_offset(self) -> int:
        """Byte offset of the pruned-token means, just past the kept vectors."""
        return self.payload_offset + self.payload_bytes

    @property
    def means_bytes(self) -> int:
        """Size in bytes of the mean K/V per (layer, KV head); 0 for zero fill."""
        if not self.mean_fill:
            return 0
        return 2 * self.tail_layers * self.num_kv_heads * self.head_dim * self.elem_size

    @property
    def dense_offset(self) -> int:
        """Byte offset of dense prefix K/V, just past the means."""
        return self.means_offset + self.means_bytes

    @property
    def payload_end(self) -> int:
        """Byte offset just past all data, before the 4 KiB padding."""
        return self.dense_offset + (
            2
            * self.protected_prefix_layers
            * self.num_kv_heads
            * self.num_tokens
            * self.head_dim
            * self.elem_size
        )

    @property
    def serialized_size(self) -> int:
        """Exact size in bytes of the serialized chunk, padded to 4 KiB."""
        return (self.payload_end + _SIZE_ALIGN - 1) // _SIZE_ALIGN * _SIZE_ALIGN


def num_kept_tokens(num_tokens: int, keep_ratio: float, window_size: int) -> int:
    """Return how many tokens per (layer, KV head) the serde keeps.

    Args:
        num_tokens: Tokens in the chunk.
        keep_ratio: Fraction of tokens to keep, in ``(0, 1]``.
        window_size: Number of most recent tokens that are always kept.

    Returns:
        ``max(1, int(num_tokens * keep_ratio))``, or ``num_tokens`` when the
        chunk is no longer than ``window_size`` or the budget covers it.
    """
    num_keep = max(1, int(num_tokens * keep_ratio))
    if num_keep >= num_tokens or num_tokens <= window_size:
        return num_tokens
    return num_keep


def _chunk_geometry(
    layout_desc: MemoryLayoutDesc,
    head_dim: int,
    keep_ratio: float,
    window_size: int,
    mean_fill: bool,
    protected_prefix_layers: int,
) -> KVZapChunkGeometry:
    """Derive the chunk geometry from a multiprocess L1 layout.

    Raises:
        ValueError: If the layout is not a single split or fused K/V buffer
            whose hidden size is a multiple of the per-head K/V width, or the
            chunk is too long for uint16 indices.

    Fused buffers may have an explicit leading singleton plane dimension.
    """
    if len(layout_desc.shapes) != 1:
        raise ValueError(
            "kvzap_heuristic supports one K/V buffer per object, got "
            f"{len(layout_desc.shapes)} kernel groups"
        )
    shape = tuple(int(d) for d in layout_desc.shapes[0])
    if len(shape) == 4 and shape[0] == 1:
        shape = shape[1:]
    if len(shape) == 4 and shape[0] == 2:
        fused = False
        _, num_layers, num_tokens, hidden = shape
        head_width = head_dim
    elif len(shape) == 3:
        fused = True
        num_layers, num_tokens, hidden = shape
        head_width = 2 * head_dim
    else:
        raise ValueError(
            "kvzap_heuristic expects [2, L, T, H * head_dim] or "
            "[L, T, H * 2 * head_dim] (optionally with a leading singleton "
            f"plane dimension), got {shape}"
        )
    if hidden % head_width != 0:
        raise ValueError(
            f"hidden size {hidden} of {shape} is not a multiple of "
            f"{head_width} (head_dim {head_dim}, fused={fused})"
        )
    if num_tokens >= _MAX_TOKENS:
        raise ValueError(f"chunk of {num_tokens} tokens exceeds the uint16 index limit")
    dtype = layout_desc.dtypes[0]
    return KVZapChunkGeometry(
        num_layers=num_layers,
        num_kv_heads=hidden // head_width,
        num_tokens=num_tokens,
        head_dim=head_dim,
        num_kept=num_kept_tokens(num_tokens, keep_ratio, window_size),
        elem_size=torch.empty((), dtype=dtype).element_size(),
        fused=fused,
        mean_fill=mean_fill,
        protected_prefix_layers=min(protected_prefix_layers, num_layers),
    )


def _kv_view(tensor: torch.Tensor, geo: KVZapChunkGeometry) -> torch.Tensor:
    """Return a ``[2, L, H, T, D]`` view (K, V first) of an L1 KV tensor."""
    if geo.fused:
        return tensor.view(
            geo.num_layers, geo.num_tokens, geo.num_kv_heads, 2, geo.head_dim
        ).permute(3, 0, 2, 1, 4)
    return tensor.view(
        2, geo.num_layers, geo.num_tokens, geo.num_kv_heads, geo.head_dim
    ).permute(0, 1, 3, 2, 4)


def _layout_of(obj: MemoryObj) -> MemoryLayoutDesc:
    return MemoryLayoutDesc(shapes=obj.get_shapes(), dtypes=obj.get_dtypes())


def _require_tensor(obj: MemoryObj, role: str) -> torch.Tensor:
    tensor = obj.tensor
    if tensor is None:
        raise ValueError(f"kvzap_heuristic: {role} MemoryObj has no tensor")
    return tensor


class HeuristicKVZapSerializer(Serializer):
    """Prune KV tokens per (layer, KV head) by inverse key L2 norm.

    Args:
        keep_ratio: Fraction of each chunk's tokens to keep, in ``(0, 1]``.
        window_size: Most recent tokens of each chunk that are always kept.
            When the budget is smaller, only the most recent ``budget``
            tokens are kept.
        head_dim: Per-head hidden dimension of the model.
        fill: How the deserializer fills pruned slots: ``"zero"`` or
            ``"mean"`` (the mean K/V of the pruned tokens, stored per
            (layer, KV head)).
        protected_prefix_layers: Leading layers stored losslessly, capped at
            the object's layer count. The keep ratio applies to the tail.

    Raises:
        ValueError: If an argument is out of range.
    """

    def __init__(
        self,
        keep_ratio: float = 0.5,
        window_size: int = 32,
        head_dim: int = 128,
        fill: str = "zero",
        protected_prefix_layers: int = 0,
    ) -> None:
        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        if window_size < 0:
            raise ValueError(f"window_size must be >= 0, got {window_size}")
        if head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {head_dim}")
        if fill not in FILL_MODES:
            raise ValueError(f"fill must be one of {FILL_MODES}, got {fill!r}")
        if protected_prefix_layers < 0:
            raise ValueError("protected_prefix_layers must be >= 0")
        self._keep_ratio = keep_ratio
        self._window_size = window_size
        self._head_dim = head_dim
        self._fill = fill
        self._protected_prefix_layers = protected_prefix_layers

    def geometry(self, layout_desc: MemoryLayoutDesc) -> KVZapChunkGeometry:
        """Return the chunk geometry this serializer uses for a layout.

        Args:
            layout_desc: Layout of a source KV object.

        Returns:
            The geometry, including the kept-token count and serialized size.

        Raises:
            ValueError: If the layout is unsupported.
        """
        return _chunk_geometry(
            layout_desc,
            self._head_dim,
            self._keep_ratio,
            self._window_size,
            mean_fill=self._fill == "mean",
            protected_prefix_layers=self._protected_prefix_layers,
        )

    def estimate_serialized_size(self, layout_desc: MemoryLayoutDesc) -> int:
        """Return the exact serialized size for a source layout.

        Args:
            layout_desc: Layout of the source KV object.

        Returns:
            Number of bytes ``serialize`` writes for this layout.

        Raises:
            ValueError: If the layout is unsupported.
        """
        return self.geometry(layout_desc).serialized_size

    def serialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> int:
        """Write the pruned chunk of ``src`` into ``dst`` (key unused).

        Args:
            src: KV object with a split or fused K/V layout.
            dst: Byte buffer of at least ``estimate_serialized_size`` bytes.
            key: Object key, ignored.

        Returns:
            Number of bytes written, equal to ``estimate_serialized_size``.

        Raises:
            ValueError: If the layout is unsupported or ``dst`` is too small.
        """
        geo = self.geometry(_layout_of(src))
        out = _require_tensor(dst, "dst").view(torch.uint8).reshape(-1)
        if out.numel() < geo.serialized_size:
            raise ValueError(
                f"kvzap_heuristic: dst holds {out.numel()} bytes, "
                f"needs {geo.serialized_size}"
            )
        kv = _kv_view(_require_tensor(src, "src"), geo)
        prefix = geo.protected_prefix_layers
        tail = kv[:, prefix:]
        keep_idx = self._keep_indices(tail[0], geo.num_kept)
        gather_idx = keep_idx.unsqueeze(-1).expand(2, -1, -1, -1, geo.head_dim)
        packed = torch.gather(tail, dim=3, index=gather_idx)

        header = struct.pack(
            HEADER_FORMAT,
            MAGIC_BYTES,
            _PREFIX_VERSION if prefix else VERSION,
            geo.elem_size,
            int(geo.fused),
            FILL_MODES.index(self._fill),
            geo.num_layers,
            geo.num_kv_heads,
            geo.num_tokens,
            geo.head_dim,
            geo.num_kept,
        )
        if prefix:
            header += struct.pack(_PREFIX_FORMAT, prefix)
        out[: geo.header_size].copy_(
            torch.frombuffer(bytearray(header), dtype=torch.uint8)
        )
        idx_end = geo.header_size + geo.index_bytes
        out[geo.header_size : idx_end].copy_(
            keep_idx.to(torch.int32).to(torch.uint16).reshape(-1).view(torch.uint8)
        )
        out[idx_end : geo.payload_offset].zero_()
        out[geo.payload_offset : geo.means_offset].copy_(
            packed.reshape(-1).view(torch.uint8)
        )
        if geo.mean_fill:
            means = self._pruned_means(tail, packed, geo)
            out[geo.means_offset : geo.dense_offset].copy_(
                means.reshape(-1).view(torch.uint8)
            )
        if prefix:
            dense = kv[:, :prefix]
            dense_bytes = out[geo.dense_offset : geo.payload_end]
            dense_bytes.view(kv.dtype).view(dense.shape).copy_(dense)
        out[geo.payload_end : geo.serialized_size].zero_()
        return geo.serialized_size

    def _pruned_means(
        self, kv: torch.Tensor, packed: torch.Tensor, geo: KVZapChunkGeometry
    ) -> torch.Tensor:
        """Mean K and V of the pruned tokens per (layer, KV head).

        Args:
            kv: The unprotected layers as ``[2, L, H, T, D]``.
            packed: Its kept vectors as ``[2, L, H, num_kept, D]``.
            geo: The chunk geometry.

        Returns:
            ``[2, L, H, D]`` in the KV dtype; zeros when nothing is pruned.
        """
        num_pruned = geo.num_tokens - geo.num_kept
        if num_pruned == 0:
            return torch.zeros(
                (2, geo.tail_layers, geo.num_kv_heads, geo.head_dim), dtype=kv.dtype
            )
        # Sum everything and subtract the kept tokens, accumulating in
        # float32, instead of materializing a float32 copy of the chunk.
        total = kv.sum(dim=3, dtype=torch.float32)
        kept = packed.sum(dim=3, dtype=torch.float32)
        return ((total - kept) / num_pruned).to(kv.dtype)

    def _keep_indices(self, keys: torch.Tensor, num_kept: int) -> torch.Tensor:
        """Select kept token indices per (layer, KV head).

        Args:
            keys: Key tensor of shape ``[L, H, T, D]``.
            num_kept: Tokens to keep per (layer, KV head).

        Returns:
            Ascending int64 indices of shape ``[L, H, num_kept]``.
        """
        num_layers, num_heads, num_tokens, _ = keys.shape
        if num_kept == num_tokens:
            return (
                torch.arange(num_tokens)
                .view(1, 1, -1)
                .expand(num_layers, num_heads, -1)
                .contiguous()
            )
        recent = min(self._window_size, num_kept)
        history_budget = num_kept - recent
        history_len = num_tokens - recent
        recent_idx = (
            torch.arange(history_len, num_tokens)
            .view(1, 1, -1)
            .expand(num_layers, num_heads, -1)
        )
        if history_budget == 0:
            return recent_idx.contiguous()
        norms = torch.linalg.vector_norm(keys[:, :, :history_len].float(), dim=-1)
        # Inverse-norm heuristic: the lowest key norms carry the most attention.
        _, hist_idx = torch.topk(norms, k=history_budget, dim=-1, largest=False)
        hist_idx, _ = torch.sort(hist_idx, dim=-1)
        return torch.cat([hist_idx, recent_idx], dim=-1)


class HeuristicKVZapDeserializer(Deserializer):
    """Scatter kept K/V vectors back into a dense chunk, filling pruned slots.

    The fill mode is read from each payload's header, so one deserializer
    restores zero-filled and mean-filled chunks alike.
    """

    def deserialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> None:
        """Restore ``dst`` from the serialized chunk in ``src`` (key unused).

        Args:
            src: Byte buffer written by ``HeuristicKVZapSerializer``.
            dst: KV object whose layout matches the header. Fused layouts
                may have a leading singleton plane dimension.
            key: Object key, ignored.

        Raises:
            ValueError: If the header is invalid or does not match ``dst``.
        """
        data = _require_tensor(src, "src").view(torch.uint8).reshape(-1)
        if data.numel() < HEADER_SIZE:
            raise ValueError("kvzap_heuristic: payload shorter than header")
        header_bytes = bytes(data[:HEADER_SIZE].numpy())
        (
            magic,
            version,
            elem_size,
            fused,
            fill_code,
            num_layers,
            num_kv_heads,
            num_tokens,
            head_dim,
            num_kept,
        ) = struct.unpack(HEADER_FORMAT, header_bytes)
        if magic != MAGIC_BYTES or version not in (VERSION, _PREFIX_VERSION):
            raise ValueError(
                f"kvzap_heuristic: bad header magic={magic!r} version={version}"
            )
        if fill_code >= len(FILL_MODES):
            raise ValueError(f"kvzap_heuristic: unknown fill code {fill_code}")
        prefix = 0
        if version == _PREFIX_VERSION:
            if data.numel() < HEADER_SIZE + _PREFIX_SIZE:
                raise ValueError("kvzap_heuristic: payload shorter than prefix header")
            (prefix,) = struct.unpack_from(_PREFIX_FORMAT, data.numpy(), HEADER_SIZE)
            if not 0 < prefix <= num_layers:
                raise ValueError("kvzap_heuristic: invalid protected prefix layer count")
        geo = KVZapChunkGeometry(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            num_tokens=num_tokens,
            head_dim=head_dim,
            num_kept=num_kept,
            elem_size=elem_size,
            fused=bool(fused),
            mean_fill=fill_code == FILL_MODES.index("mean"),
            protected_prefix_layers=prefix,
        )
        dst_tensor = _require_tensor(dst, "dst")
        dst_shape = tuple(dst_tensor.shape)
        if geo.fused and len(dst_shape) == 4 and dst_shape[0] == 1:
            dst_shape = dst_shape[1:]
        if dst_shape != geo.kv_shape or dst_tensor.element_size() != elem_size:
            raise ValueError(
                f"kvzap_heuristic: payload {geo.kv_shape} x {elem_size}B does "
                f"not match dst {tuple(dst_tensor.shape)} x "
                f"{dst_tensor.element_size()}B"
            )
        if data.numel() < geo.serialized_size:
            raise ValueError(
                f"kvzap_heuristic: payload has {data.numel()} bytes, "
                f"header requires {geo.serialized_size}"
            )
        idx_end = geo.header_size + geo.index_bytes
        keep_idx = (
            data[geo.header_size : idx_end]
            .view(torch.uint16)
            .to(torch.int64)
            .view(geo.tail_layers, num_kv_heads, num_kept)
        )
        if keep_idx.numel() and keep_idx.max() >= num_tokens:
            raise ValueError("kvzap_heuristic: kept index out of range")
        packed = (
            data[geo.payload_offset : geo.means_offset]
            .view(dst_tensor.dtype)
            .view(2, geo.tail_layers, num_kv_heads, num_kept, head_dim)
        )
        # Fill a contiguous [2, L, H, T, D] buffer, scatter the kept vectors
        # into it, then copy into the destination's token-major layout in one
        # strided pass.
        restored_shape = (2, geo.tail_layers, num_kv_heads, num_tokens, head_dim)
        if geo.mean_fill:
            means = (
                data[geo.means_offset : geo.dense_offset]
                .view(dst_tensor.dtype)
                .view(2, geo.tail_layers, num_kv_heads, 1, head_dim)
            )
            restored = means.expand(restored_shape).contiguous()
        else:
            restored = torch.zeros(restored_shape, dtype=dst_tensor.dtype)
        scatter_idx = keep_idx.unsqueeze(-1).expand(2, -1, -1, -1, head_dim)
        restored.scatter_(3, scatter_idx, packed)
        dst_kv = _kv_view(dst_tensor, geo)
        dst_kv[:, prefix:].copy_(restored)
        if prefix:
            dense = dst_kv[:, :prefix]
            dense_bytes = data[geo.dense_offset : geo.payload_end]
            dense.copy_(dense_bytes.view(dst_tensor.dtype).view(dense.shape))


def _create_kvzap_heuristic_serde(kwargs: dict[str, object]) -> SerdeProcessor:
    """Build the serde from its ``"serde"`` JSON sub-dict.

    Recognized keys: ``keep_ratio`` (default 0.5), ``window_size`` (default
    32), ``head_dim`` (default 128), ``fill`` (``"zero"`` default, or
    ``"mean"``), ``protected_prefix_layers`` (default 0, disabled), and
    ``max_workers`` (default 1).

    Raises:
        ValueError: If a key is unknown or a value is out of range.
    """
    known = {
        "keep_ratio",
        "window_size",
        "head_dim",
        "fill",
        "protected_prefix_layers",
        "max_workers",
    }
    unknown = set(kwargs) - known
    if unknown:
        raise ValueError(
            f"Unknown kvzap_heuristic serde options {sorted(unknown)}; "
            f"layer and head counts are read from the KV layout. "
            f"Supported: {sorted(known)}"
        )
    serializer = HeuristicKVZapSerializer(
        keep_ratio=float(kwargs.get("keep_ratio", 0.5)),  # type: ignore[arg-type]
        window_size=int(kwargs.get("window_size", 32)),  # type: ignore[call-overload]
        head_dim=int(kwargs.get("head_dim", 128)),  # type: ignore[call-overload]
        fill=str(kwargs.get("fill", "zero")),
        protected_prefix_layers=int(kwargs.get("protected_prefix_layers", 0)),  # type: ignore[call-overload]
    )
    return AsyncSerdeProcessor(
        serializer,
        HeuristicKVZapDeserializer(),
        max_workers=int(kwargs.get("max_workers", 1)),  # type: ignore[call-overload]
    )


register_serde_factory("kvzap_heuristic", _create_kvzap_heuristic_serde)
