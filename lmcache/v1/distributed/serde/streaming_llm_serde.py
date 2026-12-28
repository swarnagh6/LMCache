# SPDX-License-Identifier: Apache-2.0
"""StreamingLLM position-only serde: attention sinks plus a recency window.

Port of the selection rule in NVIDIA KVPress ``StreamingLLMPress`` (score 1
for the first ``n_sink`` tokens and the most recent tokens, 0 for the
contiguous middle) from a prefill-time attention hook to a store-time serde
that runs inside the LMCache MP server, so that it can be measured on the
same tiered stack as ``kvzap_heuristic``.

Two modes, because StreamingLLM's global rule does not compose with a
contiguous-prefix lookup:

``chunk``
    Each 256-token chunk keeps its first ``n_sink`` tokens and its last
    ``num_kept - n_sink`` tokens; the middle is dropped. Every chunk is a
    fixed-size object, so this is the byte-matched comparison to the
    heuristic serde at the same ``keep_ratio``. Selection is the same for
    every layer and KV head, so a single ``uint16`` index vector per chunk
    replaces the per-(layer, head) index array.

``global``
    The sequence-level rule. Chunk 0 (sinks) and the chunks covering the
    final ``window`` tokens of the request are stored dense; every chunk in
    between is written as a 4 KiB *tombstone* (header only) that the
    deserializer expands to a filled chunk. The store still sees a
    contiguous prefix of valid objects, so the hit is not cut short, and the
    bytes collapse to roughly ``(256 + window) / T`` of dense. This is the
    true all-reuse corner. The serializer needs to know where a chunk sits
    in its request; the serde wrapper writes ``chunk_index`` and
    ``num_chunks`` into ``ObjectKey.extra_attributes`` (see the one-line
    enrichment in ``serde_wrapper.py``). A key without them is treated as
    ``chunk`` mode so the serde degrades safely.

The object layouts, fill semantics (``zero`` or ``mean``), 16-byte payload
alignment and 4096-byte O_DIRECT padding are the same as
``kvzap_heuristic_serde``; see that module for the discussion of why a
filled slot is not an evicted slot. ``protected_prefix_layers`` is accepted
for config compatibility but StreamingLLM has no per-layer variant, so it
must be 0.

Serialized format (little endian)::

    header   : magic "SLLM", version u16, elem_size u16, fused u16,
               fill u16 (0 zero, 1 mean), mode u16 (0 chunk, 1 dense,
               2 tombstone), num_layers u32, num_kv_heads u32,
               num_tokens u32, head_dim u32, num_kept u32 (36 bytes)
    indices  : uint16[num_kept], ascending          (chunk mode only)
    padding  : to a 16-byte boundary
    kept     : dtype[2, num_layers, num_kv_heads, num_kept, head_dim]
               (chunk mode: selected tokens; dense: all tokens;
                tombstone: absent)
    means    : dtype[2, num_layers, num_kv_heads, head_dim]
               (mean fill, chunk mode only)
    padding  : zeros up to a multiple of 4096 bytes

A tombstone carries no means: the deserializer fills it with zeros, since
a dropped chunk's statistics are, by the policy's own definition, not kept.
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

MAGIC_BYTES = b"SLLM"
VERSION = 1
HEADER_FORMAT = "<4sHHHHHIIIII"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 36
_PAYLOAD_ALIGN = 16
_SIZE_ALIGN = 4096
FILL_MODES = ("zero", "mean")
SELECTION_MODES = ("chunk", "global")
# Per-object encoding written to the header.
_ENC_CHUNK, _ENC_DENSE, _ENC_TOMBSTONE = 0, 1, 2
_MAX_TOKENS = 1 << 16
# Keys written by the serde wrapper for global mode.
ATTR_CHUNK_INDEX = "chunk_index"
ATTR_NUM_CHUNKS = "num_chunks"


@dataclass(frozen=True)
class StreamingGeometry:
    """Geometry of one KV chunk and its serialized StreamingLLM form."""

    num_layers: int
    num_kv_heads: int
    num_tokens: int
    head_dim: int
    num_kept: int
    elem_size: int
    fused: bool
    mean_fill: bool
    encoding: int = _ENC_CHUNK

    @property
    def kv_shape(self) -> tuple[int, ...]:
        if self.fused:
            return (self.num_layers, self.num_tokens, self.num_kv_heads * 2 * self.head_dim)
        return (2, self.num_layers, self.num_tokens, self.num_kv_heads * self.head_dim)

    @property
    def index_bytes(self) -> int:
        # One index vector for the whole chunk: selection is position-only.
        return self.num_kept * 2 if self.encoding == _ENC_CHUNK else 0

    @property
    def payload_offset(self) -> int:
        end = HEADER_SIZE + self.index_bytes
        return (end + _PAYLOAD_ALIGN - 1) // _PAYLOAD_ALIGN * _PAYLOAD_ALIGN

    @property
    def payload_tokens(self) -> int:
        if self.encoding == _ENC_TOMBSTONE:
            return 0
        if self.encoding == _ENC_DENSE:
            return self.num_tokens
        return self.num_kept

    @property
    def payload_bytes(self) -> int:
        return (
            2 * self.num_layers * self.num_kv_heads * self.payload_tokens
            * self.head_dim * self.elem_size
        )

    @property
    def means_offset(self) -> int:
        return self.payload_offset + self.payload_bytes

    @property
    def means_bytes(self) -> int:
        if not self.mean_fill or self.encoding != _ENC_CHUNK:
            return 0
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.elem_size

    @property
    def payload_end(self) -> int:
        return self.means_offset + self.means_bytes

    @property
    def serialized_size(self) -> int:
        return (self.payload_end + _SIZE_ALIGN - 1) // _SIZE_ALIGN * _SIZE_ALIGN


def num_kept_tokens(num_tokens: int, keep_ratio: float, n_sink: int) -> int:
    """Tokens kept per chunk in ``chunk`` mode: never fewer than the sinks + 1."""
    num_keep = max(n_sink + 1, int(num_tokens * keep_ratio))
    return min(num_keep, num_tokens)


def streaming_indices(num_tokens: int, num_kept: int, n_sink: int) -> torch.Tensor:
    """The KVPress rule: sinks, then the most recent tokens; middle dropped."""
    if num_kept >= num_tokens:
        return torch.arange(num_tokens)
    sinks = min(n_sink, num_kept)
    recent = num_kept - sinks
    return torch.cat(
        [torch.arange(sinks), torch.arange(num_tokens - recent, num_tokens)]
    )


def _parse_layout(layout_desc: MemoryLayoutDesc, head_dim: int):
    if len(layout_desc.shapes) != 1:
        raise ValueError("streaming_llm supports one K/V buffer per object")
    shape = tuple(int(d) for d in layout_desc.shapes[0])
    if len(shape) == 4 and shape[0] == 1:
        shape = shape[1:]
    if len(shape) == 4 and shape[0] == 2:
        fused, (_, L, T, hidden), width = False, shape, head_dim
    elif len(shape) == 3:
        fused, (L, T, hidden), width = True, shape, 2 * head_dim
    else:
        raise ValueError(f"streaming_llm: unsupported KV shape {shape}")
    if hidden % width:
        raise ValueError(f"hidden {hidden} not a multiple of {width}")
    if T >= _MAX_TOKENS:
        raise ValueError("chunk too long for uint16 indices")
    elem = torch.empty((), dtype=layout_desc.dtypes[0]).element_size()
    return fused, L, T, hidden // width, elem


def _kv_view(tensor: torch.Tensor, geo: StreamingGeometry) -> torch.Tensor:
    """``[2, L, H, T, D]`` view of an L1 KV tensor."""
    if geo.fused:
        return tensor.view(
            geo.num_layers, geo.num_tokens, geo.num_kv_heads, 2, geo.head_dim
        ).permute(3, 0, 2, 1, 4)
    return tensor.view(
        2, geo.num_layers, geo.num_tokens, geo.num_kv_heads, geo.head_dim
    ).permute(0, 1, 3, 2, 4)


def _layout_of(obj: MemoryObj) -> MemoryLayoutDesc:
    return MemoryLayoutDesc(shapes=obj.get_shapes(), dtypes=obj.get_dtypes())


def _tensor(obj: MemoryObj, role: str) -> torch.Tensor:
    if obj.tensor is None:
        raise ValueError(f"streaming_llm: {role} MemoryObj has no tensor")
    return obj.tensor


class StreamingLLMSerializer(Serializer):
    """Keep attention sinks and the recency window; drop the middle.

    Args:
        keep_ratio: Fraction of each chunk kept in ``chunk`` mode.
        n_sink: Initial tokens always kept (KVPress default 4).
        window: Final tokens of the *request* stored dense in ``global`` mode.
        head_dim: Per-head hidden dimension.
        fill: ``"zero"`` or ``"mean"`` for dropped slots (chunk mode).
        mode: ``"chunk"`` or ``"global"``.
    """

    def __init__(
        self,
        keep_ratio: float = 0.9,
        n_sink: int = 4,
        window: int = 512,
        head_dim: int = 128,
        fill: str = "zero",
        mode: str = "chunk",
    ) -> None:
        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        if n_sink < 0 or window < 0 or head_dim <= 0:
            raise ValueError("n_sink, window must be >= 0 and head_dim > 0")
        if fill not in FILL_MODES:
            raise ValueError(f"fill must be one of {FILL_MODES}")
        if mode not in SELECTION_MODES:
            raise ValueError(f"mode must be one of {SELECTION_MODES}")
        self._keep_ratio, self._n_sink, self._window = keep_ratio, n_sink, window
        self._head_dim, self._fill, self._mode = head_dim, fill, mode

    # -- geometry ---------------------------------------------------------
    def _encoding_for(self, key: ObjectKey | None, num_tokens: int) -> int:
        """Decide dense / tombstone / chunk for this object."""
        if self._mode != "global" or key is None:
            return _ENC_CHUNK
        attrs = key.extra_attributes
        if ATTR_CHUNK_INDEX not in attrs or ATTR_NUM_CHUNKS not in attrs:
            return _ENC_CHUNK  # no request context: degrade to chunk mode
        idx, n = int(attrs[ATTR_CHUNK_INDEX]), int(attrs[ATTR_NUM_CHUNKS])
        window_chunks = -(-self._window // max(num_tokens, 1))  # ceil
        if idx == 0 or idx >= n - window_chunks:
            return _ENC_DENSE
        return _ENC_TOMBSTONE

    def geometry(
        self, layout_desc: MemoryLayoutDesc, key: ObjectKey | None = None
    ) -> StreamingGeometry:
        fused, L, T, H, elem = _parse_layout(layout_desc, self._head_dim)
        return StreamingGeometry(
            num_layers=L, num_kv_heads=H, num_tokens=T, head_dim=self._head_dim,
            num_kept=num_kept_tokens(T, self._keep_ratio, self._n_sink),
            elem_size=elem, fused=fused, mean_fill=self._fill == "mean",
            encoding=self._encoding_for(key, T),
        )

    def estimate_serialized_size(self, layout_desc: MemoryLayoutDesc) -> int:
        # Upper bound: the store allocates the temp buffer from this and the
        # serializer returns the bytes it actually wrote (tombstone: 4 KiB).
        # In chunk mode this is exact, as the fs adapter's O_DIRECT path needs.
        geo = self.geometry(layout_desc)
        if self._mode == "global":
            dense = StreamingGeometry(**{**geo.__dict__, "encoding": _ENC_DENSE})
            return dense.serialized_size
        return geo.serialized_size

    # -- serialize --------------------------------------------------------
    def serialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> int:
        geo = self.geometry(_layout_of(src), key)
        out = _tensor(dst, "dst").view(torch.uint8).reshape(-1)
        if out.numel() < geo.serialized_size:
            raise ValueError("streaming_llm: dst buffer too small")
        header = struct.pack(
            HEADER_FORMAT, MAGIC_BYTES, VERSION, geo.elem_size, int(geo.fused),
            FILL_MODES.index(self._fill), geo.encoding, geo.num_layers,
            geo.num_kv_heads, geo.num_tokens, geo.head_dim, geo.num_kept,
        )
        out[:HEADER_SIZE].copy_(torch.frombuffer(bytearray(header), dtype=torch.uint8))
        out[HEADER_SIZE : geo.payload_offset].zero_()

        if geo.encoding == _ENC_TOMBSTONE:
            out[geo.payload_offset : geo.serialized_size].zero_()
            return geo.serialized_size

        kv = _kv_view(_tensor(src, "src"), geo)
        if geo.encoding == _ENC_DENSE:
            out[geo.payload_offset : geo.payload_end].view(kv.dtype).view(kv.shape).copy_(kv)
            out[geo.payload_end : geo.serialized_size].zero_()
            return geo.serialized_size

        keep_idx = streaming_indices(geo.num_tokens, geo.num_kept, self._n_sink)
        out[HEADER_SIZE : HEADER_SIZE + geo.index_bytes].copy_(
            keep_idx.to(torch.int32).to(torch.uint16).view(torch.uint8)
        )
        # Position-only selection: one index_select along T serves every
        # (layer, head), no gather with an expanded index and no norm pass.
        packed = kv.index_select(3, keep_idx)
        out[geo.payload_offset : geo.means_offset].copy_(
            packed.reshape(-1).view(torch.uint8)
        )
        if geo.mean_fill:
            num_pruned = geo.num_tokens - geo.num_kept
            if num_pruned:
                means = (
                    (kv.sum(dim=3, dtype=torch.float32) - packed.sum(dim=3, dtype=torch.float32))
                    / num_pruned
                ).to(kv.dtype)
            else:
                means = torch.zeros((2, geo.num_layers, geo.num_kv_heads, geo.head_dim), dtype=kv.dtype)
            out[geo.means_offset : geo.payload_end].copy_(means.reshape(-1).view(torch.uint8))
        out[geo.payload_end : geo.serialized_size].zero_()
        return geo.serialized_size


class StreamingLLMDeserializer(Deserializer):
    """Restore a dense, tombstone, or chunk-pruned object to full shape."""

    def deserialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> None:
        data = _tensor(src, "src").view(torch.uint8).reshape(-1)
        if data.numel() < HEADER_SIZE:
            raise ValueError("streaming_llm: payload shorter than header")
        (magic, version, elem, fused, fill_code, enc, L, H, T, D, num_kept) = (
            struct.unpack(HEADER_FORMAT, bytes(data[:HEADER_SIZE].tolist()))
        )
        if magic != MAGIC_BYTES or version != VERSION:
            raise ValueError(f"streaming_llm: bad header {magic!r} v{version}")
        geo = StreamingGeometry(
            num_layers=L, num_kv_heads=H, num_tokens=T, head_dim=D, num_kept=num_kept,
            elem_size=elem, fused=bool(fused),
            mean_fill=fill_code == FILL_MODES.index("mean"), encoding=enc,
        )
        dst_t = _tensor(dst, "dst")
        dst_shape = tuple(dst_t.shape)
        if geo.fused and len(dst_shape) == 4 and dst_shape[0] == 1:
            dst_shape = dst_shape[1:]
        if dst_shape != geo.kv_shape or dst_t.element_size() != elem:
            raise ValueError("streaming_llm: payload layout does not match dst")
        if data.numel() < geo.serialized_size:
            raise ValueError("streaming_llm: payload truncated")
        dst_kv = _kv_view(dst_t, geo)

        if enc == _ENC_TOMBSTONE:
            dst_kv.zero_()
            return
        if enc == _ENC_DENSE:
            dst_kv.copy_(data[geo.payload_offset : geo.payload_end].view(dst_t.dtype).view(dst_kv.shape))
            return

        keep_idx = data[HEADER_SIZE : HEADER_SIZE + geo.index_bytes].view(torch.uint16).to(torch.int64)
        if keep_idx.numel() and keep_idx.max() >= T:
            raise ValueError("streaming_llm: kept index out of range")
        packed = data[geo.payload_offset : geo.means_offset].view(dst_t.dtype).view(2, L, H, num_kept, D)
        if geo.mean_fill:
            means = data[geo.means_offset : geo.payload_end].view(dst_t.dtype).view(2, L, H, 1, D)
            dst_kv.copy_(means.expand(2, L, H, T, D))
        else:
            dst_kv.zero_()
        # Same index for every (layer, head): one index_copy along T.
        dst_kv.index_copy_(3, keep_idx, packed)


def _create_streaming_llm_serde(kwargs: dict[str, object]) -> SerdeProcessor:
    known = {"keep_ratio", "n_sink", "window", "head_dim", "fill", "mode",
             "protected_prefix_layers", "max_workers"}
    unknown = set(kwargs) - known
    if unknown:
        raise ValueError(f"Unknown streaming_llm serde options {sorted(unknown)}")
    if int(kwargs.get("protected_prefix_layers", 0)):  # type: ignore[call-overload]
        raise ValueError("streaming_llm has no per-layer variant; protected_prefix_layers must be 0")
    serializer = StreamingLLMSerializer(
        keep_ratio=float(kwargs.get("keep_ratio", 0.9)),  # type: ignore[arg-type]
        n_sink=int(kwargs.get("n_sink", 4)),  # type: ignore[call-overload]
        window=int(kwargs.get("window", 512)),  # type: ignore[call-overload]
        head_dim=int(kwargs.get("head_dim", 128)),  # type: ignore[call-overload]
        fill=str(kwargs.get("fill", "zero")),
        mode=str(kwargs.get("mode", "chunk")),
    )
    return AsyncSerdeProcessor(
        serializer, StreamingLLMDeserializer(),
        max_workers=int(kwargs.get("max_workers", 1)),  # type: ignore[call-overload]
    )


register_serde_factory("streaming_llm", _create_streaming_llm_serde)
