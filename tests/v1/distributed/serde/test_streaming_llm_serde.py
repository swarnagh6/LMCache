# SPDX-License-Identifier: Apache-2.0
"""Round-trip and geometry tests for the StreamingLLM serde.

Runs standalone (stubs the lmcache base classes) and under pytest in-tree.
"""
import sys, types, time
from dataclasses import dataclass, field

import torch

# ---- minimal stubs so the serde imports without the MP server ------------
def _stub(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m

@dataclass
class MemoryLayoutDesc:
    shapes: list; dtypes: list
@dataclass
class ObjectKey:
    extra_attributes: dict = field(default_factory=dict)
class _Base:  # Serializer / Deserializer
    pass
_stub("lmcache"); _stub("lmcache.v1"); _stub("lmcache.v1.distributed")
_stub("lmcache.v1.distributed.api", MemoryLayoutDesc=MemoryLayoutDesc, ObjectKey=ObjectKey)
_stub("lmcache.v1.distributed.serde")
_stub("lmcache.v1.distributed.serde.async_processor", AsyncSerdeProcessor=object)
_stub("lmcache.v1.distributed.serde.base", Serializer=_Base, Deserializer=_Base, SerdeProcessor=object)
_stub("lmcache.v1.distributed.serde.factory", register_serde_factory=lambda *a, **k: None)
_stub("lmcache.v1.memory_management", MemoryObj=object)
import importlib.util as _iu
_spec=_iu.spec_from_file_location("streaming_llm_serde", __file__.rsplit("/tests/",1)[0]+"/lmcache/v1/distributed/serde/streaming_llm_serde.py")
S=_iu.module_from_spec(_spec); _spec.loader.exec_module(S)

class Obj:
    def __init__(self, t): self.tensor = t
    def get_shapes(self): return [tuple(self.tensor.shape)]
    def get_dtypes(self): return [self.tensor.dtype]

L, H, T, D = 64, 8, 256, 128          # Qwen2.5-32B, TP=2 -> 8 KV heads? (4 per rank; 8 shown for size)

def roundtrip(mode, fill, key=None, keep=0.9):
    ser = S.StreamingLLMSerializer(keep_ratio=keep, n_sink=4, window=512, head_dim=D, fill=fill, mode=mode)
    src = torch.randn(2, L, T, H * D, dtype=torch.float16)
    size = ser.estimate_serialized_size(MemoryLayoutDesc([src.shape], [src.dtype]))
    buf = torch.empty(size, dtype=torch.uint8)
    t0 = time.perf_counter(); n = ser.serialize(Obj(src), Obj(buf), key or ObjectKey()); ts = time.perf_counter() - t0
    dst = torch.empty_like(src)
    t0 = time.perf_counter(); S.StreamingLLMDeserializer().deserialize(Obj(buf[:n]), Obj(dst), key or ObjectKey()); td = time.perf_counter() - t0
    return ser, src, dst, n, size, ts, td

def test_chunk_mode_keeps_sinks_and_window():
    ser, src, dst, n, size, *_ = roundtrip("chunk", "zero")
    kept = S.streaming_indices(T, S.num_kept_tokens(T, 0.9, 4), 4)
    assert kept[:4].tolist() == [0, 1, 2, 3] and kept[-1] == T - 1 and len(kept) == 230
    assert torch.equal(dst[:, :, kept], src[:, :, kept])
    dropped = torch.ones(T, dtype=torch.bool); dropped[kept] = False
    assert dst[:, :, dropped].abs().sum() == 0
    assert n == size and n % 4096 == 0

def test_mean_fill_restores_pruned_mean():
    ser, src, dst, *_ = roundtrip("chunk", "mean")
    kept = S.streaming_indices(T, 230, 4); dropped = torch.ones(T, dtype=torch.bool); dropped[kept] = False
    want = src[:, :, dropped].float().mean(dim=2)           # [2, L, H*D]
    got = dst[:, :, dropped].float().mean(dim=2)
    assert torch.allclose(want, got, atol=2e-2)

def test_global_mode_tombstone_and_dense():
    for idx, n_chunks, want_enc in [(0, 32, S._ENC_DENSE), (15, 32, S._ENC_TOMBSTONE), (30, 32, S._ENC_DENSE), (31, 32, S._ENC_DENSE)]:
        key = ObjectKey({"chunk_index": idx, "num_chunks": n_chunks})
        ser, src, dst, n, size, *_ = roundtrip("global", "zero", key)
        if want_enc == S._ENC_TOMBSTONE:
            assert n == 4096 and dst.abs().sum() == 0, (idx, n)
        else:
            assert torch.equal(src, dst) and n == size

def test_byte_sizes_match_paper_model():
    g = S.StreamingLLMSerializer(keep_ratio=0.9, head_dim=D, fill="mean").geometry(MemoryLayoutDesc([(2, L, T, H * D)], [torch.float16]))
    dense = 2 * L * T * H * D * 2
    assert abs(g.serialized_size / dense - 0.90) < 0.01, g.serialized_size / dense

if __name__ == "__main__":
    for f in [test_chunk_mode_keeps_sinks_and_window, test_mean_fill_restores_pruned_mean,
              test_global_mode_tombstone_and_dense, test_byte_sizes_match_paper_model]:
        f(); print("ok ", f.__name__)
    # CPU timing of the restore path vs a kvzap-style per-(layer,head) scatter, same chunk
    _, src, dst, n, size, ts, td = roundtrip("chunk", "mean")
    print(f"streaming chunk/mean: serialize {ts*1e3:.1f} ms, deserialize {td*1e3:.1f} ms, {n/2**20:.1f} MiB")
    kv = src.view(2, L, T, H, D).permute(0, 1, 3, 2, 4)
    t0 = time.perf_counter()
    norms = torch.linalg.vector_norm(kv[0, :, :, :224].float(), dim=-1); _, hi = torch.topk(norms, 198, dim=-1, largest=False); hi, _ = torch.sort(hi)
    idx = torch.cat([hi, torch.arange(224, 256).view(1, 1, -1).expand(L, H, -1)], -1)
    packed = torch.gather(kv, 3, idx.unsqueeze(-1).expand(2, -1, -1, -1, D)); t1 = time.perf_counter()
    rest = torch.zeros_like(kv); rest.scatter_(3, idx.unsqueeze(-1).expand(2, -1, -1, -1, D), packed); t2 = time.perf_counter()
    print(f"kvzap-style  per-head: select+gather {(t1-t0)*1e3:.1f} ms, scatter {(t2-t1)*1e3:.1f} ms")
