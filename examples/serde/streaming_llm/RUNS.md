# StreamingLLM serde: runs that fill the paper's tables

All runs reuse `examples/serde/kvzap/run_kvzap_live.sh` and `kvzap_reuse_bench.py`
(serde-agnostic) with `SERDE=streaming_llm`. Same prompts, same scorer, same cgroup
sweep as the Adaptive-Norm rows, so every number lands in an existing table row.

| Table | Run | Env | Wall |
|---|---|---|---|
| VIII (quality) | MuSiQue 50 q, chunk mode, keep 0.90 and 0.75, mean fill | `SERDE=streaming_llm SLLM_MODE=chunk KEEP_RATIO={0.90,0.75} FILL=mean PROTECTED_PREFIX_LAYERS=0` | ~1 h |
| VIII (quality) | MuSiQue 50 q, global mode, window 512 | `SLLM_MODE=global SLLM_WINDOW=512` | ~30 min |
| III, IV, V (TTFT) | long + short synthetic sets, chunk 0.90 mean | as above, `PROMPT_SET={long,short}` | ~3 h |
| VI (bandwidth) | 8k, cgroup caps {2000,1000,700,500,300} MB/s, chunk 0.90 and global | `BW_CAP_MB=...` | ~3 h |
| VII (inputs) | derived from the rows above (bytes from L2 written, validity 1.0 by construction) | — | — |

Sanity checks before the sweeps:
1. `pytest tests/test_streaming_llm_serde.py` (round-trip, tombstone, sizes).
2. One 8k request in global mode: `lmcache.log` should show `num_chunks=32`, chunks 0 and 30-31
   stored at the dense size and chunks 1-29 at 4096 B; the hit must still cover 7,987 tokens.
