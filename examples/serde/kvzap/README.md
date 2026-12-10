# KVZap heuristic serde: live reuse vs. recomputation

`kvzap_heuristic` prunes each KV chunk on its way from L1 to L2. Per
(layer, KV head) it keeps the most recent `window_size` tokens plus the
lowest key-L2-norm historical tokens, up to `keep_ratio` of the chunk. On
load the kept vectors are scattered back to their positions and the pruned
slots are filled with zeros, or with the mean K/V of the pruned tokens
(`"fill": "mean"`).

The serde reads layers, tokens and KV heads from each object's layout, so one
config works for every model, TP rank and partial chunk. Only `head_dim` must
match the model. It accepts both layouts the LMCache MP server builds for
vLLM: split `[2, layers, tokens, kv_heads * head_dim]` and fused
`[layers, tokens, kv_heads * 2 * head_dim]` (vLLM's unified KV cache, K and V
side by side per head). On GPU, LMCache's transfer path adds a leading
dimension of size 1 to the fused layout, `[1, layers, tokens, ...]`; that is
handled too. MLA models are not supported.

```
vLLM worker (GPU) --LMCacheMPConnector (gRPC)--> lmcache server
   L1 (CPU) --kvzap serialize (keep_ratio)--> L2 adapter (local or remote)
   L2 --load--> kvzap deserialize (zero-fill) --> L1 --> vLLM
```

The serialized size is fixed for a given layout and padded to 4 KiB, so the
serde can run on any L2 adapter (`fs` on a local or network mount, `s3`,
`valkey`, `nixl_store`), and the `fs` adapter can use O_DIRECT.

## Config

```json
{
  "type": "fs",
  "base_path": "/mnt/drives/nvme1n1/bm_offload_data",
  "use_odirect": true,
  "serde": {
    "type": "kvzap_heuristic",
    "keep_ratio": 0.5,
    "window_size": 32,
    "head_dim": 128,
    "fill": "zero",
    "max_workers": 4
  }
}
```

| Key | Default | Meaning |
|---|---|---|
| `keep_ratio` | `0.5` | Fraction of each chunk's tokens kept per (layer, KV head). |
| `window_size` | `32` | Most recent tokens of each chunk that are always kept (clamped to the budget). |
| `head_dim` | `128` | Model head dimension (Qwen2.5-32B: 128). |
| `fill` | `zero` | Pruned-slot fill on load: `zero`, or `mean` (mean K/V of the pruned tokens per (layer, KV head), ~0.4% more bytes at keep 0.5). |
| `max_workers` | `1` | Serde threads. Torch ops release the GIL, so more workers help on large chunks. |

Layer and head counts are not config keys; the factory rejects them.

## GPU server setup (2 x A100)

| Requirement | Value |
|---|---|
| GPUs | 2 x A100-80GB for bf16 Qwen2.5-32B (TP=2, ~33 GB weights per GPU). On 2 x A100-40GB use `MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ`; it has the same KV geometry. |
| Driver | >= 580 for the default CUDA 13 wheels; older drivers need the CUDA 12 path below. |
| CUDA toolkit | `nvcc` with the same major version as torch, for LMCache's CUDA kernels. |
| Host RAM | `L1_SIZE_GB` (default 60) + ~16 GB. |
| Disk | ~128 MiB per 1K prompt tokens at `keep_ratio` 0.5 (256 MiB unpruned); the default 8 x 8K run writes ~8 GiB. Files are never deleted. |

```bash
git clone <your fork> LMCache && cd LMCache && git checkout <this branch>
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements/build.txt
uv pip install vllm                      # pulls torch (CUDA 13 by default)
python -c "import torch; print(torch.__version__, torch.version.cuda)"
# CUDA 12 torch (driver < 580): also export LMCACHE_CUDA_MAJOR=12
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.0   # A100 = sm_80
uv pip install -e . --no-build-isolation
python -c "from lmcache.v1.distributed.serde import get_registered_serde_types as g; print(g())"
```

The last command must list `kvzap_heuristic`. `run_kvzap_live.sh` runs a
preflight (GPU memory, free RAM, writable L2 path, serde import) before
starting anything.

## Live run (Qwen2.5-32B)

`run_kvzap_live.sh` starts `lmcache server` with the serde, starts
`vllm serve` with `LMCacheMPConnector` (prefix caching off), and runs
`kvzap_reuse_bench.py`. For each prompt the benchmark records three TTFTs:

| Mode | What happens |
|---|---|
| `recompute` | First request: full prefill. KV is stored to L1 and pruned into L2. |
| `l2_reuse` | After the store settles and `POST /cache/clear` drops L1: pruned KV is loaded from L2 and restored. |
| `l1_reuse` | The same request again, served from L1. |

```bash
# 2 x A100-80GB, chunk files written to the local NVMe with O_DIRECT
L2_PATH=/mnt/drives/nvme1n1/bm_offload_data KEEP_RATIO=0.5 \
NUM_PROMPTS=8 PROMPT_TOKENS=8192 \
./examples/serde/kvzap/run_kvzap_live.sh

# Same run without pruning, for the raw L2 fetch baseline
SERDE=none L2_PATH=/mnt/drives/nvme1n1/bm_offload_data \
./examples/serde/kvzap/run_kvzap_live.sh
```

### Real documents and questions

`PROMPT_FILE` replaces the synthetic prompts with real passages and
questions, and scores every answer (exact match and token F1 against the
gold answers), so the summary shows the accuracy cost of pruning next to the
TTFT gain:

```bash
PROMPT_FILE=musique NUM_PROMPTS=50 SEED=1 KEEP_RATIO=0.5 \
L2_PATH=/mnt/drives/nvme1n1/bm_offload_data \
./examples/serde/kvzap/run_kvzap_live.sh
```

| `PROMPT_FILE` | Content | Prompt length (Qwen2.5 tokens) |
|---|---|---|
| `musique` | MuSiQue dev, 20 passages per 2-4 hop question | 1.1K-4.7K, median 2.6K |
| `hotpotqa` | HotpotQA distractor dev, 10 passages per question; needs `uv pip install pyarrow` | shorter |
| a file path | Local `.json`, `.jsonl` or `.parquet` with passages (`paragraphs`, `ctxs`, `contexts` or `context`), `question` and `answers` | - |

Named datasets download from the Hugging Face Hub on first use and are
cached. The prompt asks for the answer inside `<answer>` tags; `MAX_TOKENS`
defaults to 128 in this mode so the model can reason first.

Per mode, the summary adds `answer_accuracy`, `answer_f1_mean` and
`answer_tag_rate`. A low tag rate in the `recompute` row means the model
ignored the format or ran out of tokens, not that the cache hurt it. Each
row in `results.jsonl` holds the extracted `answer` and the `gold_answers`.

To measure the accuracy-versus-size trade-off, run the same questions
(same `SEED`) at several keep ratios and once without pruning:

```bash
for k in 0.5 0.75 0.9 1.0; do
  PROMPT_FILE=musique NUM_PROMPTS=50 SEED=1 KEEP_RATIO=$k \
  L2_PATH=/mnt/drives/nvme1n1/bm_offload_data ./examples/serde/kvzap/run_kvzap_live.sh
done
SERDE=none PROMPT_FILE=musique NUM_PROMPTS=50 SEED=1 \
L2_PATH=/mnt/drives/nvme1n1/bm_offload_data ./examples/serde/kvzap/run_kvzap_live.sh
```

`KEEP_RATIO=1.0` stores every token, so its `l2_reuse` accuracy should
match the `SERDE=none` baseline. Neither has to match `recompute` output
token for token: prefilling only the tail on top of loaded KV is not
bit-identical to one full prefill, and the difference can flip a greedy
token. Compare `answer_accuracy` over many questions, not single outputs.
Every run also starts its prompts with a different random tag, so compare
outputs within a run, not across runs.

Without `L2_PATH`, each run writes to a fresh sub-directory of `L2_ROOT`
(default `/mnt/drives/nvme1n1/bm_offload_data`). `USE_ODIRECT=true` (the
default) bypasses the page cache, so `l2_reuse` reads come from the NVMe
rather than RAM; the serde pads every chunk to a 4 KiB multiple for this.
Set `USE_ODIRECT=false` on filesystems that refuse O_DIRECT.

Each run writes `~/kvzap_runs/<run_id>/` (override with `OUT_DIR`) with `results.jsonl` (one row per
request: `ttft_s`, `latency_s`, `prompt_tokens`, `hit_tokens`, `text`), a
summary line, the adapter JSON, LMCache Prometheus metrics, and both server
logs. The summary reports mean, median and max TTFT per mode, the L2 speedup
over recomputation and L2 bytes written per prompt token.

For `l2_reuse` and `l1_reuse`, the summary also scores agreement with the
recompute response of the same prompt, which used uncompressed KV:
`f1_vs_recompute` (token F1) and `em_vs_recompute` (exact match after
normalization), from LMCache's bench scorers. They need no gold answers, so
they work with synthetic prompts too, and they separate what compression
changes from what the model gets wrong anyway. Full responses are compared
(greedy decoding), so a reworded but correct answer still lowers F1. Compare
the KVZap run's `l2_reuse` agreement with the `SERDE=none` run's: the
baseline is the floor set by reuse-vs-recompute rounding alone.

`hit_tokens` comes from vLLM's `vllm:external_prefix_cache_hits_total`
counter. A valid run has `l2_reuse_hit_fraction` close to 1 (only the
trailing partial chunk is recomputed) and `recompute_rows_with_hits` of 0.
The benchmark stops if L1 still holds objects after the clear.

Qwen2.5-32B KV is 256 KiB per token (64 layers, 8 KV heads, head_dim 128,
bf16). At TP=2 each rank stores its own 4 heads, so one 256-token chunk is
two 32 MiB objects unpruned, or two ~16.1 MiB files at `keep_ratio` 0.5. An
8K prompt writes about 1 GiB to L2.

### Zero fill vs. mean fill

Neither fill removes pruned tokens from attention; only masking in the
attention kernel does that.

- **Zero fill:** a zero key still scores 0, so each pruned slot takes
  softmax weight while contributing a zero value. Every head's output
  shrinks, and the error compounds across layers. Accuracy under zero fill
  is a pessimistic bound for KVZap.
- **Mean fill:** each pruned slot holds the mean K and V of that
  (layer, KV head)'s pruned tokens, so together they act as copies of an
  average pruned token. This keeps the output's scale, but because
  `exp(mean) <= mean(exp)` it under-weights pruned tokens that matched the
  query strongly. Keys are stored after RoPE, so their mean also blurs
  position. It is closer to eviction than zero fill, not equal to it.

Compare the two on the same questions:

```bash
for f in zero mean; do
  PROMPT_FILE=musique NUM_PROMPTS=50 KEEP_RATIO=0.5 FILL=$f \
  L2_PATH=/mnt/drives/nvme1n1/bm_offload_data ./examples/serde/kvzap/run_kvzap_live.sh
done
```

### Caveats

- Pruned slots are filled, not masked (see above). Output quality under
  this serde is an approximation of a masked-attention implementation of
  KVZap.
- `SEED` picks the prompts, so runs with the same `SEED` ask the same
  questions. Every prompt also starts with a random per-run tag, so chunk
  files left in a shared `L2_PATH` by earlier runs never produce hits.

## Without vLLM

```bash
python -m examples.serde.kvzap.test_l2_enablement l2_adapter_kvzap_heuristic.json
pytest -q tests/v1/distributed/serde/test_kvzap_heuristic.py
```

The first command round-trips one synthetic chunk through the configured fs
adapter and checks the file size and the restored values.
