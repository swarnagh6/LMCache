#!/usr/bin/env bash
#
# Live KVZap reuse-vs-recompute run: vLLM computes KV, the LMCache MP server
# prunes it with the kvzap_heuristic serde on the way to L2 (local or remote
# storage), then the benchmark clears L1 and measures TTFT when the pruned KV
# is fetched back from L2 compared with full recomputation.
#
#   vLLM (GPU, LMCacheMPConnector) --gRPC--> lmcache server
#        L1 (CPU) --kvzap serialize--> L2 fs adapter (files under L2_PATH)
#        L2 --load--> kvzap deserialize (zero-fill pruned) --> L1 --> vLLM
#
# Defaults target Qwen/Qwen2.5-32B-Instruct on 2 GPUs (TP=2) (64 layers,
# 8 KV heads, head_dim 128, bf16: 256 KiB of KV per token). Its bf16 weights
# need ~65 GB, so 2 x A100-80GB fit comfortably; on 2 x A100-40GB use the AWQ
# checkpoint. A preflight checks GPUs, RAM, the L2 path and the serde.
#
# Set SERDE=none to run the same benchmark with raw (unpruned) L2 storage.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
if [ -d "${REPO_ROOT}/.venv/bin" ]; then
    export PATH="${REPO_ROOT}/.venv/bin:${PATH}"
fi

MODEL="${MODEL:-Qwen/Qwen2.5-32B-Instruct}"
TP="${TP:-2}"
GPU_DEVICES="${GPU_DEVICES:-0,1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"

LMCACHE_PORT="${LMCACHE_PORT:-6555}"
LMCACHE_HTTP_PORT="${LMCACHE_HTTP_PORT:-8080}"
VLLM_PORT="${VLLM_PORT:-8000}"
L1_SIZE_GB="${L1_SIZE_GB:-60}"
CHUNK_SIZE="${CHUNK_SIZE:-256}"

# L2 location. By default each run gets a fresh sub-directory of L2_ROOT;
# set L2_PATH to write the chunk files into one directory directly. Prompts
# carry a random per-run tag, so files left by earlier runs never produce
# hits; SEED only selects which prompts are asked.
L2_ROOT="${L2_ROOT:-/mnt/drives/nvme1n1/bm_offload_data}"
# O_DIRECT bypasses the page cache, so L2 reuse is read from the device
# rather than from RAM. Set to false for filesystems that refuse O_DIRECT.
USE_ODIRECT="${USE_ODIRECT:-true}"
SERDE="${SERDE:-kvzap_heuristic}"
SLLM_MODE="${SLLM_MODE:-chunk}"      # streaming_llm only: chunk | global
SLLM_SINK="${SLLM_SINK:-4}"
SLLM_WINDOW="${SLLM_WINDOW:-512}"
KEEP_RATIO="${KEEP_RATIO:-0.5}"
PROTECTED_PREFIX_LAYERS="${PROTECTED_PREFIX_LAYERS:-0}"
WINDOW_SIZE="${WINDOW_SIZE:-32}"
HEAD_DIM="${HEAD_DIM:-128}"
# Pruned-slot fill on load: zero, or mean (the pruned tokens' mean K/V).
FILL="${FILL:-zero}"
SERDE_WORKERS="${SERDE_WORKERS:-4}"

NUM_PROMPTS="${NUM_PROMPTS:-8}"
# Synthetic random-word prompts of PROMPT_TOKENS tokens, unless PROMPT_FILE
# names real QA data: musique, hotpotqa, or a local .json/.jsonl/.parquet.
PROMPT_TOKENS="${PROMPT_TOKENS:-8192}"
PROMPT_FILE="${PROMPT_FILE:-}"
if [ -n "$PROMPT_FILE" ]; then
    PROMPT_ARGS=(--prompt-file "$PROMPT_FILE")
    # Room for the model to reason before its <answer> tag.
    MAX_TOKENS="${MAX_TOKENS:-128}"
else
    PROMPT_ARGS=(--prompt-tokens "$PROMPT_TOKENS")
    MAX_TOKENS="${MAX_TOKENS:-32}"
fi

RUN_ID="$(date +%Y%m%d_%H%M%S)_${SERDE}_k${KEEP_RATIO}_${FILL}_p${PROTECTED_PREFIX_LAYERS}$([ "$SERDE" = streaming_llm ] && echo _${SLLM_MODE})"
OUT_DIR="${OUT_DIR:-${HOME}/kvzap_runs/${RUN_ID}}"
L2_PATH="${L2_PATH:-${L2_ROOT}/${RUN_ID}}"
SEED="${SEED:-0}"
mkdir -p "$OUT_DIR"

preflight() {
    local ok=1
    if ! command -v nvidia-smi > /dev/null; then
        echo "ERROR: nvidia-smi not found"; return 1
    fi
    local mem_mib
    for dev in ${GPU_DEVICES//,/ }; do
        mem_mib=$(nvidia-smi -i "$dev" --query-gpu=memory.total \
            --format=csv,noheader,nounits | tr -d ' ')
        echo "GPU $dev: $(nvidia-smi -i "$dev" --query-gpu=name \
            --format=csv,noheader), ${mem_mib} MiB"
        # bf16 32B weights are ~33 GB per GPU at TP=2; a 40 GB card keeps
        # only ~1-2 GB for KV, fewer tokens than MAX_MODEL_LEN.
        if [[ "$MODEL" == *32B* && "$MODEL" != *AWQ* && "$MODEL" != *GPTQ* \
              && $((mem_mib * TP)) -lt 140000 ]]; then
            echo "WARNING: ${MODEL} in bf16 does not leave room for KV on" \
                 "${TP} x ${mem_mib} MiB. Use 80 GB GPUs, or" \
                 "MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ (same KV geometry)," \
                 "or lower MAX_MODEL_LEN."
        fi
    done
    if ! mkdir -p "$L2_PATH" 2> /dev/null \
            || ! touch "$L2_PATH/.write_test" 2> /dev/null; then
        echo "ERROR: cannot write to $L2_PATH"; ok=0
    else
        rm -f "$L2_PATH/.write_test"
        echo "L2 path: $L2_PATH ($(df -h --output=avail "$L2_PATH" | tail -1 | tr -d ' ') free)"
    fi
    local avail_gb
    avail_gb=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    if [ "$avail_gb" -lt $((L1_SIZE_GB + 16)) ]; then
        echo "ERROR: ${avail_gb} GB RAM available; L1_SIZE_GB=${L1_SIZE_GB}" \
             "plus ~16 GB for vLLM is needed. Lower L1_SIZE_GB."; ok=0
    fi
    if ! python -c "from lmcache.v1.distributed.serde import get_registered_serde_types as g; \
assert 'kvzap_heuristic' in g()" 2> /dev/null; then
        echo "ERROR: lmcache with the kvzap_heuristic serde is not importable"; ok=0
    fi
    for tool in lmcache vllm curl; do
        command -v "$tool" > /dev/null || { echo "ERROR: $tool not on PATH"; ok=0; }
    done
    [ "$ok" = 1 ]
}
preflight || exit 1

if [ "$SERDE" = "none" ]; then
    L2_ADAPTER_JSON="{\"type\": \"fs\", \"base_path\": \"${L2_PATH}\", \"use_odirect\": ${USE_ODIRECT}}"
elif [ "$SERDE" = "streaming_llm" ]; then
    L2_ADAPTER_JSON=$(cat <<EOF
{
  "type": "fs", "base_path": "${L2_PATH}", "use_odirect": ${USE_ODIRECT},
  "serde": { "type": "streaming_llm", "mode": "${SLLM_MODE}",
             "keep_ratio": ${KEEP_RATIO}, "n_sink": ${SLLM_SINK}, "window": ${SLLM_WINDOW},
             "head_dim": ${HEAD_DIM}, "fill": "${FILL}", "max_workers": ${SERDE_WORKERS} }
}
EOF
)
else
    L2_ADAPTER_JSON=$(cat <<EOF
{
  "type": "fs",
  "base_path": "${L2_PATH}",
  "use_odirect": ${USE_ODIRECT},
  "serde": {
    "type": "${SERDE}",
    "keep_ratio": ${KEEP_RATIO},
    "window_size": ${WINDOW_SIZE},
    "head_dim": ${HEAD_DIM},
    "fill": "${FILL}",
    "protected_prefix_layers": ${PROTECTED_PREFIX_LAYERS},
    "max_workers": ${SERDE_WORKERS}
  }
}
EOF
)
fi
echo "$L2_ADAPTER_JSON" > "$OUT_DIR/l2_adapter.json"

LMCACHE_PID=""
VLLM_PID=""
cleanup() {
    [ -n "$VLLM_PID" ] && kill "$VLLM_PID" 2>/dev/null || true
    [ -n "$LMCACHE_PID" ] && kill "$LMCACHE_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

# Waits for an HTTP endpoint, failing early if the serving process exits.
wait_for_url() {
    local url="$1" timeout="$2" pid="$3" elapsed=0
    until curl -sf "$url" > /dev/null 2>&1; do
        if ! kill -0 "$pid" 2> /dev/null; then
            echo "Process $pid exited before $url came up"
            return 1
        fi
        sleep 2
        elapsed=$((elapsed + 2))
        if [ "$elapsed" -ge "$timeout" ]; then
            echo "Timed out waiting for $url"
            return 1
        fi
    done
}

echo "=== LMCache server: L1 ${L1_SIZE_GB} GB, L2 ${L2_PATH}, serde ${SERDE} ==="
LMCACHE_CMD=(lmcache)
if [ "${DUMP_LMCACHE_STACKS:-0}" = 1 ]; then
    LMCACHE_CMD=(python -c 'import faulthandler, signal, sys; faulthandler.register(signal.SIGUSR1, all_threads=True); from lmcache.cli.main import main; sys.exit(main())')
fi
CUDA_VISIBLE_DEVICES="$GPU_DEVICES" "${LMCACHE_CMD[@]}" server \
    --l1-size-gb "$L1_SIZE_GB" \
    --chunk-size "$CHUNK_SIZE" \
    --eviction-policy LRU \
    --l2-store-policy default \
    --l2-prefetch-policy default \
    --l2-adapter "$L2_ADAPTER_JSON" \
    --port "$LMCACHE_PORT" \
    --http-port "$LMCACHE_HTTP_PORT" \
    > "$OUT_DIR/lmcache.log" 2>&1 &
LMCACHE_PID=$!
wait_for_url "http://localhost:${LMCACHE_HTTP_PORT}/healthcheck" 120 "$LMCACHE_PID" || {
    tail -50 "$OUT_DIR/lmcache.log"; exit 1;
}

echo "=== vLLM: ${MODEL}, TP=${TP} ==="
KV_TRANSFER_CONFIG=$(cat <<EOF
{
  "kv_connector": "LMCacheMPConnector",
  "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
  "kv_role": "kv_both",
  "kv_load_failure_policy": "recompute",
  "kv_connector_extra_config": {"lmcache.mp.port": ${LMCACHE_PORT}}
}
EOF
)
# Prefix caching is off so repeated requests are served by LMCache, not by
# vLLM's GPU prefix cache. VLLM_PORT is unset because vLLM reads it as an
# internal port, not the API port.
env -u VLLM_PORT CUDA_VISIBLE_DEVICES="$GPU_DEVICES" \
vllm serve "$MODEL" \
    --port "$VLLM_PORT" \
    --tensor-parallel-size "$TP" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --no-enable-prefix-caching \
    --kv-transfer-config "$KV_TRANSFER_CONFIG" \
    > "$OUT_DIR/vllm.log" 2>&1 &
VLLM_PID=$!
wait_for_url "http://localhost:${VLLM_PORT}/v1/models" 1800 "$VLLM_PID" || {
    tail -50 "$OUT_DIR/vllm.log"; exit 1;
}

echo "=== Benchmark: ${NUM_PROMPTS} prompts (${PROMPT_ARGS[*]}) ==="
python "${SCRIPT_DIR}/kvzap_reuse_bench.py" \
    --model "$MODEL" \
    --vllm-url "http://localhost:${VLLM_PORT}" \
    --lmcache-url "http://localhost:${LMCACHE_HTTP_PORT}" \
    --num-prompts "$NUM_PROMPTS" \
    "${PROMPT_ARGS[@]}" \
    --max-tokens "$MAX_TOKENS" \
    --seed "$SEED" \
    --l2-path "$L2_PATH" \
    --output "$OUT_DIR/results.jsonl" || {
    benchmark_status=$?
    if [ "${DUMP_LMCACHE_STACKS:-0}" = 1 ]; then
        if kill -USR1 "$LMCACHE_PID" 2>/dev/null; then
            echo "Requested LMCache thread dump: $OUT_DIR/lmcache.log"
        fi
    fi
    exit "$benchmark_status"
}

curl -s "http://localhost:${LMCACHE_HTTP_PORT}/metrics" > "$OUT_DIR/lmcache_metrics.txt" || true
echo "Results and logs: $OUT_DIR"
