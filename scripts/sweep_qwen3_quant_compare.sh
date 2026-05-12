#!/bin/bash
# Compare NVFP4 vs BF16 (unquantized) across concurrency levels for a Qwen3 family.
# Pick family via MODEL_FAMILY env var: qwen3_6_27b (default) | qwen3_32b
#
# Output layout:
#   $RESULT_DIR/
#     run_metadata.json
#     <quant>/server.log, server.pid, warmup.log
#     <quant>/c{C}_in{I}_out{O}_n{N}.json   (vllm bench serve --save-result)
#     <quant>/c{C}_in{I}_out{O}_n{N}.log
#     summary.csv                            (built incrementally)
#
set -euo pipefail

# ---- Config ----------------------------------------------------------------
HOST="0.0.0.0"
PORT="8000"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
INPUT_LEN="${INPUT_LEN:-1024}"
OUTPUT_LEN="${OUTPUT_LEN:-1024}"
CONCURRENCIES=(1 2 4 8 16 32 64 128 256 512 1024)
PROMPT_MULTIPLIER=5
MIN_PROMPTS=64
MAX_PROMPTS=5120
# Allow overriding the sweep grid without editing the script:
#   CONCURRENCIES_OVERRIDE="1024" bash sweep_qwen3_quant_compare.sh
if [ -n "${CONCURRENCIES_OVERRIDE:-}" ]; then
    read -ra CONCURRENCIES <<< "${CONCURRENCIES_OVERRIDE}"
fi
TP=1

# Pick which model family to sweep with MODEL_FAMILY env var.
#   qwen3_6_27b (default) — Qwen3.6-27B hybrid (linear+full attention) VL, dense 27B
#   qwen3_32b              — Qwen3-32B true dense, standard attention
MODEL_FAMILY="${MODEL_FAMILY:-qwen3_6_27b}"

# quant_tag : model_id : extra_env (semicolon-separated KEY=VAL pairs, or "-")
case "${MODEL_FAMILY}" in
  qwen3_6_27b)
    QUANTS=(
      "nvfp4:mmangkad/Qwen3.6-27B-NVFP4:-"
      "bf16:Qwen/Qwen3.6-27B:-"
    )
    ;;
  qwen3_32b)
    QUANTS=(
      "nvfp4:nvidia/Qwen3-32B-NVFP4:-"
      "bf16:Qwen/Qwen3-32B:-"
    )
    ;;
  *)
    echo "Unknown MODEL_FAMILY=${MODEL_FAMILY}. Pick: qwen3_6_27b | qwen3_32b" >&2
    exit 1
    ;;
esac

# Optional override from CLI: only run a subset of quants (e.g. "bf16")
ONLY_QUANT="${1:-}"

RESULT_DIR="${RESULT_DIR:-/root/qwen3_quant_sweep_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RESULT_DIR}"

# ---- Preflight -------------------------------------------------------------
CC=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader)
MAJOR=${CC%%.*}
if [ "${MAJOR}" -lt 10 ]; then
    echo "Requires Blackwell (compute_cap >= 10.0). Found: ${CC}" >&2
    exit 1
fi

# Emit run_metadata.json
python3 - "$RESULT_DIR" "$INPUT_LEN" "$OUTPUT_LEN" "${CONCURRENCIES[*]}" "$TP" "$MAX_MODEL_LEN" "${QUANTS[*]}" <<'PY'
import json, sys, subprocess, datetime
out, ilen, olen, concs, tp, mml, quants = sys.argv[1:]
def sh(c):
    try: return subprocess.check_output(c, shell=True, text=True).strip()
    except Exception as e: return f"err:{e}"
meta = {
    "started_at": datetime.datetime.utcnow().isoformat() + "Z",
    "gpu": sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader"),
    "driver": sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0"),
    "vllm_version": sh("/root/.venv/bin/python -c 'import importlib.metadata as m; print(m.version(\"vllm\"))'"),
    "input_len": int(ilen), "output_len": int(olen),
    "concurrencies": [int(x) for x in concs.split()],
    "tensor_parallel_size": int(tp), "max_model_len": int(mml),
    "quants": quants.split(),
}
import os
with open(os.path.join(out, "run_metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
PY

# ---- CSV header ------------------------------------------------------------
SUMMARY="${RESULT_DIR}/summary.csv"
if [ ! -f "${SUMMARY}" ]; then
  echo "quant,concurrency,num_prompts,input_len,output_len,request_throughput,output_throughput,total_token_throughput,mean_ttft_ms,p50_ttft_ms,p99_ttft_ms,mean_itl_ms,p99_itl_ms,mean_tpot_ms,p99_tpot_ms,mean_e2el_ms,p99_e2el_ms,duration_s" > "${SUMMARY}"
fi

# ---- Helpers ---------------------------------------------------------------
wait_for_server() {
    local pid="$1" log="$2"
    for i in $(seq 1 900); do
        if curl -sf "http://${HOST}:${PORT}/health" > /dev/null 2>&1; then
            echo "  server ready after ${i}s"
            return 0
        fi
        if ! kill -0 "${pid}" 2>/dev/null; then
            echo "SERVER DIED during startup. tail of log:" >&2
            tail -60 "${log}" >&2
            return 1
        fi
        sleep 1
    done
    echo "Timeout waiting for server" >&2
    return 1
}

stop_server() {
    local pid="$1"
    [ -z "${pid}" ] && return 0
    echo "  stopping server (parent pid=${pid}) + children"
    # Kill the parent and any descendants (api server child, engine workers).
    pkill -TERM -P "${pid}" 2>/dev/null || true
    kill -TERM "${pid}" 2>/dev/null || true
    for i in $(seq 1 60); do
        if ! pgrep -f 'vllm serve' > /dev/null 2>&1; then
            echo "  server fully stopped after ${i}s"
            return 0
        fi
        sleep 1
    done
    echo "  graceful stop timed out; SIGKILL"
    pkill -KILL -f 'vllm serve' 2>/dev/null || true
    sleep 2
}

CURRENT_SERVER_PID=""
cleanup() { stop_server "${CURRENT_SERVER_PID}"; }
trap cleanup EXIT INT TERM

# ---- Main loop -------------------------------------------------------------
for SPEC in "${QUANTS[@]}"; do
    TAG="${SPEC%%:*}"; REST="${SPEC#*:}"
    MODEL="${REST%%:*}"; ENV_PAIRS="${REST#*:}"

    if [ -n "${ONLY_QUANT}" ] && [ "${TAG}" != "${ONLY_QUANT}" ]; then
        echo ">>> skipping ${TAG} (ONLY_QUANT=${ONLY_QUANT})"
        continue
    fi

    QDIR="${RESULT_DIR}/${TAG}"
    mkdir -p "${QDIR}"
    SERVER_LOG="${QDIR}/server.log"
    echo
    echo "==================== ${TAG} : ${MODEL} ===================="

    # Apply per-quant env vars
    unset VLLM_USE_FLASHINFER_MOE_FP4
    if [ "${ENV_PAIRS}" != "-" ]; then
        IFS=';' read -ra PAIRS <<< "${ENV_PAIRS}"
        for kv in "${PAIRS[@]}"; do export "${kv?}"; done
    fi

    # Boot server. PATH must include /root/.venv/bin so JIT'd kernels can find `ninja`.
    # Extra server flags can be appended via SERVER_EXTRA_ARGS (space-separated string).
    # Per-quant override: NVFP4_EXTRA_ARGS / BF16_EXTRA_ARGS take precedence over SERVER_EXTRA_ARGS.
    case "${TAG}" in
      nvfp4) THIS_EXTRA="${NVFP4_EXTRA_ARGS:-${SERVER_EXTRA_ARGS:-}}" ;;
      bf16)  THIS_EXTRA="${BF16_EXTRA_ARGS:-${SERVER_EXTRA_ARGS:-}}" ;;
      *)     THIS_EXTRA="${SERVER_EXTRA_ARGS:-}" ;;
    esac
    echo "  server extra args: ${THIS_EXTRA:-<none>}"
    # shellcheck disable=SC2086
    PATH="/root/.venv/bin:${PATH}" "/root/.venv/bin/vllm" serve "${MODEL}" \
        --host "${HOST}" --port "${PORT}" \
        --tensor-parallel-size "${TP}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        ${THIS_EXTRA} \
        > "${SERVER_LOG}" 2>&1 &
    CURRENT_SERVER_PID=$!
    echo "${CURRENT_SERVER_PID}" > "${QDIR}/server.pid"
    echo "  server pid=${CURRENT_SERVER_PID}, log=${SERVER_LOG}"

    wait_for_server "${CURRENT_SERVER_PID}" "${SERVER_LOG}"

    # Warmup
    echo "  warming up..."
    "/root/.venv/bin/vllm" bench serve \
        --host "${HOST}" --port "${PORT}" \
        --model "${MODEL}" --trust-remote-code \
        --dataset-name random \
        --random-input-len "${INPUT_LEN}" --random-output-len "${OUTPUT_LEN}" \
        --ignore-eos \
        --max-concurrency 8 --num-prompts 16 \
        > "${QDIR}/warmup.log" 2>&1 || echo "  warmup FAILED (continuing)"

    # Sweep
    for C in "${CONCURRENCIES[@]}"; do
        N=$((C * PROMPT_MULTIPLIER))
        [ "${N}" -lt "${MIN_PROMPTS}" ] && N=${MIN_PROMPTS}
        [ "${N}" -gt "${MAX_PROMPTS}" ] && N=${MAX_PROMPTS}
        STEM="c${C}_in${INPUT_LEN}_out${OUTPUT_LEN}_n${N}"
        JSON="${STEM}.json"
        LOG="${QDIR}/${STEM}.log"
        echo "  -- ${TAG} concurrency=${C} num_prompts=${N}"

        START_TS=$(date +%s)
        if ! "/root/.venv/bin/vllm" bench serve \
            --host "${HOST}" --port "${PORT}" \
            --model "${MODEL}" --trust-remote-code \
            --dataset-name random \
            --random-input-len "${INPUT_LEN}" --random-output-len "${OUTPUT_LEN}" \
            --ignore-eos \
            --max-concurrency "${C}" --num-prompts "${N}" \
            --percentile-metrics ttft,tpot,itl,e2el \
            --metric-percentiles 50,90,99 \
            --save-result --save-detailed \
            --result-dir "${QDIR}" --result-filename "${JSON}" \
            > "${LOG}" 2>&1; then
            echo "    BENCH FAILED at c=${C}; see ${LOG}"
            continue
        fi
        END_TS=$(date +%s)
        DUR=$((END_TS - START_TS))

        # Append a CSV row
        python3 - "${QDIR}/${JSON}" "${TAG}" "${C}" "${N}" "${INPUT_LEN}" "${OUTPUT_LEN}" "${DUR}" "${SUMMARY}" <<'PY'
import json, sys
path, tag, c, n, ilen, olen, dur, csv_path = sys.argv[1:]
with open(path) as f: d = json.load(f)
def g(k): v = d.get(k); return "" if v is None else v
row = [tag, c, n, ilen, olen,
       g("request_throughput"), g("output_throughput"), g("total_token_throughput"),
       g("mean_ttft_ms"), g("p50_ttft_ms"), g("p99_ttft_ms"),
       g("mean_itl_ms"),  g("p99_itl_ms"),
       g("mean_tpot_ms"), g("p99_tpot_ms"),
       g("mean_e2el_ms"), g("p99_e2el_ms"),
       dur]
with open(csv_path, "a") as f:
    f.write(",".join(str(x) for x in row) + "\n")
PY
    done

    stop_server "${CURRENT_SERVER_PID}"
    CURRENT_SERVER_PID=""
done

echo
echo "Sweep done. summary=${SUMMARY}"
column -t -s ',' "${SUMMARY}"
