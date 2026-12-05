#!/bin/zsh
# A foreground launcher for Qwen4-35B-A3B on a 32 GB M5 Air, built from this tree.
#
# The server runs in this terminal: Ctrl-C or closing the window stops it. Every flag below is the result of a
# measurement on this machine; tuning/RESULTS.md has the tables behind them.
#
#   ./qwen4-tuned.sh                # 150k context, port 8000
#   ./qwen4-tuned.sh --context 32k
#   ./qwen4-tuned.sh --port 8001

set -u

MODEL_DIR="$HOME/.cache/kapitsa/models/Qwen4-35B-A3B-MLX-4bit"
BIN="$HOME/coding/Kapitsa/build/kapitsa"
MODEL_ID="Qwen4-35B-A3B-MLX-4bit"
PORT=8000
CONTEXT="${Q4_CONTEXT:-150k}"
LOG_DIR="$HOME/coding/Kapitsa/tuning/logs"
LOG="$LOG_DIR/serve.log"

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
mkdir -p "$LOG_DIR"

[ -x "$BIN" ] || { echo "no build at $BIN (cd ~/coding/Kapitsa && cmake --build build --target kapitsa -j)"; exit 1; }
[ -d "$MODEL_DIR" ] || { echo "no model at $MODEL_DIR"; exit 1; }

# ---- the flags that survived the measurements ----
# 1) --idle-unload 0: the default (auto) releases the 20.5 GB of weights from the GPU after ten idle minutes under
#    memory pressure; the next request reads them again and rebuilds 97 pipelines. A day of logs had 2 unloads and 11
#    reloads. It does not raise decode, it removes a 3.6 s stall.
# 2) --spec 1: one MTP draft, not two (the default this tree now ships). A verify of R rows routes each row to its
#    own 8 experts, so depth 2 reads the union over 3 rows against depth 1's 2: 65.0 -> 72.7 tok/s at short context,
#    47.6 -> 49.4 at 51K, byte-identical text. Depth 3 and 4 are slower and change the output.
# 3) --slots 1: each slot holds its own KV, and on 32 GB a second slot buys no throughput.
# 4) --mem-budget: left at the default. Raising it to 29 GB makes the planner pick 4224-row chunks and a 95K prefill
#    goes from 142.0 s to 158.1 s.
# 5) --prefill-chunk: left at the planner's choice. On the default fp16 KV it picks 1024 rows because 2048-row
#    buffers would not leave a full 150k conversation in the budget, and 1024 is also the fastest here: 108.9 s
#    against 119.5 s for 2048 on a 78K prompt. Pinning 2048 only pays with NI_KV_I8=1 (105.9 s vs 137.5 for 1024).
# 6) --disk-cache: left at auto (about 11.4 GiB). It keeps the prefix cache across processes, so from the second
#    request of a session the prefill is nearly free.
# 7) NI_KV_I8: not set. The chunked-prefill crash is fixed, but decode is 4.9% slower and the planner spends the
#    freed memory on 4224-row chunks, which is 20% slower than 2048. With NI_KV_I8=1, also pin --prefill-chunk 2048.
# 8) NI_ANE_PROJ: not set. Qwen4's dense projections (1.20B parameters over the model) do run on the Neural Engine,
#    a load-time check puts them at 1.20% error and the answers are right, but they are 10% of a prefill and the M5's
#    GPU matrix units run them at the same speed, so there is no end-to-end gain.

while [ $# -gt 0 ]; do
  case "$1" in
    --context) shift; CONTEXT="${1:-$CONTEXT}" ;;
    --port)    shift; PORT="${1:-$PORT}" ;;
  esac
  shift
done

ARGS=(serve --model "$MODEL_DIR" --model-id "$MODEL_ID"
      --host 127.0.0.1 --port "$PORT"
      --context "$CONTEXT" --slots 1 --idle-unload 0 --spec 1 --local)

if lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
  echo "port $PORT is taken:"; lsof -nP -iTCP:$PORT -sTCP:LISTEN | tail -n +2; exit 1
fi

trap 'echo; echo "stopping..."; kill 0 2>/dev/null; exit 0' INT TERM HUP

echo "==============================================="
echo " Qwen4-35B-A3B  (Kapitsa, built from source)"
echo " context: $CONTEXT   slots 1   no idle unload"
echo " API:     http://127.0.0.1:$PORT/v1"
echo " stop:    Ctrl-C, or close this terminal"
echo "==============================================="

echo "=== start $(date '+%Y-%m-%d %H:%M:%S') context=$CONTEXT ===" >> "$LOG"
"$BIN" "${ARGS[@]}" 2>&1 | tee -a "$LOG"
echo
echo "server exited ($(date '+%H:%M:%S'))"
