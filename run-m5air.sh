#!/bin/zsh
# The one supported configuration: Qwen4-35B-A3B 4-bit on a MacBook Air M5, 32 GB.
#
# 150k context, one slot, weights kept wired, one MTP draft. Loopback only.
# Ctrl-C stops the server. Nothing here is tuned for any other Mac or model.
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${Q4_MODEL:-$HOME/.cache/kapitsa/models/Qwen4-35B-A3B-MLX-4bit}"
BIN="${KAPITSA:-./build/kapitsa}"
PORT="${Q4_PORT:-8000}"

if [[ ! -x "$BIN" ]]; then
  echo "no $BIN: build it first (cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j)" >&2
  exit 1
fi
if [[ ! -f "$MODEL/config.json" ]]; then
  echo "no model at $MODEL" >&2
  echo "huggingface-cli download nace-ai/Qwen4-35B-A3B-MLX-4bit --local-dir $MODEL" >&2
  exit 1
fi

# The weights are 20.5 GB resident plus a 3.9 GB KV cache at this context. Below
# roughly 25 GB free macOS unpins the weights and decode drops to 22-28 tok/s.
free_pct=$(memory_pressure 2>/dev/null | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p')
if [[ -n "$free_pct" && "$free_pct" -lt 20 ]]; then
  echo "warning: ${free_pct}% of memory free; the weights may lose their wired status" >&2
  echo "         quit what you are not using, or expect 22-28 tok/s instead of 50-66" >&2
fi

exec "$BIN" serve \
  --model "$MODEL" \
  --model-id Qwen4-35B-A3B-MLX-4bit \
  --host 127.0.0.1 \
  --port "$PORT" \
  --context 150k \
  --slots 1 \
  --idle-unload 0 \
  --spec 1 \
  --local
