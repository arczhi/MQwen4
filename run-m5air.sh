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

# 20.5 GB of weights stay resident and the 150k KV cache takes 3.9 GB, so a run needs about 24.4 GB. Starting short
# of that does not fail cleanly: macOS starts swapping, unpins the weights, decode falls from 50-72 tok/s to 22-28,
# and the whole machine gets sluggish. The gate is the system's own pressure reading, not a page count: macOS keeps
# active pages busy with file cache, so free + inactive + speculative reads low (19 GB on an idle 32 GB Mac) while
# memory_pressure reports 90% free.
free_pct=$(memory_pressure 2>/dev/null | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p')
page=$(vm_stat | sed -n 's/.*page size of \([0-9]*\) bytes.*/\1/p')
avail_pages=$(vm_stat | awk -F: '
  /Pages free|Pages inactive|Pages speculative|Pages purgeable/ { gsub(/[ .]/, "", $2); s += $2 }
  END { print s + 0 }')
avail_gb=$(( avail_pages * page / 1000000000 ))

# a second copy of the model would need another 24 GB it does not have
# (-x on the process name, not -f on the command line: a shell that merely mentions the server would match -f)
if pgrep -x kapitsa >/dev/null 2>&1; then
  echo "another kapitsa process is already running; stop it first (it holds 20.5 GB)" >&2
  ps -o pid,rss,etime,comm -p "$(pgrep -x kapitsa | tr '\n' ',' | sed 's/,$//')" >&2
  exit 1
fi

if [[ -n "$free_pct" ]] && (( free_pct < 45 )); then
  echo "refusing to start: memory is ${free_pct}% free (${avail_gb} GB reclaimable), this configuration needs" >&2
  echo "about 24 GB. Quit what you are not using. Forcing it here is what leads to swap, unpinned weights and a" >&2
  echo "machine that has to be rebooted." >&2
  exit 1
elif [[ -n "$free_pct" ]] && (( free_pct < 65 )); then
  echo "warning: memory is ${free_pct}% free (${avail_gb} GB reclaimable), the run wants about 24 GB;" >&2
  echo "         expect pressure and 22-28 tok/s once the weights lose their wired status" >&2
fi

# swap already in use means the machine was under pressure before the model even started
swap_used=$(sysctl -n vm.swapusage 2>/dev/null | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p')
if [[ -n "$swap_used" ]] && awk -v s="$swap_used" 'BEGIN { exit !(s > 1024) }'; then
  echo "note: ${swap_used} MB of swap already in use; the model will compete for pages" >&2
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
