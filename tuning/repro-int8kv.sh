#!/bin/zsh
# The int8 KV defect: start a server with NI_KV_I8=1 (and the n-gram diagnostics), send one request long enough to
# need several prefill chunks, then show the fatal line and the diagnostics.
# usage: ./repro-int8kv.sh [prompt chars] [int8: 1 or 0]
set -u

MODEL_DIR="$HOME/.cache/kapitsa/models/Qwen4-35B-A3B-MLX-4bit"
BIN="$HOME/coding/Kapitsa/build/kapitsa"
MODEL_ID="Qwen4-35B-A3B-MLX-4bit"
PORT=8011
CTX_CHARS="${1:-40000}"
KV8="${2:-1}"
LOG=/tmp/int8-repro.log

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

: > "$LOG"
KVENV=""; [ "$KV8" = "1" ] && KVENV="NI_KV_I8=1"
env $KVENV NI_NGRAM_DEBUG=1 "$BIN" serve --model "$MODEL_DIR" --model-id "$MODEL_ID" \
  --host 127.0.0.1 --port "$PORT" --context 32k --slots 1 --idle-unload 0 --local >> "$LOG" 2>&1 &
SRV=$!
cleanup() { kill -TERM $SRV 2>/dev/null; wait $SRV 2>/dev/null; }
trap cleanup EXIT INT TERM

printf "waiting"
for i in $(seq 1 90); do
  if curl -s --max-time 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then echo " - ready (${i}s)"; break; fi
  printf "."; sleep 1
done

python3 - "$PORT" "$CTX_CHARS" <<'EOF'
import json, sys, time, urllib.request, os
port, chars = sys.argv[1], int(sys.argv[2])
base = "Kapitsa runs mixture-of-experts models on Apple silicon. "
body = "[s %s] " % os.urandom(4).hex() + base * max(1, chars // len(base))
payload = {"model": "Qwen4-35B-A3B-MLX-4bit",
           "messages": [{"role": "user", "content": body + "\n\nReply with the single word OK."}],
           "max_tokens": 24, "temperature": 0}
req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port,
                             data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    print("request ok: %.1fs, %d tokens out" % (time.time() - t0, d["usage"]["completion_tokens"]))
except Exception as e:
    print("request failed: %s" % e)
EOF

echo "=== diagnostics ==="
grep -E "ngram-debug|fatal|KV room|one conversation" "$LOG" | head -20
