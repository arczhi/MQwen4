#!/bin/zsh
# End to end: start the server, a short request, an 8K-token request, the server's own numbers, stop.
# Runs inside one terminal session because the server's lifetime follows the terminal; that is the point.
set -u
cd "$HOME/coding/Kapitsa" || exit 1
LOG=tuning/logs/serve.log
rm -f "$LOG"
mkdir -p tuning/logs

./tuning/qwen4-tuned.sh > /tmp/e2e-run.log 2>&1 &
LAUNCHER=$!

printf "waiting"
for i in {1..120}; do
  if curl -s --max-time 2 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo " - ready (${i}s)"; break
  fi
  printf "."; sleep 1
done

echo
echo "=== request 1: short ==="
curl -s --max-time 180 http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-MLX-4bit","messages":[{"role":"user","content":"In one sentence, confirm you are working."}],"max_tokens":200,"temperature":0}' \
  | python3 -c "
import sys, json
d = json.load(sys.stdin)
m = d['choices'][0]['message']
print('reply:', ((m.get('content') or '').strip() or '(all of it in reasoning)')[:80])
u = d['usage']
print('tokens out:', u['completion_tokens'], '| server prefill:', u.get('kapitsa', {}).get('prefill_ms'), 'ms')
"

echo
echo "=== request 2: about 8K tokens of context ==="
python3 - <<'EOF'
import json, time, urllib.request
base = "Kapitsa runs mixture-of-experts models on Apple silicon. " * 700
payload = {"model": "Qwen4-35B-A3B-MLX-4bit",
           "messages": [{"role": "user", "content": base + "\n\nSummarise the text above in two sentences."}],
           "max_tokens": 200, "temperature": 0}
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                             data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
d = json.loads(urllib.request.urlopen(req, timeout=900).read())
body = d['choices'][0]['message']
print('reply:', ((body.get('content') or '').strip() or '(all of it in reasoning)')[:100])
print('wall time: %.1f s' % (time.time() - t0))
EOF

echo
echo "=== the server's own numbers ==="
grep "chat:" "$LOG" | tail -3

echo
echo "=== stopping ==="
kill -TERM $LAUNCHER 2>/dev/null
sleep 5
pgrep -f "kapitsa serve" >/dev/null && echo "processes left behind" || echo "stopped"
