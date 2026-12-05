#!/bin/zsh
# fp16 vs int8 KV, alternating (A/B/A/B) so thermal drift cannot decide the answer; reports the median.
# usage: ./ab-kv.sh [rounds] [prompt chars] [output tokens]
set -u
ROUNDS="${1:-3}"
CHARS="${2:-150000}"
OUT="${3:-400}"
cd "$HOME/coding/Kapitsa" || exit 1

declare -a A B
for i in $(seq 1 $ROUNDS); do
  echo "===== round $i ====="
  a=$(python3 tuning/bench.py --label "fp16-r$i" --ctx-chars "$CHARS" --out-tokens "$OUT" --cooldown 60 2>&1 | awk '/"decode_tps"/{gsub(/[^0-9.]/,"",$2); print $2}')
  echo "  fp16: $a tok/s"
  b=$(python3 tuning/bench.py --label "int8-r$i" --ctx-chars "$CHARS" --out-tokens "$OUT" --cooldown 60 --env NI_KV_I8=1 2>&1 | awk '/"decode_tps"/{gsub(/[^0-9.]/,"",$2); print $2}')
  echo "  int8: $b tok/s"
  A+=("$a"); B+=("$b")
done

python3 - "${A[@]}" -- "${B[@]}" <<'EOF'
import sys, statistics
args = sys.argv[1:]
i = args.index("--")
a = [float(x) for x in args[:i] if x]
b = [float(x) for x in args[i+1:] if x]
print()
print("fp16: %s  -> median %.1f" % (a, statistics.median(a)))
print("int8: %s  -> median %.1f" % (b, statistics.median(b)))
if a and b:
    print("delta: %+.1f%% (int8 against fp16)" % (100 * (statistics.median(b) / statistics.median(a) - 1)))
EOF
