#!/usr/bin/env bash
# Reusable, bounded A56 run with honest telemetry.
#
#   TAG=qwen25_3b_a56_gpu_q8kv_16tok \
#   MODEL=/data/local/tmp/qwen2.5_3b_v5.exyllm \
#   PACKAGE=local_artifacts/models/qwen2.5_3b_v5.exyllm \
#   TOKENS=16 SEQ=128 GPU_CACHE_MB=256 EXTRA_FLAGS=--kv-q8 \
#   bash scripts/measure_a56_attempt.sh
#
# The device has 7.4 GiB RAM; a run may fail. The summary is only ok=true when
# the CLI generated tokens, and that is decided by the CLI JSON, not by us.
set -uo pipefail
export MSYS2_ARG_CONV_EXCL='*'
cd "$(dirname "$0")/.."

TAG=${TAG:?TAG is required}
MODEL=${MODEL:?MODEL is required}
PROMPT=${PROMPT:-"The capital of France is"}
TOKENS=${TOKENS:-16}
SEQ=${SEQ:-128}
GPU_CACHE_MB=${GPU_CACHE_MB:-256}
EXTRA_FLAGS=${EXTRA_FLAGS:---kv-q8}
BACKEND=${BACKEND:-gpu}
CAP_SECONDS=${CAP_SECONDS:-900}
SAMPLE_EVERY=${SAMPLE_EVERY:-10}
PACKAGE=${PACKAGE:-}

EVID=local_artifacts/evidence
JSON="$EVID/$TAG.json"
ERR="$EVID/$TAG.err"
EXIT_FILE="$EVID/$TAG.exit"
TEL="$EVID/$TAG.telemetry.json"
SAMPLES="$EVID/$TAG.samples.jsonl"
mkdir -p "$EVID"
: > "$SAMPLES"

mkdir -p local_artifacts/tmp
# Keep the generated runner inside the workspace: native adb.exe cannot resolve
# Git Bash's /tmp when MSYS2_ARG_CONV_EXCL disables path conversion.
RUNNER=$(mktemp "local_artifacts/tmp/a56_runner.XXXXXX.sh")
cat > "$RUNNER" <<EOF
#!/system/bin/sh
rm -f /data/local/tmp/attempt.json /data/local/tmp/attempt.err /data/local/tmp/attempt.exit
/data/local/tmp/exynova_cli llm $MODEL "$PROMPT" $TOKENS \\
  --backend $BACKEND --max-seq-len $SEQ --gpu-cache-mb $GPU_CACHE_MB $EXTRA_FLAGS --json \\
  > /data/local/tmp/attempt.json 2> /data/local/tmp/attempt.err
echo \\$? > /data/local/tmp/attempt.exit
EOF
adb push scripts/a56_sample.sh /data/local/tmp/exynova_sample.sh >/dev/null || { rm -f "$RUNNER"; exit 3; }
adb push "$RUNNER" /data/local/tmp/run_attempt.sh >/dev/null || { rm -f "$RUNNER"; exit 3; }
rm -f "$RUNNER"
adb shell 'chmod 755 /data/local/tmp/run_attempt.sh; rm -f /data/local/tmp/attempt.json /data/local/tmp/attempt.err /data/local/tmp/attempt.exit' >/dev/null
adb shell 'nohup sh /data/local/tmp/run_attempt.sh >/dev/null 2>&1 & echo started' >/dev/null
sleep 2
PID=$(adb shell pidof exynova_cli 2>/dev/null | tr -d '\r' | awk '{print $1}')
[ -z "${PID:-}" ] && PID=unknown

start=$(date +%s)
terminated=0
while :; do
  now=$(date +%s)
  elapsed=$((now - start))
  if [ "$PID" != "unknown" ]; then
    alive=$(adb shell "test -d /proc/$PID && echo yes || echo no" | tr -d '\r')
  else
    alive="no"
  fi
  sample=$(adb shell "sh /data/local/tmp/exynova_sample.sh $PID" | tr -d '')
  printf '{"t":%d,"elapsed_s":%d,"alive":"%s",%s}\n' "$now" "$elapsed" "$alive" "$sample" >> "$SAMPLES"
  if [ "$alive" = "no" ]; then
    has_exit=$(adb shell 'test -f /data/local/tmp/attempt.exit && echo yes || echo no' | tr -d '\r')
    [ "$has_exit" = "yes" ] && break
  fi
  if [ "$elapsed" -ge "$CAP_SECONDS" ]; then
    terminated=1
    [ "$PID" != "unknown" ] && adb shell "kill -9 $PID 2>/dev/null" >/dev/null
    sleep 2
    break
  fi
  sleep "$SAMPLE_EVERY"
done

adb pull /data/local/tmp/attempt.json "$JSON" >/dev/null 2>&1 || adb shell "cat /data/local/tmp/attempt.json" > "$JSON" 2>/dev/null
adb shell "cat /data/local/tmp/attempt.err" > "$ERR" 2>/dev/null
exit_code=$(adb shell 'cat /data/local/tmp/attempt.exit 2>/dev/null' | tr -d '\r')
[ -n "$exit_code" ] && printf '%s\n' "$exit_code" > "$EXIT_FILE"

python tools/summarize_a56_attempt.py \
  --samples "$SAMPLES" --json "$JSON" --err "$ERR" --out "$TEL" \
  --tag "$TAG" --model "$MODEL" --prompt "$PROMPT" --tokens "$TOKENS" \
  --seq "$SEQ" --gpu-cache-mb "$GPU_CACHE_MB" \
  --exit-code "${exit_code:-none}" --terminated "$terminated" \
  --cap-seconds "$CAP_SECONDS" --package "$PACKAGE"
rc=$?
echo "telemetry=$TEL"
exit $rc
