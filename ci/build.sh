#!/bin/bash
# Jenkins "Execute shell" body:   bash ci/build.sh
# Needs env (Credentials Binding): KAGGLE_API_TOKEN, DOCKERHUB_USER, DOCKERHUB_TOKEN
set -euo pipefail
export PATH="$PATH:$HOME/.local/bin"
command -v kaggle >/dev/null 2>&1 || python3 -m pip install --user -q kaggle || pip3 install --user -q kaggle

KU="${KAGGLE_USERNAME:-amnabibi30}"
DOCKER_USER="${DOCKER_USER:-$DOCKERHUB_USER}"; DOCKER_TOKEN="${DOCKER_TOKEN:-$DOCKERHUB_TOKEN}"
export KAGGLE_USERNAME="$KU"
BATCH_DS="$KU/food101-batch-data"
CKPT_DS="$KU/food101-checkpoint"
KERNEL="$KU/food101-auto-retrain"
IMAGE="$DOCKER_USER/fa23-bcs-016-food101"
APP_URL="${APP_URL:-http://127.0.0.1:8000}"
ACCEL="${ACCEL:-NvidiaTeslaT4}"          # T4 x2: confirm with: kaggle kernels push --help
PORT="${PORT:-8000}"
W="$WORKSPACE/.work"; rm -rf "$W"; mkdir -p "$W/batch" "$W/ckpt" "$W/out"

# ---- (1) batch file from the latest commit -----------------------------------
BATCH=$(git diff-tree --no-commit-id --name-only -r --diff-filter=AM HEAD -- data/ | grep -E '\.csv$' | tail -1 || true)
if [ -z "$BATCH" ]; then echo "No batch file in latest commit - nothing to do."; exit 0; fi
echo "Batch file: $BATCH"

upload_dataset () {   # $1=dir $2=owner/slug $3=title
  cat > "$1/dataset-metadata.json" <<J
{"title": "$3", "id": "$2", "licenses": [{"name": "CC0-1.0"}]}
J
  if kaggle datasets status "$2" >/dev/null 2>&1; then
    kaggle datasets version -p "$1" -m "build $BUILD_NUMBER"
  else
    kaggle datasets create -p "$1"      # private by default
  fi
}
wait_dataset () {
  for i in $(seq 1 60); do
    s=$(kaggle datasets status "$1" 2>&1 || true); echo "dataset $1: $s"
    echo "$s" | grep -qi "ready" && return 0
    sleep 10
  done
  echo "dataset not ready"; exit 1
}
cp "$BATCH" "$W/batch/"
upload_dataset "$W/batch" "$BATCH_DS" "food101 batch data"
wait_dataset "$BATCH_DS"

# ---- (2) start retraining on Kaggle (T4 x2) -----------------------------------
kaggle kernels push -p kaggle/ --accelerator "$ACCEL"
sleep 45

# ---- (3) poll, 40 min timeout --------------------------------------------------
END=$(( $(date +%s) + 2400 ))
while true; do
  s=$(kaggle kernels status "$KERNEL" 2>&1 || true); echo "$(date +%T) $s"
  if echo "$s" | grep -qi "complete"; then break; fi
  if echo "$s" | grep -qiE "error|cancel|fail"; then echo "Kaggle run failed"; exit 1; fi
  if [ "$(date +%s)" -gt "$END" ]; then echo "Kaggle run timed out"; exit 1; fi
  sleep 30
done

# ---- (4) download results ---------------------------------------------------------
kaggle kernels output "$KERNEL" -p "$W/out"
test -f "$W/out/model.pt" && test -f "$W/out/metrics.json"
cat "$W/out/metrics.json"

# ---- gate ----------------------------------------------------------------------------
CUR=$(curl -s -m 10 "$APP_URL/accuracy" | python3 -c 'import sys,json;print(json.load(sys.stdin)["accuracy"])' 2>/dev/null || echo 0)
NEW=$(python3 -c "import json;print(json.load(open('$W/out/metrics.json'))['accuracy'])")
echo "current=$CUR new=$NEW"

if python3 -c "import sys;sys.exit(0 if float('$NEW') > float('$CUR') else 1)"; then
  python3 - <<PY
import json
p="$W/out/metrics.json"; m=json.load(open(p)); m["model_version"]="build-$BUILD_NUMBER"
json.dump(m, open(p,"w"), indent=4)
PY
  cp "$W/out/model.pt" "$W/out/metrics.json" "$W/ckpt/"
  upload_dataset "$W/ckpt" "$CKPT_DS" "food101 checkpoint"

  cp "$W/out/model.pt" "$W/out/metrics.json" app/
  echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  docker push "$IMAGE:latest"
  docker push "$IMAGE:build-$BUILD_NUMBER"
  # free the port whatever the old container is called, keep it for rollback
  OLD=$(docker ps -q --filter "publish=$PORT" || true)
  PREV=$(docker inspect -f '{{.Image}}' $OLD 2>/dev/null | head -1 || true)
  [ -n "$OLD" ] && docker rm -f $OLD >/dev/null
  docker rm -f food101-api >/dev/null 2>&1 || true
  docker run -d --name food101-api --restart always -p "$PORT:8000" "$IMAGE:latest"
  ok=0
  for i in $(seq 1 30); do
    if curl -sf -m 5 "http://127.0.0.1:$PORT/accuracy" >/dev/null; then ok=1; break; fi
    sleep 5
  done
  if [ "$ok" != 1 ]; then
    echo "New container failed health check - rolling back"
    docker logs --tail 30 food101-api || true
    docker rm -f food101-api >/dev/null 2>&1 || true
    [ -n "$PREV" ] && docker run -d --name food101-api --restart always -p "$PORT:8000" "$PREV" || true
    exit 1
  fi
  curl -s "http://127.0.0.1:$PORT/accuracy"; echo
  echo "model deployed"
else
  echo "model rejected"
fi
