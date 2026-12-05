#!/bin/sh
# Compare inferd and oMLX on the same MLX weights, one server at a time, with agent-test.
#   MODEL=~/models/Qwen3.5-9B-MLX-4bit INFERD=~/inferd-0.6.3 OMLX=omlx AGENTS=4 CTX=16k ./examples/compare_inferd_omlx.sh
set -e
: "${MODEL:?set MODEL to an MLX model folder}" "${INFERD:?set INFERD to an unpacked inferd release}"
OMLX=${OMLX:-omlx}; AGENTS=${AGENTS:-32}; CTX=${CTX:-16k}; OUT=${OUT:-agent-test-results.jsonl}
HERE=$(cd "$(dirname "$0")/.." && pwd); ID=$(basename "$MODEL")

python3 "$HERE/agent_test.py" --url http://127.0.0.1:8390 --agents "$AGENTS" --ctx "$CTX" --out "$OUT" \
  --label "inferd-fast-$AGENTS-$CTX" --inferd-start "$INFERD" --inferd-model "$MODEL" --inferd-preset fast

H=$(mktemp -d); mkdir -p "$H/models"; ln -s "$MODEL" "$H/models/$ID"
python3 "$HERE/agent_test.py" --url http://127.0.0.1:8391 --agents "$AGENTS" --ctx "$CTX" --out "$OUT" \
  --label "omlx-$AGENTS-$CTX" \
  --launch "$OMLX serve --base-path $H --model-dir $H/models --port 8391 --no-hf-cache --headless --max-concurrent-requests $AGENTS"
rm -rf "$H"
