#!/usr/bin/env bash
# Held-out eval of a closed model through its provider's own API (not OpenRouter), 16 attempts per case.
#   bash repair_training/direct_eval.sh openai  gpt-5.4-mini
#   bash repair_training/direct_eval.sh mistral mistral-medium-latest
# Keys come from .env (OPENAI_API_KEY / MISTRAL_API_KEY) and are attached to this run only, as EXTERNAL_API_KEY.
# The judge still uses OPENROUTER_API_KEY. Pass "--list" as the model to print the provider's model ids.
set -euo pipefail
cd "$(dirname "$0")/.."
provider=${1:?openai|mistral}; model=${2:?model id, or --list}; workers=${3:-8}
set -a; . <(tr -d '\r' < .env | grep -E '^[A-Za-z_]+=.'); set +a
case $provider in
  openai)  url=https://api.openai.com; key=${OPENAI_API_KEY:?add OPENAI_API_KEY to .env}; style=openai ;;
  mistral) url=https://api.mistral.ai; key=${MISTRAL_API_KEY:?add MISTRAL_API_KEY to .env}; style=plain ;;
  *) echo "provider must be openai or mistral"; exit 2 ;;
esac
ids=$(curl -fsS "$url/v1/models" -H "Authorization: Bearer $key" | python -c "import json,sys; print('\n'.join(sorted(m['id'] for m in json.load(sys.stdin)['data'])))")
if [ "$model" = "--list" ]; then echo "$ids"; exit 0; fi
grep -qx "$model" <<<"$ids" || { echo "$provider has no model '$model'; run with --list"; exit 2; }
samples=${SAMPLES:-16}; examples=${EXAMPLES:-0}
name=direct-$provider-$(echo "$model" | tr '/.' '--')-s$samples${TAG:-}
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' PYTHONUTF8=1 EXTERNAL_API_KEY=$key EVAL_APP_NAME=$name \
  EXTERNAL_API_STYLE=$style
python -m modal run -m repair_training.modal_eval --run-id "$name" --external-model "$model" --external-url "$url" \
  --dataset-path ci_exports/split-v1/heldout/diagnosis_cases.jsonl --ci-dataset-root hf_stage/diag-v8-dec-s1-am/ci-dataset \
  --backend repair_training.judge_grader:build --num-examples "$examples" --num-samples "$samples" --max-workers "$workers" \
  --max-turns 12 --rollout-max-tokens 1024 --max-observation-chars 8000 --temperature 0.7
out=ci_exports/sweeps/external-h1/$name.json
python -m modal volume get --force halo-eval "results/$name/results.json" "$out" >/dev/null
python - "$out" <<'EOF'
import json, sys
s = [x for c in json.load(open(sys.argv[1])) for x in c["samples"]]
errs = [x.get("generation_error") or "" for x in s]
print(f"{sys.argv[1]}: {len(s)} attempts, {sum(map(bool, errs))} errors ({sum('429' in e for e in errs)} rate limits)")
EOF
