#!/usr/bin/env bash
# Preview only by default. --prepare lays out the experiment but starts no trainer.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .env ]]; then
    while IFS='=' read -r key value; do
        if [[ "$key" == ART_* && -z "${!key:-}" ]]; then printf -v "$key" %s "$value"; fi
    done < .env
fi
mount=${ART_MOUNT:-/data/oss_bucket_0}
model=${ART_MODEL_DIR:-$mount/${ART_MODEL_KEY:?set ART_MODEL_KEY}}
data=${ART_DATA_DIR:-${ART_DATA:?set ART_DATA or ART_DATA_DIR}}
arm=${1:-evolve}
[[ "$arm" != train ]] || arm=evolve
unset EVOLVE_MODEL_BY_KIND EVOLVE_AUTHOR_MODEL EVOLVE_AUTHOR_BASE EVOLVE_AUTHOR_KEY_FILE
if [[ "$arm" == qwen27b ]]; then
    export EVOLVE_AUTHOR_MODEL=Qwen3.8-27B
    export EVOLVE_MODEL_BY_KIND="agent=$EVOLVE_AUTHOR_MODEL"
    export EVOLVE_AUTHOR_BASE=${ART_QWEN_BASE:?provide a dedicated Qwen Responses endpoint}
    export EVOLVE_AUTHOR_KEY_FILE=${ART_QWEN_KEY_FILE:?provide a separate local serving credential}
    test -s "$EVOLVE_AUTHOR_KEY_FILE" || { echo 'missing author credential' >&2; exit 2; }
fi
scratch=${ART_SCRATCH:-${TMPDIR:-/tmp}/artrl}/$arm
export TRL_VENV=${TRL_VENV:-$PWD/tmax/runbook/.venv}
export ART_RL_NO_SYSTEMD=1 TT_SANDBOX_BACKEND=rock
export RL_GPUS=${RL_GPUS:-0,1,2,3,4,5,6,7}
export SWE_DP_SHARD=${SWE_DP_SHARD:-4}
export ART_TRAIN_STEPS=${ART_TRAIN_STEPS:-300}
export ART_ROLLOUTS=${ART_ROLLOUTS:-1} ART_EVAL_ROLLOUTS=${ART_EVAL_ROLLOUTS:-1}
export ART_EDITORS=${ART_EDITORS:-1}
IFS=, read -ra devices <<< "$RL_GPUS"
evalset="$data/tb2_1_eval.jsonl"
: "${TT_ROCK_DOCKER_HOST:?set the private ROCK Docker socket}"
printf 'Scratch: %s\nExport: %s\n' "$scratch" "$mount/${ART_OUTPUT_KEY:?set ART_OUTPUT_KEY}/$arm"
case "$arm" in
  fixed|evolve|qwen27b)
    mode=--dry-run
    case "${2:-}" in
      --prepare) mode=--prepare-only ;;
      --run) mode=; export ART_FOREGROUND=1 ;;
      "") ;;
      *) echo "use --prepare or --run" >&2; exit 2 ;;
    esac
    rewriter=fixed
    unset SYNTH_ENV_FILE SYNTH_KEY_FILE SYNTH_API_BASE SYNTH_MODEL EVOLVE_CODEX_ACCOUNT_HOME EVOLVE_CODEX_AUTH_FILE
    if [[ "$arm" != fixed ]]; then
        rewriter=codex-api
        export EVOLVE_CODEX_WEB_SEARCH=disabled
        export SYNTH_MODEL=${ART_REWRITER_MODEL:-gpt-6.2-sol} SYNTH_EFFORT=${ART_EFFORT:-high}
        export SYNTH_API_BASE=${ART_API_BASE:?set ART_API_BASE} SYNTH_KEY_FILE=${ART_KEY_FILE:?set ART_KEY_FILE}
    fi
    mixes=("$data"/prepared/mixes/*/mix.jsonl)
    [[ ${#mixes[@]} == 1 && -f "${mixes[0]}" ]] || { echo 'Expected one prepared mix' >&2; exit 2; }
    exec bash tmax/runbook/repro_9b.sh ${mode:+"$mode"} --profile "nebula-9b-$arm" \
        --prepared-dir "$(dirname "${mixes[0]}")" --tb21 "$evalset" --root "$scratch/run" \
        --model "$model" --venv "$TRL_VENV" --ckpt-root "$scratch/checkpoints" \
        --rollout-concurrency "$ART_ROLLOUTS" --eval-concurrency "$ART_EVAL_ROLLOUTS" \
        --gpus "$RL_GPUS" --trainer-gpus "$SWE_DP_SHARD" --rewriter "$rewriter"
    ;;
  eval|inband)
    mode=--dry-run
    if [[ "$arm" == inband ]]; then
        evalset=${ART_INBAND_DATA:?provide a frozen evaluation subset}
        out=${ART_INBAND_OUT:?provide a fresh run directory}
        export SWE_TB2_VAL_K=12 SWE_TB2_VAL_TEMPERATURE=1 SWE_TB2_VAL_TOP_P=1
        export SWE_ROLLOUT_RECORDS=1 TMAX_AGENT=terminus
        unset SWE_VAL_SAMPLES SWE_TB2_CKPT
        case "${2:-}" in
            --run) mode= ;;
            "") ;;
            *) echo "inband accepts only --run" >&2; exit 2 ;;
        esac
    else
        out="$scratch/eval"
    fi
    # The upstream standalone eval defaults to a shorter context and 120 turns.
    export TMAX_TERMINUS_MAX_TURNS=300 SWE_TMAX_CONTEXT=225280 SWE_MAX_CONTEXT_LEN=223232
    export SWE_EVAL_MAX_TURNS=300 SWE_EVAL_MAX_MODEL_LEN=225280 SWE_EVAL_MAX_CONTEXT_LEN=223232
    export SWE_EVAL_AGENT_BUDGET_CAP_SEC=5400 SWE_EVAL_VERIFIER_BUDGET_CAP_SEC=900
    export SWE_EVAL_BUDGET_FLOOR_SEC=5400 SWE_EVAL_TIME_BUDGET_SEC=5400 SWE_EVAL_CONTEXT_NOTICE=0
    export SWE_GEN_BACKEND=torchtitan_wrapper SWE_GEN_VLLM_DEFAULT_COMPILE=0
    export SWE_GEN_DP=$((${#devices[@]} - SWE_DP_SHARD))
    (( SWE_GEN_DP >= 1 )) || { echo 'No evaluation GPU left' >&2; exit 2; }
    export SWE_NUM_GENERATORS=1 SWE_ROLLOUT_CONCURRENCY="$ART_EVAL_ROLLOUTS"
    exec bash tmax/runbook/eval.sh ${mode:+"$mode"} --model "$model" --data "$evalset" --out "$out"
    ;;
  *) echo "usage: bash nebula/plan.sh [fixed|evolve|qwen27b|eval|inband] [--prepare|--run]" >&2; exit 2 ;;
esac
