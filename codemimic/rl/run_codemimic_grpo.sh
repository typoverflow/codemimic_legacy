#!/bin/bash
# CodeMimic single-turn GRPO launch (adapted from slime's geo3k_vlm example).
# Run INSIDE the slime docker container (codemimic-train), cwd = slime repo root:
#   docker exec codemimic-train bash /data/cgao304/dev/agentic/coda/codemimic/rl/run_codemimic_grpo.sh
#
# Requires on the host: sim reward service on 127.0.0.1:8100 (the container
# runs with --network host), and rl_data parquets built for the target tasks.
#
# Scale via env vars (defaults = the M4 smoke configuration):
#   CodeMimic_NUM_ROLLOUT   total rollout steps            (smoke 20; full ~400)
#   CodeMimic_ROLLOUT_BS    episodes per step              (smoke 8;  full 32)
#   CodeMimic_N_SAMPLES     GRPO samples per episode       (smoke 4;  full 8)
#   CodeMimic_EVAL_INTERVAL rollouts between evals         (smoke 10; full 20)
#   CodeMimic_SAVE_DIR      if set, save Megatron ckpts there
#   CodeMimic_SAVE_INTERVAL rollouts between ckpts         (default 50)
#   CodeMimic_RUN_NAME      wandb group                    (default qwen3-vl-8b)

set -ex

NUM_ROLLOUT=${CodeMimic_NUM_ROLLOUT:-20}
ROLLOUT_BS=${CodeMimic_ROLLOUT_BS:-8}
N_SAMPLES=${CodeMimic_N_SAMPLES:-4}
EVAL_INTERVAL=${CodeMimic_EVAL_INTERVAL:-10}
GLOBAL_BS=$((ROLLOUT_BS * N_SAMPLES))
OVER_SAMPLING_BS=$((ROLLOUT_BS * 3 / 2))
RUN_NAME=${CodeMimic_RUN_NAME:-qwen3-vl-8b}

CodeMimic_DIR="/data/cgao304/dev/agentic/coda"
SLIME_DIR="${CodeMimic_DIR}/third_party/slime"
MODEL_DIR="/scratch/cgao304/dev/agentic/coda/models/Qwen3-VL-8B-Instruct"
DATA_DIR="/scratch/cgao304/dev/agentic/coda/artifacts/rl_data"
NUM_GPUS=8

cd "${SLIME_DIR}"
# NOTE: geo3k's `pip install -U transformers` is intentionally NOT done here —
# transformers 5.15 ships a `qwen3_asr` config that collides with the image's
# sglang registering the same name (crash on import). Stock 5.12.1 supports
# Qwen3.5 fine.
pip install httpx  # for codemimic.sim.client

# Cleanup previous runs
pkill -9 sglang || true
sleep 3
ray stop --force || true
pkill -9 ray || true
pkill -9 slime || true
sleep 3

export PYTHONUNBUFFERED=1

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi

CKPT_ARGS=(
   --hf-checkpoint ${MODEL_DIR}
   --load ${MODEL_DIR}
   # arg validation checks supports_hf_weight_loading() BEFORE our --spec module
   # registers the qwen3_vl loader, and would null --load; it falls back to
   # --ref-load, so point that at the same HF dir (KL is off: no ref model is
   # actually instantiated). The real load path re-decides by file marker after
   # model build, when the loader IS registered.
   --ref-load ${MODEL_DIR}
)

ROLLOUT_ARGS=(
   --prompt-data ${DATA_DIR}/train.parquet
   --input-key problem
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --custom-rm-path codemimic.rl.reward_rm.custom_rm
   --custom-config-path ${CodeMimic_DIR}/codemimic/rl/config.yaml
   # sim-stat aggregation to wandb (rollout/sim/* and eval/*/sim/*); both hooks
   # return False so slime's default rollout/eval/perf logging still runs
   --custom-rollout-log-function-path codemimic.rl.wandb_log.log_rollout
   --custom-eval-rollout-log-function-path codemimic.rl.wandb_log.log_eval
   --dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std
   --over-sampling-batch-size ${OVER_SAMPLING_BS}
   --num-rollout ${NUM_ROLLOUT}
   --rollout-batch-size ${ROLLOUT_BS}
   --n-samples-per-prompt ${N_SAMPLES}
   --rollout-max-response-len 3072
   --rollout-temperature 1.0
   --global-batch-size ${GLOBAL_BS}
)

if [ -n "$CodeMimic_SAVE_DIR" ]; then
   CKPT_SAVE_ARGS=(
      --save ${CodeMimic_SAVE_DIR}
      --save-interval ${CodeMimic_SAVE_INTERVAL:-50}
   )
else
   CKPT_SAVE_ARGS=()
fi

MULTIMODAL_KEYS='{"image": "images"}'

EVAL_ARGS=(
   --eval-interval ${EVAL_INTERVAL}
   --eval-prompt-data codemimic ${DATA_DIR}/eval.parquet
   --n-samples-per-eval-prompt 1
   --eval-max-response-len 3072
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

# Speculative decoding from the geo3k example intentionally dropped for the
# smoke run (fewer failure modes); mem fraction lowered slightly to leave room
# for the sim service's EGL contexts. 8B dense: 4 engines x TP2.
SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 2
   --sglang-mem-fraction-static 0.65
   --sglang-cuda-graph-bs 1 2 4 8 16 32
   --sglang-max-running-requests 64
)

if [ -n "$WANDB_API_KEY" ]; then
   WANDB_ARGS=(
      --use-wandb
      --wandb-project codemimic-grpo
      --wandb-group ${RUN_NAME}
      --wandb-key ${WANDB_API_KEY}
      --disable-wandb-random-suffix
   )
else
   WANDB_ARGS=()
fi

# Qwen3-VL-8B dense: TP=2 WITHOUT --sequence-parallel (deepstack injection
# forbids SP and CP>1, but plain TP is fine — hidden states stay full-sequence
# replicated at layer boundaries). TP=2 halves optimizer/param memory per GPU
# and shards the vocab dim of the logits (the 4-5 GB train-step allocations
# that OOMed at TP=1).
BACKEND_ARGS=(
   --train-backend megatron
   --tensor-model-parallel-size 2
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --micro-batch-size 1
   # bound activation peaks: pack at most 6k tokens per GPU per micro-step
   --use-dynamic-batch-size
   --max-tokens-per-gpu 6144
)

# Qwen3-VL-8B language tower == Qwen3-8B; rope_theta differs (5e6).
MODEL_ARGS_ROTARY_BASE=5000000
source "${SLIME_DIR}/scripts/models/qwen3-8B.sh"
MODEL_ARGS+=(--spec codemimic.slime_ext.qwen3_vl get_qwen3_vl_model_provider)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus ${NUM_GPUS} --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/:${CodeMimic_DIR}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"expandable_segments:True\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"CodeMimic_SIM_URL\": \"http://127.0.0.1:8100\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node ${NUM_GPUS} \
   --multimodal-keys "${MULTIMODAL_KEYS}" \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${CKPT_SAVE_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${BACKEND_ARGS[@]} \
   --colocate
