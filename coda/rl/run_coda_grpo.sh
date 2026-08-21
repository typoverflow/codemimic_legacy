#!/bin/bash
# CODA single-turn GRPO — smoke-scale launch (5-task subset).
# Adapted from third_party/slime/examples/geo3k_vlm/run_geo3k_qwen35.sh.
# Run INSIDE the slime docker container (coda-train), cwd = slime repo root:
#   docker exec coda-train bash /data/cgao304/dev/agentic/coda/coda/rl/run_coda_grpo.sh
#
# Requires on the host: sim reward service on 127.0.0.1:8100 (the container
# runs with --network host).

set -ex

CODA_DIR="/data/cgao304/dev/agentic/coda"
SLIME_DIR="${CODA_DIR}/third_party/slime"
MODEL_DIR="/scratch/cgao304/dev/agentic/coda/models/Qwen3-VL-8B-Instruct"
DATA_DIR="/scratch/cgao304/dev/agentic/coda/artifacts/rl_data"
NUM_GPUS=8

cd "${SLIME_DIR}"
# NOTE: geo3k's `pip install -U transformers` is intentionally NOT done here —
# transformers 5.15 ships a `qwen3_asr` config that collides with the image's
# sglang registering the same name (crash on import). Stock 5.12.1 supports
# Qwen3.5 fine.
pip install httpx  # for coda.sim.client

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
   --custom-rm-path coda.rl.reward_rm.custom_rm
   --custom-config-path ${CODA_DIR}/coda/rl/config.yaml
   # sim-stat aggregation to wandb (rollout/sim/* and eval/*/sim/*); both hooks
   # return False so slime's default rollout/eval/perf logging still runs
   --custom-rollout-log-function-path coda.rl.wandb_log.log_rollout
   --custom-eval-rollout-log-function-path coda.rl.wandb_log.log_eval
   --dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std
   --over-sampling-batch-size 12
   --num-rollout 20
   --rollout-batch-size 8
   --n-samples-per-prompt 4
   --rollout-max-response-len 3072
   --rollout-temperature 1.0
   --global-batch-size 32
)

MULTIMODAL_KEYS='{"image": "images"}'

EVAL_ARGS=(
   --eval-interval 10
   --eval-prompt-data coda ${DATA_DIR}/eval.parquet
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
      --wandb-project coda-grpo
      --wandb-group qwen3-vl-8b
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
MODEL_ARGS+=(--spec coda.slime_ext.qwen3_vl get_qwen3_vl_model_provider)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus ${NUM_GPUS} --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/:${CODA_DIR}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"expandable_segments:True\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"CODA_SIM_URL\": \"http://127.0.0.1:8100\"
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
   ${ROLLOUT_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${BACKEND_ARGS[@]} \
   --colocate
