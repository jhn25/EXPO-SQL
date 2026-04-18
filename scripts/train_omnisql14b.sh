#!/bin/bash
# V4-9 Training Script for OmniSQL-14B (SFT model)
# Combined (Stage 1 (Rule-based) + Stage 2 (Incremental)) for Clause Credit Assignment
#
# NOTE: Download OmniSQL-14B first if not available:
#   huggingface-cli download seeklhy/OmniSQL-14B --local-dir ${MODEL_ROOT:-models}/OmniSQL-14B
#
# Key Features:
# - Stage 1 (Rule-based): Certain diff types get immediate mapping
# - Stage 2 (Incremental): Uncertain diff types get narrowed by execution
#
# Dataset: SynSQL (train.parquet, test.parquet)

export VLLM_ATTENTION_BACKEND=XFORMERS

cd "$(dirname "$0")/.." # Project root

DATA_DIR_PATH=${DATA_DIR_PATH:-data}
MODEL_PATH=${MODEL_ROOT:-models}/OmniSQL-14B

# Check if model exists
if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: OmniSQL-14B not found at $MODEL_PATH"
    echo "Please download first:"
    echo "  huggingface-cli download seeklhy/OmniSQL-14B --local-dir $MODEL_PATH"
    exit 1
fi

RUN_ID=V4-9-combined
GPU_ENV=8GPU
MODEL_ENV=OmniSQL-14B
PROJECT_NAME=CA-SQL-V4

# For evaluation script generation
EVAL_NAME=v49_omnisql14b
EVAL_GPU_IDS=0,1,2,3,4,5,6,7
EVAL_TP_SIZE=8

LOG_PATH=logs/$PROJECT_NAME
EXPERIMENT_NAME=$GPU_ENV-$MODEL_ENV-$RUN_ID

mkdir -p $LOG_PATH/$MODEL_ENV

set -x

nvidia-smi

python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=reinforce_plus_plus \
    algorithm.gamma=0 \
    use_token_level_reward=true \
    
    data.train_files=$DATA_DIR_PATH/train.parquet \
    data.val_files=$DATA_DIR_PATH/test.parquet \
    data.train_batch_size=32 \
    data.val_batch_size=32 \
    data.max_prompt_length=4096 \
    data.max_response_length=2048 \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=2e-7 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.grad_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=40 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=40 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.critic_warmup=0 \
    trainer.logger=['wandb'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.default_local_dir=$LOG_PATH/$EXPERIMENT_NAME \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=125 \
    trainer.test_freq=125 \
    trainer.total_epochs=7 $@ 2>&1 | tee $LOG_PATH/$MODEL_ENV/v49_omnisql14b_reinforce.log

# Auto-generate evaluation script
echo ""
echo "=============================================="
echo "Training Complete! Generating eval script..."
echo "=============================================="
bash # generate_eval_sh.sh (update path) "$EXPERIMENT_NAME" "$EVAL_NAME" "$EVAL_GPU_IDS" "$EVAL_TP_SIZE"
