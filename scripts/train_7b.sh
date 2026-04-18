#!/bin/bash
# V4-9 Training Script for Qwen2.5-Coder-7B-Instruct
# Combined (Stage 1 (Rule-based) + Stage 2 (Incremental)) for Clause Credit Assignment
#
# Key Features:
# - Stage 1 (Rule-based): Certain diff types get immediate mapping
#   - row_order_diff → ORDER_BY (100%)
#   - row_dedup_diff → SELECT (100%)
#   - col_count_diff → SELECT, FROM
# - Stage 2 (Incremental): Uncertain diff types get narrowed by execution
#   - row_subset, row_disjoint → incremental execution to find causal clause
#
# Best of Both Worlds:
# - Fast for easy cases (rule-based)
# - Precise for hard cases (incremental)
#
# Dataset: SynSQL (train.parquet, test.parquet)

export VLLM_ATTENTION_BACKEND=XFORMERS

cd "$(dirname "$0")/.." # Project root

DATA_DIR_PATH=${DATA_DIR_PATH:-data}
MODEL_PATH=${MODEL_ROOT:-models}/Qwen2.5-Coder-7B-Instruct

RUN_ID=V4-9-combined
GPU_ENV=8GPU
MODEL_ENV=Qwen2.5-Coder-7B-Instruct
PROJECT_NAME=CA-SQL-V4

# For evaluation script generation
EVAL_NAME=v49_7b
EVAL_GPU_IDS=4,5,6,7
EVAL_TP_SIZE=4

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
    data.train_batch_size=64 \
    data.val_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=2048 \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.grad_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=80 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=80 \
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
    trainer.save_freq=62 \
    trainer.test_freq=62 \
    trainer.total_epochs=10 $@ 2>&1 | tee $LOG_PATH/$MODEL_ENV/v49_7b_reinforce.log

# Auto-generate evaluation script
echo ""
echo "=============================================="
echo "Training Complete! Generating eval script..."
echo "=============================================="
bash # generate_eval_sh.sh (update path) "$EXPERIMENT_NAME" "$EVAL_NAME" "$EVAL_GPU_IDS" "$EVAL_TP_SIZE"
