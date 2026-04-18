# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

from verl import DataProto
import torch
from verl.utils.reward_score import synsql
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


def _select_rm_score_fn(data_source, use_token_level=False):
    """Select reward function for EXPO-SQL clause-level reward.

    Args:
        data_source: Name of the data source (e.g., 'synsql', 'bird')
        use_token_level: If True, return clause-level token reward function

    Returns:
        Tuple of (reward_function, is_token_level)
    """
    if "synsql" in data_source or "bird" in data_source:
        if use_token_level:
            return synsql.compute_clause_level_score, True
        else:
            return synsql.compute_score, False
    else:
        raise NotImplementedError(f"Unknown data_source: {data_source}")


class RewardManager():
    """The reward manager.

    V2 Update: Supports token-level (segment-level) reward assignment
    for clause-level credit in SQL tasks.

    V4 Update: Tracks uniform vs clause-level comparison ratio for Mismatch cases.

    V4-2 Update: Adds reasoning grounding support.

    V4-4 Update: Lower mismatch normal reward (0.1 instead of 0.5).
    """

    def __init__(self, tokenizer, num_examine, use_token_level_reward=True) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.use_token_level_reward = use_token_level_reward
        # V4: Track metrics for analysis
        self._reset_batch_metrics()
        # Epoch metrics (accumulated within epoch/checkpoint interval, reset after checkpoint save)
        self._reset_epoch_metrics()

    def _reset_epoch_metrics(self):
        """Reset epoch-level metrics. Called after checkpoint save."""
        self.epoch_metrics = {
            'match_total': 0,
            'mismatch_total': 0,
            'exec_error_total': 0,
            'format_error_total': 0,
        }

    def _reset_batch_metrics(self):
        """Reset batch-level metrics."""
        self.batch_metrics = {
            # Execution status counts
            'mismatch_total': 0,
            'mismatch_clause_level': 0,
            'mismatch_uniform': 0,
            'exec_error_total': 0,
            'format_error_total': 0,
            'match_total': 0,
            # Reasoning metrics
            'has_reasoning_total': 0,
            'no_reasoning_total': 0,
            'reasoning_grounding_success': 0,  # number of times reasoning was grounded to SQL
            'reasoning_grounding_fail': 0,     # reasoning present but grounding failed
            'reasoning_sentence_count': 0,     # total number of grounded reasoning sentences
            # Clause-level metrics
            'clause_counts': {
                'SELECT': 0, 'FROM': 0, 'WHERE': 0, 'GROUP': 0,
                'HAVING': 0, 'ORDER': 0, 'LIMIT': 0, 'JOIN': 0,
                'UNION': 0, 'INTERSECT': 0, 'EXCEPT': 0
            },
            'causal_clause_counts': {
                'SELECT': 0, 'FROM': 0, 'WHERE': 0, 'GROUP': 0,
                'HAVING': 0, 'ORDER': 0, 'LIMIT': 0, 'JOIN': 0,
                'UNION': 0, 'INTERSECT': 0, 'EXCEPT': 0
            },
            'error_clause_counts': {
                'SELECT': 0, 'FROM': 0, 'WHERE': 0, 'GROUP': 0,
                'HAVING': 0, 'ORDER': 0, 'LIMIT': 0, 'JOIN': 0,
                'UNION': 0, 'INTERSECT': 0, 'EXCEPT': 0
            },
            # Reward statistics
            'reward_sum_reasoning': 0.0,
            'reward_sum_sql': 0.0,
            'reward_count_reasoning': 0,
            'reward_count_sql': 0,
            # Per-clause reward sums
            'clause_reward_sums': {
                'SELECT': 0.0, 'FROM': 0.0, 'WHERE': 0.0, 'GROUP': 0.0,
                'HAVING': 0.0, 'ORDER': 0.0, 'LIMIT': 0.0, 'JOIN': 0.0,
                'UNION': 0.0, 'INTERSECT': 0.0, 'EXCEPT': 0.0
            },
            'clause_reward_counts': {
                'SELECT': 0, 'FROM': 0, 'WHERE': 0, 'GROUP': 0,
                'HAVING': 0, 'ORDER': 0, 'LIMIT': 0, 'JOIN': 0,
                'UNION': 0, 'INTERSECT': 0, 'EXCEPT': 0
            },
        }

    def get_batch_metrics(self):
        """Get current batch metrics and reset."""
        metrics = {}

        # ========== Execution Status Metrics ==========
        total_samples = (
            self.batch_metrics['match_total'] +
            self.batch_metrics['mismatch_total'] +
            self.batch_metrics['exec_error_total'] +
            self.batch_metrics['format_error_total']
        )

        if total_samples > 0:
            metrics['reward/exec_status/match_ratio'] = self.batch_metrics['match_total'] / total_samples
            metrics['reward/exec_status/mismatch_ratio'] = self.batch_metrics['mismatch_total'] / total_samples
            metrics['reward/exec_status/exec_error_ratio'] = self.batch_metrics['exec_error_total'] / total_samples
            metrics['reward/exec_status/format_error_ratio'] = self.batch_metrics['format_error_total'] / total_samples

        metrics['reward/exec_status/match_count'] = self.batch_metrics['match_total']
        metrics['reward/exec_status/mismatch_count'] = self.batch_metrics['mismatch_total']
        metrics['reward/exec_status/exec_error_count'] = self.batch_metrics['exec_error_total']
        metrics['reward/exec_status/format_error_count'] = self.batch_metrics['format_error_total']

        # Mismatch clause-level vs uniform
        mismatch_total = self.batch_metrics['mismatch_total']
        if mismatch_total > 0:
            metrics['reward/mismatch/clause_level_ratio'] = self.batch_metrics['mismatch_clause_level'] / mismatch_total
            metrics['reward/mismatch/uniform_ratio'] = self.batch_metrics['mismatch_uniform'] / mismatch_total
        metrics['reward/mismatch/clause_level_count'] = self.batch_metrics['mismatch_clause_level']
        metrics['reward/mismatch/uniform_count'] = self.batch_metrics['mismatch_uniform']

        # ========== Reasoning Metrics ==========
        reasoning_total = self.batch_metrics['has_reasoning_total'] + self.batch_metrics['no_reasoning_total']
        if reasoning_total > 0:
            metrics['reward/reasoning/has_reasoning_ratio'] = self.batch_metrics['has_reasoning_total'] / reasoning_total
            metrics['reward/reasoning/no_reasoning_ratio'] = self.batch_metrics['no_reasoning_total'] / reasoning_total

        metrics['reward/reasoning/has_reasoning_count'] = self.batch_metrics['has_reasoning_total']
        metrics['reward/reasoning/no_reasoning_count'] = self.batch_metrics['no_reasoning_total']

        # Reasoning grounding success rate
        grounding_attempts = self.batch_metrics['reasoning_grounding_success'] + self.batch_metrics['reasoning_grounding_fail']
        if grounding_attempts > 0:
            metrics['reward/reasoning/grounding_success_ratio'] = self.batch_metrics['reasoning_grounding_success'] / grounding_attempts

        metrics['reward/reasoning/grounding_success_count'] = self.batch_metrics['reasoning_grounding_success']
        metrics['reward/reasoning/grounding_fail_count'] = self.batch_metrics['reasoning_grounding_fail']
        metrics['reward/reasoning/avg_grounded_sentences'] = (
            self.batch_metrics['reasoning_sentence_count'] / max(1, self.batch_metrics['reasoning_grounding_success'])
        )

        # ========== Clause Distribution Metrics ==========
        # How often each clause type appears
        clause_total = sum(self.batch_metrics['clause_counts'].values())
        for clause_type, count in self.batch_metrics['clause_counts'].items():
            metrics[f'reward/clause_dist/{clause_type}_count'] = count
            if clause_total > 0:
                metrics[f'reward/clause_dist/{clause_type}_ratio'] = count / clause_total

        # ========== Causal Clause Metrics (for Mismatch) ==========
        causal_total = sum(self.batch_metrics['causal_clause_counts'].values())
        for clause_type, count in self.batch_metrics['causal_clause_counts'].items():
            if count > 0:
                metrics[f'reward/causal_clause/{clause_type}_count'] = count
                if causal_total > 0:
                    metrics[f'reward/causal_clause/{clause_type}_ratio'] = count / causal_total

        # ========== Error Clause Metrics (for Exec Error) ==========
        error_total = sum(self.batch_metrics['error_clause_counts'].values())
        for clause_type, count in self.batch_metrics['error_clause_counts'].items():
            if count > 0:
                metrics[f'reward/error_clause/{clause_type}_count'] = count
                if error_total > 0:
                    metrics[f'reward/error_clause/{clause_type}_ratio'] = count / error_total

        # ========== Per-Clause Reward Metrics ==========
        for clause_type in self.batch_metrics['clause_reward_sums'].keys():
            count = self.batch_metrics['clause_reward_counts'][clause_type]
            if count > 0:
                avg_reward = self.batch_metrics['clause_reward_sums'][clause_type] / count
                metrics[f'reward/clause_reward/{clause_type}_avg'] = avg_reward
                metrics[f'reward/clause_reward/{clause_type}_count'] = count

        # ========== Reasoning vs SQL Reward Comparison ==========
        if self.batch_metrics['reward_count_reasoning'] > 0:
            metrics['reward/segment/reasoning_avg'] = (
                self.batch_metrics['reward_sum_reasoning'] / self.batch_metrics['reward_count_reasoning']
            )
        if self.batch_metrics['reward_count_sql'] > 0:
            metrics['reward/segment/sql_avg'] = (
                self.batch_metrics['reward_sum_sql'] / self.batch_metrics['reward_count_sql']
            )

        # Update epoch metrics before reset
        self.epoch_metrics['match_total'] += self.batch_metrics['match_total']
        self.epoch_metrics['mismatch_total'] += self.batch_metrics['mismatch_total']
        self.epoch_metrics['exec_error_total'] += self.batch_metrics['exec_error_total']
        self.epoch_metrics['format_error_total'] += self.batch_metrics['format_error_total']

        self._reset_batch_metrics()
        return metrics

    def get_epoch_metrics(self):
        """Get epoch metrics (accumulated since last checkpoint). Used for checkpoint saving."""
        return self.epoch_metrics

    def reset_epoch_metrics(self):
        """Reset epoch metrics after checkpoint save."""
        self._reset_epoch_metrics()

    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets

        V2 Update: For synsql with use_token_level_reward=True, assigns different
        rewards to different clause segments instead of single scalar at the end.
        """

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            # select rm_score
            data_source = data_item.non_tensor_batch['data_source']
            compute_score_fn, is_token_level = _select_rm_score_fn(
                data_source,
                use_token_level=self.use_token_level_reward,
            )

            if is_token_level:
                # V2: Token-level (segment-level) reward assignment
                # Each clause segment gets different reward based on F1
                score, token_rewards, details = compute_score_fn(
                    solution_str=sequences_str,
                    ground_truth=ground_truth,
                    tokenizer=self.tokenizer,
                    seq_len=int(valid_response_length),
                    response_start=0,
                    data_source=data_source,
                )
                # Assign token-level rewards (truncate/pad to valid_response_length)
                actual_len = min(len(token_rewards), int(valid_response_length))
                reward_tensor[i, :actual_len] = token_rewards[:actual_len]

                # V4: Track exec status metrics
                exec_status = details.get('exec_status')
                if exec_status == 'Mismatch':
                    self.batch_metrics['mismatch_total'] += 1
                    mismatch_type = details.get('mismatch_comparison_type')
                    if mismatch_type == 'clause_level':
                        self.batch_metrics['mismatch_clause_level'] += 1
                    else:
                        self.batch_metrics['mismatch_uniform'] += 1
                elif exec_status == 'Unexecutable':
                    self.batch_metrics['exec_error_total'] += 1
                elif exec_status == 'Match':
                    self.batch_metrics['match_total'] += 1
                elif not details.get('format_correct', True):
                    self.batch_metrics['format_error_total'] += 1

                # ========== Extended Metrics Collection ==========
                # Reasoning metrics
                has_reasoning = details.get('has_reasoning', False)
                if has_reasoning:
                    self.batch_metrics['has_reasoning_total'] += 1
                else:
                    self.batch_metrics['no_reasoning_total'] += 1

                # Reasoning grounding metrics
                reasoning_positions = details.get('reasoning_token_positions')
                if has_reasoning:
                    if reasoning_positions and len(reasoning_positions) > 0:
                        self.batch_metrics['reasoning_grounding_success'] += 1
                        self.batch_metrics['reasoning_sentence_count'] += len(reasoning_positions)
                    else:
                        self.batch_metrics['reasoning_grounding_fail'] += 1

                # Clause distribution metrics
                clause_positions = details.get('clause_token_positions')
                if clause_positions:
                    for clause_type, (start, end) in clause_positions.items():
                        # Normalize clause type (e.g., 'GROUP BY' -> 'GROUP')
                        normalized_type = clause_type.split()[0].upper()
                        if normalized_type in self.batch_metrics['clause_counts']:
                            self.batch_metrics['clause_counts'][normalized_type] += 1

                            # Calculate average reward for this clause
                            if start < len(token_rewards) and end <= len(token_rewards):
                                clause_reward = token_rewards[start:end].mean().item()
                                self.batch_metrics['clause_reward_sums'][normalized_type] += clause_reward
                                self.batch_metrics['clause_reward_counts'][normalized_type] += 1

                                # Track SQL segment reward
                                self.batch_metrics['reward_sum_sql'] += clause_reward
                                self.batch_metrics['reward_count_sql'] += 1

                # Causal clause metrics (for Mismatch)
                causal_clauses = details.get('causal_clauses')
                if exec_status == 'Mismatch' and causal_clauses:
                    for clause_type in causal_clauses:
                        normalized_type = clause_type.split()[0].upper()
                        if normalized_type in self.batch_metrics['causal_clause_counts']:
                            self.batch_metrics['causal_clause_counts'][normalized_type] += 1

                # Error clause metrics (for Exec Error)
                error_clauses = details.get('error_clauses')
                if exec_status == 'Unexecutable' and error_clauses:
                    for clause_type in error_clauses:
                        normalized_type = clause_type.split()[0].upper()
                        if normalized_type in self.batch_metrics['error_clause_counts']:
                            self.batch_metrics['error_clause_counts'][normalized_type] += 1

                # Reasoning segment reward
                if reasoning_positions and len(reasoning_positions) > 0:
                    for start, end, grounded_clause in reasoning_positions:
                        if start < len(token_rewards) and end <= len(token_rewards):
                            reasoning_reward = token_rewards[start:end].mean().item()
                            self.batch_metrics['reward_sum_reasoning'] += reasoning_reward
                            self.batch_metrics['reward_count_reasoning'] += 1
            else:
                # Original: Single scalar reward at the last token
                score = compute_score_fn(solution_str=sequences_str, ground_truth=ground_truth)
                reward_tensor[i, valid_response_length - 1] = score

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)
                if is_token_level and self.use_token_level_reward:
                    # V4: Print detailed score info
                    print(f"\n{'='*60}")
                    print(f"[V4 Score Summary]")
                    print(f"  Exec Status: {details.get('exec_status')}")
                    print(f"  Scores: {details.get('scores')}")
                    if details.get('exec_status') == 'Mismatch':
                        print(f"  Comparison Type: {details.get('mismatch_comparison_type')}")
                        print(f"  Causal Clauses: {details.get('causal_clauses')}")
                    elif details.get('exec_status') == 'Unexecutable':
                        print(f"  Error Clauses: {details.get('error_clauses')}")
                        print(f"  Error Message: {details.get('error_msg')}")
                    print(f"  Clause Positions: {details.get('clause_token_positions')}")
                    print(f"{'='*60}\n")

        return reward_tensor


import ray
import hydra


@hydra.main(config_path='config', config_name='ppo_trainer', version_base=None)
def main(config):
    if not ray.is_initialized():
        # this is for local ray cluster
        ray.init(runtime_env={'env_vars': {'TOKENIZERS_PARALLELISM': 'true', 'NCCL_DEBUG': 'WARN'}})

    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from verl.utils.fs import copy_local_path_from_hdfs
    from transformers import AutoTokenizer

    # print initial config
    from pprint import pprint
    from omegaconf import OmegaConf
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    # download the checkpoint from hdfs
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # instantiate tokenizer
    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # define worker classes
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker)
    }

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    # we should adopt a multi-source reward function here
    # - for rule-based rm, we directly call a reward score
    # - for model-based rm, we call a model
    # - for code related prompt, we send to a sandbox if there are test cases
    # - finally, we combine all the rewards together
    # - The reward type depends on the tag of the data
    if config.reward_model.enable:
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    use_token_level = config.get('use_token_level_reward', True)
    print(f"[EXPO-SQL Reward Config] use_token_level={use_token_level}")

    reward_fn = RewardManager(
        tokenizer=tokenizer,
        num_examine=0,
        use_token_level_reward=use_token_level,
    )

    val_reward_fn = RewardManager(
        tokenizer=tokenizer,
        num_examine=0,
        use_token_level_reward=use_token_level,
    )

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

    trainer = RayPPOTrainer(config=config,
                            tokenizer=tokenizer,
                            role_worker_mapping=role_worker_mapping,
                            resource_pool_manager=resource_pool_manager,
                            ray_worker_group_cls=ray_worker_group_cls,
                            reward_fn=reward_fn,
                            val_reward_fn=val_reward_fn)
    trainer.init_workers()
    trainer.fit()


if __name__ == '__main__':
    main()
