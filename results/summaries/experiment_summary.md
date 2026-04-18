# EXPO-SQL Experiment Results Summary

## Paper → Checkpoint Mapping

### Table 2: Main Results (EXPO-SQL ours)

| Paper Row | Model | Checkpoint Path | Best Step |
|-----------|-------|-----------------|-----------|
| EXPO-SQL-7B | Qwen2.5-Coder-7B | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-V4-9-combined-rule-incremental/actor/` | global_step_434 (7 epochs) |
| EXPO-SQL-14B | Qwen2.5-Coder-14B | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-14B-Instruct-V4-9-combined/actor/` | global_step_500 (5 epochs) |

### Table 7: SQL Complexity (PPO, GRPO baselines)

| Paper Row | Model | Checkpoint Path | Best Step |
|-----------|-------|-----------------|-----------|
| PPO | Qwen2.5-Coder-7B | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-PPO-baseline-uniform/actor/` | global_step_310 |
| GRPO | Qwen2.5-Coder-7B | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-GRPO-baseline-uniform/actor/` | global_step_310 |

### Table 8: Various Backbone Models

| Paper Row | Model | Checkpoint Path | Best Step |
|-----------|-------|-----------------|-----------|
| DeepseekCoder-6.7B | DeepSeek-Coder-6.7B | `logs/CA-SQL-V4/8GPU-DeepSeek-Coder-6.7B-Instruct-V4-9-combined/actor/` | global_step_186 |
| Ministral-8B | Ministral-8B | *Not on this drive (server only)* | - |
| Llama3.1-8B | Llama-3.1-8B | *Not on this drive (server only)* | - |

### Table 9: OmniSQL (SFT + RL)

| Paper Row | Model | Checkpoint Path | Best Step |
|-----------|-------|-----------------|-----------|
| OmniSQL-7B + EXPO-SQL | OmniSQL-7B | `logs/CA-SQL-V4/8GPU-OmniSQL-7B-V4-9-combined/actor/` | global_step_310 |
| OmniSQL-14B + EXPO-SQL | OmniSQL-14B | `logs/CA-SQL-V4/8GPU-OmniSQL-14B-V4-9-combined/actor/` | global_step_625 |

### Table 4: Ablation Study

| Paper Row | Config | Checkpoint Path | Best Step |
|-----------|--------|-----------------|-----------|
| w/o Execution Error | Mis_C_Ex_U | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-V4-9-Mis_C_Ex_U/actor/` | global_step_310 |
| w/o Incorrect Result | Mis_U_Ex_C | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-V4-9-Mis_U_Ex_C/actor/` | global_step_372 |
| w/o Both | Mis_U_Ex_U | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-V4-9-Mis_U_Ex_U/actor/` | global_step_372 |

### Table 5: Incorrect Result Component Analysis

| Paper Row | Config | Checkpoint Path |
|-----------|--------|-----------------|
| Diff Types only | V4-8 (rule-based-only) | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-V4-8-rule-based-only/actor/` |
| Incr. Exec. only | V4-7 (incremental) | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-V4-7-incremental-execution/actor/` |
| Both | V4-9 (combined) | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-V4-9-combined-rule-incremental/actor/` |

### Table 6: Execution Error Component Analysis

| Paper Row | Config | Checkpoint Path |
|-----------|--------|-----------------|
| Error Message only | Ex-no-backtrack | `logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-V4-9-Ex-no-backtrack/actor/` |
| + Clause-level Tracing | V4-9 (combined) | (same as main EXPO-SQL-7B) |

## Notes

- **Spider/BIRD evaluation scores** (Table 2 numbers: 88.5, 89.1, 71.3 etc.) are produced by running inference with self-consistency (n=8) on each checkpoint, then evaluating with `src/evaluation_bird_post.py` and `src/evaluation_spider_post.py`. These eval result files were generated on the training server.
- **Ministral-8B, Llama3.1-8B** checkpoints and results are on the training server only (not copied to this drive).
- Training scripts (v49 version) used `reward_version=v49` which maps to `ablation_analysis_v49.py`.
