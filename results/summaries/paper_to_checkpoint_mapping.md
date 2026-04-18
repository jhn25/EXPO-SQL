# Paper Results → Checkpoint Mapping (Verified)

All results: N=8, Temperature=0.8, pass@8 (BIRD) / major voting (Spider)

## Table 2: Main Results (EXPO-SQL ours)

**Important**: EXPO-SQL-7B uses DIFFERENT checkpoints for different benchmarks:

| Paper Row | Benchmark | Paper Value | Best Step | Verified Value |
|-----------|-----------|:---:|:---:|:---:|
| EXPO-SQL-7B | Spider Dev | **88.5** | step_248 | 88.47 (server) |
| EXPO-SQL-7B | Spider Test | **89.1** | step_248 | 89.21 (server) |
| EXPO-SQL-7B | BIRD Dev | **71.3** | step_310 | **71.45 (verified)** ✅ |
| EXPO-SQL-14B | All | 89.2 / 89.5 / 73.0 | step_500 | matches server |

### ⚠️ Correction Notice

The `results_summary.txt` previously reported step_248 BIRD = 71.51%, but direct verification (pass@8 re-evaluation) yields **69.23%**. The paper's 71.3% BIRD Dev result comes from step_310 (verified 71.45%), not step_248.

## Table 7: SQL Complexity (BIRD Dev, step_310)

| Method | Simple | Moderate | Challenging | All |
|--------|:---:|:---:|:---:|:---:|
| EXPO-SQL | 76.2 | 63.9 | 63.9 | 71.3 |

Source: `summary_bird_difficulty.txt` from step_310 evaluation.

## Table 8: Various Backbone Models

| Model | Spider Dev | Spider Test | BIRD Dev | Best Step | Source Dir |
|-------|:---:|:---:|:---:|:---:|---|
| DeepseekCoder-6.7B | 80.4 | 80.3 | 60.6 | step_186 | `v49_deepseek7b` |
| Ministral-8B | 69.4 | 69.7 | 48.4 | step_62 | `v49_ministral8b` |
| Llama3.1-8B | 76.7 | 77.7 | 58.6 | step_124 | `v49_llama31_8b` |

Note: Ministral-8B collapses after step_62. Llama3.1-8B step_62 best for Spider, step_124 best for BIRD.

## Table 9: OmniSQL + RL Methods

| Model | Spider Dev | Spider Test | BIRD Dev | Best Step | Source Dir |
|-------|:---:|:---:|:---:|:---:|---|
| OmniSQL-7B + EXPO-SQL | 87.2 | 88.2 | 72.5 | step_248 | `v49_omnisql7b` |
| OmniSQL-14B + EXPO-SQL | 87.9 | 88.7 | 73.2 | step_500 | `v49_omnisql14b` |

## Table 4: Ablation Study (BIRD Dev, server values)

| Config | BIRD Dev | Best Step | Source Dir |
|--------|:---:|:---:|---|
| EXPO-SQL (full) | 71.3 | step_310 | `v49_combined_7b` |
| w/o Execution Error | 69.6 | step_310 | `v49_Mis_C_Ex_U` |
| w/o Incorrect Result | 68.9 | step_372 | `v49_Mis_U_Ex_C` |
| w/o Both | 68.5 | step_310 | `v49_Mis_U_Ex_U` |

Note: "w/o Both" (Mis_U_Ex_U) = REINFORCE++ with query-level reward (confounding factor control)

## Table 5: Incorrect Result Component Analysis (BIRD Dev)

| Config | BIRD Dev | Source Dir |
|--------|:---:|---|
| Query-level | 68.9 | (same as w/o Incorrect Result) |
| + Diff Types | 69.8 | `v48_rulebased_7b` |
| + Clause-wise Incr. Exec. | 70.2 | `v47_incremental_7b` |
| + Both | 71.3 | `v49_combined_7b` (step_310) |

## Table 6: Execution Error Component Analysis (BIRD Dev)

| Config | BIRD Dev | Source Dir |
|--------|:---:|---|
| Query-level | 69.6 | (same as w/o Exec Error) |
| + Error Message Parsing | 70.1 | `v49_Ex_no_backtrack_7b` |
| + Error Message + Tracing | 71.3 | `v49_combined_7b` (step_310) |

## Baselines (Table 7)

| Method | Best BIRD Dev | Best Step | Source Dir |
|--------|:---:|:---:|---|
| PPO | 70.3 | step_248 | `ppo_baseline_7b` |
| GRPO | 70.1 | step_186 | `grpo_baseline_7b` |

## Trained Model Checkpoints (external drive + HuggingFace upload plan)

| Model | Benchmark | Checkpoint Path | Size |
|-------|-----------|-----------------|:---:|
| EXPO-SQL-7B (Spider) | Spider Dev/Test | `logs/CA-SQL-V4/.../global_step_248` | 14G |
| **EXPO-SQL-7B (BIRD)** | **BIRD Dev** | `logs/CA-SQL-V4/.../global_step_310` | 14G |
| EXPO-SQL-14B | All | `logs/CA-SQL-V4/.../global_step_500` | 28G |
| OmniSQL-7B + EXPO | All | `logs/CA-SQL-V4/.../global_step_248` | 14G |
| OmniSQL-14B + EXPO | All | `logs/CA-SQL-V4/.../global_step_500` | 28G |
| DeepSeek + EXPO | All | `logs/CA-SQL-V4/.../global_step_186` | 13G |

## Verification Method

BIRD step_310 71.45% was independently verified by:
1. Running `evaluate_bird.py --mode pass@k` on server (`190:~/EXPO/`)
2. Using conda env `~/.conda/envs/sqlr1/bin/python`
3. Gold: `~/00_DATA/bird/dev/dev.json`
4. Databases: `~/00_DATA/bird/dev_databases/`

Command:
```bash
python evaluate_bird.py \
    --pred outputs/v49_combined_7b/global_step_310/.../bird_dev_20251227_160425.json \
    --gold 00_DATA/bird/dev/dev.json \
    --db_path 00_DATA/bird/dev_databases \
    --mode pass@k
# Output: EX Accuracy (pass@8): 0.7144719687092569
```
