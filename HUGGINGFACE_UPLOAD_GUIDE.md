# HuggingFace Model Upload Guide

## Models to Upload

All models are in `/Volumes/Realtek RTL/EXPO/logs/CA-SQL-V4/`:

| Model | Checkpoint Path | Size | Paper Value |
|-------|----------------|:---:|:---:|
| **expo-sql-7b-bird** | `8GPU-Qwen2.5-Coder-7B-Instruct-V4-9-combined-rule-incremental/actor/global_step_310/` | 14G | BIRD 71.3 |
| **expo-sql-7b-spider** | `8GPU-Qwen2.5-Coder-7B-Instruct-V4-9-combined-rule-incremental/actor/global_step_248/` | 14G | Spider 88.5/89.1 |
| **expo-sql-14b** | `8GPU-Qwen2.5-Coder-14B-Instruct-V4-9-combined/actor/global_step_500/` | 28G | All benchmarks |
| **expo-sql-omnisql-7b** | `8GPU-OmniSQL-7B-V4-9-combined/actor/global_step_248/` | 14G | BIRD 72.5 |
| **expo-sql-omnisql-14b** | `8GPU-OmniSQL-14B-V4-9-combined/actor/global_step_500/` | 28G | BIRD 73.2 |
| **expo-sql-deepseek-6.7b** | `8GPU-DeepSeek-Coder-6.7B-Instruct-V4-9-combined/actor/global_step_186/` | 13G | BIRD 60.7 |

## Upload Commands

```bash
pip install huggingface_hub

huggingface-cli login  # Need your HF token

# Example: upload EXPO-SQL-7B BIRD checkpoint
huggingface-cli upload \
    <username>/expo-sql-7b-bird \
    /Volumes/Realtek\ RTL/EXPO/logs/CA-SQL-V4/8GPU-Qwen2.5-Coder-7B-Instruct-V4-9-combined-rule-incremental/actor/global_step_310/ \
    . \
    --repo-type model
```

## Recommended Model Card Template

```markdown
---
license: apache-2.0
language: en
base_model: Qwen/Qwen2.5-Coder-7B-Instruct
tags:
- text-to-sql
- reinforcement-learning
- sql-generation
datasets:
- seeklhy/SynSQL-2.5M
---

# EXPO-SQL-7B (BIRD)

Text-to-SQL model trained with EXPO-SQL: Execution-based Clause-level Policy Optimization.

- **Base model**: Qwen2.5-Coder-7B-Instruct
- **Training**: REINFORCE++ with clause-level rewards on SynSQL-Complex-5K
- **Best step**: 310 (BIRD Dev optimized)

## Performance

| Benchmark | Score |
|-----------|:---:|
| BIRD Dev (pass@8)  | **71.3** |
| Spider Dev (MV) | 86.5 |
| Spider Test (MV) | 87.3 |

## Paper

EXPO-SQL: Execution-based Clause-level Policy Optimization for Text-to-SQL (ACL 2026 Findings)

Code: https://github.com/.../EXPO-SQL
```
