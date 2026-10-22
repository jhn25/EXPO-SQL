# EXPO-SQL: Execution-based Clause-level Policy Optimization for Text-to-SQL

Official implementation of **EXPO-SQL**, accepted at **ACL 2026 Findings**.

**EXPO** stands for **EX**ecution-based **P**olicy **O**ptimization. It is a reinforcement learning framework that leverages SQL execution feedback to provide **clause-level reward signals** for Text-to-SQL generation, instead of conventional query-level rewards. By analyzing execution results through diff type classification and clause-wise incremental execution, EXPO-SQL identifies candidate erroneous clauses and assigns fine-grained rewards accordingly.

## Clause-Level Reward Design

Given a generated SQL query $O = (c_1, c_2, \ldots, c_n)$ composed of clauses, EXPO-SQL classifies the execution outcome into three cases and assigns rewards per clause:

| Case | Condition | Reward for $C_{\text{err}}$ | Reward for other clauses |
|------|-----------|:---:|:---:|
| **Correct Result** | $R_{pred} = R_{gold}$ | — (all correct) | **+1.5** |
| **Incorrect Result** | $R_{pred} \neq R_{gold}$, executable | **−0.5** | +0.5 |
| **Execution Error** | query fails to execute | **−1.5** | −0.5 |

$C_{\text{err}}$ denotes the set of candidate erroneous clauses, identified via:
- **Incorrect Result**: 10 diff types (column/row/value axes) classify the result difference, then clause-wise incremental execution narrows down the causal clauses.
- **Execution Error**: error message parsing extracts the faulty identifier, then clause-level tracing follows SQL's logical execution order to find the root cause.

## Project Structure

```
EXPO-SQL/
├── verl/                               # Modified verl RL framework
│   ├── trainer/main_ppo.py             # Training entry point
│   ├── trainer/ppo/                    # REINFORCE++ implementation
│   └── utils/reward_score/             # Clause-level reward logic
│       ├── synsql.py                   # Main: compute_clause_level_score()
│       ├── clause_level_analyzer.py    # Diff type + incremental execution
│       ├── clause_utils.py             # SQL clause parsing & execution
│       ├── clause_extractor.py         # SQL → clause decomposition
│       ├── error_parser.py             # Execution error analysis
│       ├── reward_builder.py           # Token-level reward construction
│       └── token_mapper.py             # Clause → token mapping
├── src/                                # Inference & evaluation
│   ├── inference.py                    # Model inference with vLLM
│   ├── evaluate_bird.py                # BIRD evaluation (pass@k supported)
│   ├── evaluate_spider.py              # Spider evaluation wrapper
│   ├── spider_test_suite_eval.py       # Official Spider test suite evaluator
│   └── evaluations/                    # Eval framework files
├── scripts/                            # Training shell scripts
│   ├── train_7b.sh                     # Main: Qwen2.5-Coder-7B
│   ├── train_14b.sh                    # Qwen2.5-Coder-14B
│   ├── train_deepseek7b.sh             # DeepSeek-Coder-6.7B
│   ├── train_llama31_8b.sh
│   ├── train_ministral8b.sh
│   ├── train_omnisql7b.sh              # Apply EXPO-SQL to OmniSQL
│   ├── train_omnisql14b.sh
│   ├── train_7b_grpo_baseline.sh       # GRPO baseline
│   ├── train_7b_ppo_baseline.sh        # PPO baseline
│   └── run_all.sh                      # Run all experiments
├── data/preprocess/                    # Data preprocessing scripts
├── results/
│   ├── outputs/                        # Model SQL predictions
│   │   ├── EXPO-SQL-7B_step310_bird/   # For BIRD results
│   │   ├── EXPO-SQL-7B_step248_spider/ # For Spider results
│   │   ├── EXPO-SQL-14B_step500/
│   │   └── ...
│   └── summaries/                      # Score summaries per experiment
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Setup

### Requirements

```bash
pip install -r requirements.txt
```

Key dependencies:
- PyTorch 2.4+
- vLLM 0.6.3
- Ray 2.37
- transformers 4.46+
- func_timeout, tqdm

### Data

**Training**: Download [SynSQL-Complex-5K](https://huggingface.co/datasets/seeklhy/SynSQL-2.5M) (subset of SynSQL-2.5M).

**Evaluation**:
- [Spider](https://yale-lily.github.io/spider) (dev, test)
- [BIRD](https://bird-bench.github.io/) (dev)

Set environment variables for database paths:
```bash
export SYNSQL_DB_PATH=/path/to/synsql/databases
export BIRD_TRAIN_DB_PATH=/path/to/bird/train_databases
export BIRD_DEV_DB_PATH=/path/to/bird/dev_databases
```

### Base Models

Download from HuggingFace:
- [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
- [Qwen2.5-Coder-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct)
- [DeepSeek-Coder-6.7B-Instruct](https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-instruct)
- [OmniSQL-7B](https://huggingface.co/seeklhy/OmniSQL-7B), [OmniSQL-14B](https://huggingface.co/seeklhy/OmniSQL-14B)

## Training

```bash
# Train EXPO-SQL with Qwen2.5-Coder-7B (8x H100 GPUs)
bash scripts/train_7b.sh

# Train with 14B model
bash scripts/train_14b.sh

# Apply EXPO-SQL to SFT model (OmniSQL)
bash scripts/train_omnisql7b.sh

# Train with other backbones
bash scripts/train_deepseek7b.sh
bash scripts/train_llama31_8b.sh

# Baselines
bash scripts/train_7b_grpo_baseline.sh
bash scripts/train_7b_ppo_baseline.sh
```

Key configurations:
- **Algorithm**: REINFORCE++ (n=1, no critic model)
- **Batch size**: 64
- **Learning rate**: 5e-7
- **Epochs**: 5-7
- **KL penalty**: 0.01
- **GPU**: 8x H100 80GB

## Evaluation

### 1. Generate predictions with self-consistency

```bash
python src/inference.py \
    --model_path /path/to/trained/model \
    --input_file /path/to/test_data.json \
    --output_file predictions.json \
    --n 8 --temperature 0.8
```

### 2. Evaluate on BIRD

```bash
python src/evaluate_bird.py \
    --pred predictions.json \
    --gold /path/to/bird/dev/dev.json \
    --db_path /path/to/bird/dev/dev_databases \
    --mode pass@k      # For pass@8 (paper metric)
```

Modes: `greedy_search`, `major_voting`, `pass@k`.

### 3. Evaluate on Spider

```bash
python src/evaluate_spider.py \
    --pred predictions.json \
    --gold /path/to/spider/dev_gold.sql \
    --db_path /path/to/spider/database \
    --mode major_voting
```

Uses [Spider test suite evaluation](https://github.com/taoyds/test-suite-sql-eval) (included in `src/spider_test_suite_eval.py`).

## Trained Models (HuggingFace)

Since EXPO-SQL-7B uses different checkpoints for different benchmarks (BIRD vs Spider), we release both:

| Model | HuggingFace |
|-------|-------------|
| EXPO-SQL-7B (BIRD)   | [jhn23/EXPO-SQL-7B-bird](https://huggingface.co/jhn23/EXPO-SQL-7B-bird) |
| EXPO-SQL-7B (Spider) | [jhn23/EXPO-SQL-7B-spider](https://huggingface.co/jhn23/EXPO-SQL-7B-spider) |
| EXPO-SQL-14B         | [jhn23/EXPO-SQL-14B](https://huggingface.co/jhn23/EXPO-SQL-14B) |
| EXPO-SQL + OmniSQL-7B  | [jhn23/EXPO-SQL-omnisql-7b](https://huggingface.co/jhn23/EXPO-SQL-omnisql-7b) |
| EXPO-SQL + OmniSQL-14B | [jhn23/EXPO-SQL-omnisql-14b](https://huggingface.co/jhn23/EXPO-SQL-omnisql-14b) |
| EXPO-SQL + DeepSeek-6.7B | [jhn23/EXPO-SQL-deepseek-6.7b](https://huggingface.co/jhn23/EXPO-SQL-deepseek-6.7b) |

## Reproducibility Note

Reported numbers were obtained on Linux (Ubuntu 22.04) with Python 3.10 and SQLite 3.37+. Cross-platform evaluation (macOS, Windows) may show ~1-2%p variance due to SQLite version differences in NULL handling, string collation, and edge case behaviors.

To reproduce paper results exactly:
1. Use Linux + Python 3.10 + SQLite 3.37
2. For BIRD: use `--mode pass@k` with n=8
3. For Spider: use `--mode major_voting` with n=8

The provided prediction files in `results/outputs/` were generated on the training environment and reproduce the paper numbers when evaluated on Linux.

## Citation

```bibtex
@inproceedings{lee-etal-2026-expo,
    title = "{EXPO}-{SQL}: Execution-based Clause-level Policy Optimization for Text-to-{SQL}",
    author = "Lee, Jaehoon  and
      Na, CheolWon  and
      Bae, Suyoung  and
      Lee, Jin-Seop  and
      Lee, Jihyung  and
      Choi, YunSeok  and
      Lee, Jee-Hyong",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.1107/",
    pages = "22000--22019"
}
```

## Acknowledgments

This codebase is built upon [verl](https://github.com/volcengine/verl) (Volcano Engine Reinforcement Learning framework). REINFORCE++ implementation from [REINFORCE++](https://arxiv.org/abs/2501.03262). Spider test suite evaluation from [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval).
