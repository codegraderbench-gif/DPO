# DPO-based Automated Code Grading

A system for fine-tuning large language models using **Direct Preference Optimization (DPO)** to automatically grade student C++ programming assignments based on instructor-defined rubrics.

---

## Overview

This project trains an LLM to replicate TA grading decisions by learning preference rankings over possible grades. Given a student's code submission, a problem statement, and a rubric criterion, the model selects the correct rating (A, B, C, or D).

DPO frames grading as a preference problem:
- **Chosen**: the TA-assigned correct grade
- **Rejected**: all other possible ratings

The model learns to prefer correct ratings without requiring an explicit reward model.

---

## Directory Structure

```
DPO/
├── dataset/
│   ├── lora_utils.py        # Dataset construction (DPO preference pairs)
│   ├── dataset_utils.py     # Low-level data loading (submissions, rubrics, grades)
│   ├── grade_utils.py       # Batch grading and evaluation utilities
│   ├── model_utils.py       # Model loading and single-sample inference
│   └── dpo_dataset.sh       # Shell script to trigger dataset preparation
│
└── scripts/
    ├── dpo_clean.py         # Main DPO training script (entry point)
    ├── dpo_train.sh         # Shell script to launch training
    ├── utils.py             # Submission parsing utilities
    ├── dataset_utils.py     # (mirrors dataset/)
    ├── grade_utils.py       # (mirrors dataset/)
    └── model_utils.py       # (mirrors dataset/)
```

---

## How It Works

### 1. Dataset Preparation

`dataset/lora_utils.py` reads from the assignment dataset (see `/home/jayant/Dataset`) and constructs JSONL preference-pair files.

For each student submission it builds a prompt containing:
- The problem statement (`ps.txt` or `modified_ps.txt`)
- The rubric criterion and its rating options (`rubrics.json`)
- The student's C++ code
- A Data Flow Graph (DFG) extracted from the code via tree-sitter

Ground truth labels come from `rubric_ratings.csv`. For a student with grade `G`, one `(chosen=G, rejected=X)` pair is created for every other rating `X`, maximising the preference signal per submission.

Optionally, TA reasoning explanations can be included in the chosen responses via `--dpo_reasoning`.

### 2. Training

`scripts/dpo_clean.py` fine-tunes the base model using HuggingFace `trl`'s `DPOTrainer`. A frozen copy of the base model serves as the reference model for the KL-divergence term in the DPO loss, preventing mode collapse.

---

## Model

| Setting | Value |
|---------|-------|
| Base model | `codestral-22b` |
| Local path | `/home/jayant/models/codestral-22b` |
| Precision (training) | bfloat16 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `fc_in`, `fc_out` |
| Adapter rank (`r`) | 16 |
| Adapter alpha | 16 |
| Adapter dropout | 0.1 |

---

## Training Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch size (per device) | 1 |
| Gradient accumulation steps | 16 |
| Effective batch size | 16 |
| Learning rate | 1e-5 |
| Epochs | 1 |
| Max prompt tokens | 512 |
| Max chosen/rejected tokens | 512 |
| Optimizer | AdamW |
| LR scheduler | Cosine with warmup |
| Warmup steps | 100 |
| Eval every | 200 steps |
| Save every | 250 steps |
| Eval dataset size | 100 samples |
| Gradient checkpointing | Enabled |
| Logging backend | TensorBoard |

change according to models
---

## Usage

### Step 1 — Build the dataset

```bash

python3 lora_utils.py \
    --parent_dir path/to/dataset \
    --system_prompt_path path/to/system_prompt.txt \
    --train_dataset_path output/train_dpo.jsonl \
    --test_dataset_path output/eval_dpo.jsonl \
    --lora 0 \
    --verbose 0
```

| Argument | Description |
|----------|-------------|
| `--parent_dir` | Root directory containing problem folders |
| `--system_prompt_path` | Path to the grading system prompt file |
| `--train_dataset_path` | Output path for training JSONL |
| `--test_dataset_path` | Output path for evaluation JSONL |
| `--lora` | Must be `0` for DPO dataset |
| `--verbose` | `1` for full problem statements, `0` for simplified |
| `--dpo_reasoning` | `1` to include TA reasoning in chosen responses |
| `--train_split` | Fraction of data for training (default: `0.7`) |
| `--eval_lab_names` | Lab names to reserve exclusively for evaluation |
| `--shuffle` | `1` to shuffle dataset before splitting |

### Step 2 — Train

```bash
bash dpo_train.sh
```

Or directly:

```bash
CUDA_VISIBLE_DEVICES="2" python3 dpo_clean.py \
    --output_dir path/to/save/adapter \
    --train_dataset_path path/to/train_dpo.jsonl \
    --eval_dataset_path path/to/eval_dpo.jsonl
```

| Argument | Description |
|----------|-------------|
| `--output_dir` | Directory to save adapter checkpoints |
| `--train_dataset_path` | Training JSONL file |
| `--eval_dataset_path` | Evaluation JSONL file |
| `--lora_r` | Adapter rank (default: `16`) |
| `--lora_alpha` | Adapter alpha (default: `16`) |
| `--lora_dropout` | Adapter dropout (default: `0.1`) |
| `--device` | Device type (default: `cuda`) |


## Dependencies

```
transformers
trl
peft
torch
datasets
pandas
tree_sitter_languages
```

---

## Notes

- The frozen reference model in DPO prevents the policy from deviating too far from the base distribution.
- Codestral-22b is a code-specialized model, making it well-suited for understanding C++ submissions.
- The `StopOnFirstJSON` stopping criterion uses cheap brace-counting before attempting full JSON parsing, keeping inference fast.
- Adapter weights only (not the full model) are saved to `{output_dir}/adapter_model/`.
- A single A100/H100 (40+ GB VRAM) is recommended for the 22B base model.
