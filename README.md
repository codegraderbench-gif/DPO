# LoRA-based Automated Code Grading

A system for fine-tuning large language models using **LoRA (Low-Rank Adaptation)** to automatically grade student C++ programming assignments based on instructor-defined rubrics.

---

## Overview

This project trains an LLM to replicate TA grading decisions. Given a student's code submission, a problem statement, and a rubric criterion, the model selects the correct rating (A, B, C, or D) — the same multi-class classification task a human TA performs.

---

## Directory Structure

```
lora/
├── dataset/
│   ├── lora_utils.py        # Dataset construction for LoRA training
│   ├── dataset_utils.py     # Low-level data loading (submissions, rubrics, grades)
│   ├── grade_utils.py       # Batch grading and evaluation utilities
│   ├── model_utils.py       # Model loading and single-sample inference
│   └── lora_dataset.sh      # Shell script to trigger dataset preparation
│
└── scripts/
    ├── lora_clean.py        # Main training script (entry point)
    ├── lora_train.sh        # Shell script to launch training
    ├── utils.py             # Submission parsing utilities
    ├── dataset_utils.py     # (mirrors dataset/)
    ├── grade_utils.py       # (mirrors dataset/)
    └── model_utils.py       # (mirrors dataset/)
```

---

## How It Works

### 1. Dataset Preparation

`dataset/lora_utils.py` reads from the assignment dataset (see `/home/jayant/Dataset`) and constructs JSONL training files.

For each student submission it builds a prompt containing:
- The problem statement (`ps.txt` or `modified_ps.txt`)
- The rubric criterion and its rating options (`rubrics.json`)
- The student's C++ code
- Optionally: few-shot examples or TA reasoning explanations

Ground truth labels are sourced from `rubric_ratings.csv`.

Three prompt modes are supported:
- **Zero-shot** — no examples
- **Few-shot** — prepend graded examples
- **With reasoning** — include TA explanations alongside grades

### 2. Training

`scripts/lora_clean.py` fine-tunes the base model using HuggingFace `trl`'s `SFTTrainer` with a PEFT LoRA adapter. Only the attention projection layers are trained; the base model weights are frozen.


---

## Model

| Setting | Value |
|---------|-------|
| Precision (training) | bfloat16 |
| Precision (inference) | float16 |
| LoRA rank (`r`) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |

For Param-family models, target modules switch to `query_key_value`, `dense` automatically.

---

## Training Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch size (per device) | 2 |
| Gradient accumulation steps | 8 |
| Effective batch size | 16 |
| Learning rate | 2e-4 |
| Epochs | 1 |
| Max sequence length | 1024 tokens |
| Optimizer | AdamW |
| LR scheduler | Cosine with warmup |
| Warmup steps | 100 |
| Eval every | 200 steps |
| Max gradient norm | 0.3 |

change it acoording to Model
---

## Usage

### Step 1 — Build the dataset

```bash
cd /home/jayant/lora/dataset

python3 lora_utils.py \
    --parent_dir path/to/datset \
    --system_prompt_path path/to/system_prompt.txt \
    --train_dataset_path output/train.jsonl \
    --test_dataset_path output/eval.jsonl \
    --lora 1 \
    --verbose 0
```

| Argument | Description |
|----------|-------------|
| `--parent_dir` | Root directory containing problem folders |
| `--system_prompt_path` | Path to the grading system prompt file |
| `--train_dataset_path` | Output path for training JSONL |
| `--test_dataset_path` | Output path for evaluation JSONL |
| `--lora` | `1` for SFT/LoRA dataset, `0` for DPO dataset |
| `--verbose` | `1` to use full problem statements, `0` for simplified |

### Step 2 — Train

```bash
bash lora_train.sh
```

Or directly:

```bash
CUDA_VISIBLE_DEVICES="2" python3 lora_clean.py \
    --output_dir path/to/save/adapter \
    --train_dataset_path path/to/train.jsonl \
    --eval_dataset_path path/to/eval.jsonl \
    --model_path bharatgenai/Param2-17B-A2.4B-Thinking
```

| Argument | Description |
|----------|-------------|
| `--output_dir` | Directory to save the LoRA adapter checkpoints |
| `--train_dataset_path` | Training JSONL file |
| `--eval_dataset_path` | Evaluation JSONL file |
| `--model_path` | HuggingFace hub ID or local path to base model |


## Dependencies

```
transformers
peft
trl
torch
datasets
pandas
tree_sitter_languages
```

---

## Data Format

Training samples are JSONL where each line is a conversation in HuggingFace chat format:

```json
{
  "messages": [
    {"role": "system", "content": "<grading instructions>"},
    {"role": "user",   "content": "<problem> + <rubric criterion> + <student code>"},
    {"role": "assistant", "content": "{\"rating\": \"B\", \"reason\": \"...\"}"}
  ]
}
```

The model is expected to output valid JSON with a `rating` field (one of A/B/C/D) and optionally a `reason` field.

---
