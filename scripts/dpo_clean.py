from trl import DPOTrainer, DPOConfig
import argparse
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed,
)
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import torch
import os

# ---------------------------
# Tokenization
# ---------------------------
def tokenize_dpo_data(example):
    prompt_tokens = tokenizer(
        example["prompt"], truncation=True, max_length=512, padding=False
    )
    chosen_tokens = tokenizer(
        example["chosen"], truncation=True, max_length=512, padding=False
    )
    rejected_tokens = tokenizer(
        example["rejected"], truncation=True, max_length=512, padding=False
    )

    return {
        "prompt_input_ids": prompt_tokens["input_ids"],
        "prompt_attention_mask": prompt_tokens["attention_mask"],
        "chosen_input_ids": chosen_tokens["input_ids"],
        "chosen_attention_mask": chosen_tokens["attention_mask"],
        "rejected_input_ids": rejected_tokens["input_ids"],
        "rejected_attention_mask": rejected_tokens["attention_mask"],
    }


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_size", type=str, default="22b")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)

    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--train_dataset_path", type=str, required=True)
    parser.add_argument("--eval_dataset_path", type=str, required=True)

    args = parser.parse_args()

    set_seed(0)
    torch.manual_seed(0)

    base_model_path = "/home/jayant/models/codestral-22b"

    # ---------------------------
    # Load tokenizer
    # ---------------------------
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token

    # ---------------------------
    # Load base model (FULL PRECISION)
    # ---------------------------
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )

    model.config.use_cache = False  # Required for gradient checkpointing

    # ---------------------------
    # Create Reference Model (Frozen)
    # ---------------------------
    ref_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    # ---------------------------
    # LoRA Configuration
    # ---------------------------
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "fc_in",
            "fc_out",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Attach LoRA to model
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # ---------------------------
    # Load Dataset
    # ---------------------------
    train_dataset = load_dataset(
        "json", data_files=args.train_dataset_path, split="train"
    )
    eval_dataset = load_dataset(
        "json", data_files=args.eval_dataset_path, split="train"
    )

    tokenized_train_dataset = train_dataset.map(tokenize_dpo_data)
    tokenized_eval_dataset = eval_dataset.map(tokenize_dpo_data)

    eval_dataset = tokenized_eval_dataset.select(range(100))

    # ---------------------------
    # DPO Training Config
    # ---------------------------
    training_args = DPOConfig(
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=1,
        logging_steps=10,
        save_steps=250,
        gradient_accumulation_steps=16,
        gradient_checkpointing=True,
        learning_rate=1e-5,
        eval_steps=200,
        output_dir=args.output_dir,
        report_to="tensorboard",
        lr_scheduler_type="cosine",
        warmup_steps=100,
        bf16=True,
        remove_unused_columns=False,
        seed=0,
    )

    # ---------------------------
    # Initialize DPO Trainer
    # ---------------------------
    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,   # ✅ CORRECT
    )

    # ---------------------------
    # Train
    # ---------------------------
    dpo_trainer.train()

    # ---------------------------
    # Save ONLY LoRA Adapter
    # ---------------------------
    adapter_dir = os.path.join(args.output_dir, "adapter_model")
    os.makedirs(adapter_dir, exist_ok=True)

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    print(f"\nLoRA adapter saved at: {adapter_dir}")