import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
)
from peft import LoraConfig
from trl import SFTTrainer


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--train_dataset_path", type=str, required=True)
    parser.add_argument("--eval_dataset_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)

    # ======================================================
    # Static Config
    # ======================================================

    MODEL_PATH = args.model_path

    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05

    MAX_SEQ_LENGTH = 1024
    TRAIN_BATCH_SIZE = 2
    GRAD_ACCUM = 8
    NUM_EPOCHS = 1
    LEARNING_RATE = 2e-4

    # ======================================================
    # Tokenizer
    # ======================================================

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    # ======================================================
    # Load Dataset
    # ======================================================

    train_dataset = load_dataset(
        "json",
        data_files=args.train_dataset_path,
        split="train",
    )

    eval_dataset = load_dataset(
        "json",
        data_files=args.eval_dataset_path,
        split="train",
    ).select(range(100))

    # ======================================================
    # Tokenization (Required for old TRL)
    # ======================================================

    def tokenize_function(example):
        tokens = tokenizer(
            example["text"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding=False,
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    train_dataset = train_dataset.map(
        tokenize_function,
        remove_columns=train_dataset.column_names,
    )

    eval_dataset = eval_dataset.map(
        tokenize_function,
        remove_columns=eval_dataset.column_names,
    )

    train_dataset.set_format("torch")
    eval_dataset.set_format("torch")

    # ======================================================
    # Model
    # ======================================================

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",  # respects CUDA_VISIBLE_DEVICES
        trust_remote_code=True,
    )

    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # ======================================================
    # LoRA
    # ======================================================

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    if "param" in args.model_path :
        lora_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=["query_key_value", "dense"], 
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
        ) 

    # ======================================================
    # Training Arguments
    # ======================================================

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=500,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,
        bf16=True,
        fp16=False,
        optim="adamw_torch",
        report_to="tensorboard",
        seed=0,
    )

    # ======================================================
    # Trainer
    # ======================================================

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        peft_config=lora_config,
    )

    trainer.train()
    trainer.model.save_pretrained(args.output_dir)

    print("Pure LoRA training complete.")


if __name__ == "__main__":
    main()