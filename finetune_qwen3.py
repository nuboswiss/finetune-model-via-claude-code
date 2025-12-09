#!/usr/bin/env python3
"""
Fine-tune Qwen3-0.6B on open-r1/codeforces-cots dataset using LoRA.

This script uses:
- Hugging Face transformers for model loading
- PEFT for LoRA-based efficient fine-tuning
- TRL's SFTTrainer for supervised fine-tuning
- Datasets for loading the codeforces-cots dataset
"""

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


# Configuration
MODEL_NAME = "Qwen/Qwen3-0.6B"
DATASET_NAME = "open-r1/codeforces-cots"
OUTPUT_DIR = "./qwen3-0.6b-codeforces-finetuned"
MAX_SEQ_LENGTH = 2048


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def format_example(example):
    """Format dataset example into a training prompt.

    The codeforces-cots dataset contains chain-of-thought solutions.
    We format it as a conversation between user and assistant.
    """
    # The dataset typically has 'problem' and 'solution' or similar fields
    # We'll adapt based on actual structure
    messages = example.get("messages", [])

    if messages:
        # If already in message format, use directly
        return {"text": format_messages(messages)}

    # Fallback: construct from problem/solution fields
    problem = example.get("problem", example.get("question", ""))
    solution = example.get("solution", example.get("answer", example.get("response", "")))

    if problem and solution:
        formatted = f"<|im_start|>user\n{problem}<|im_end|>\n<|im_start|>assistant\n{solution}<|im_end|>"
        return {"text": formatted}

    # If there's a 'text' field already, use it
    if "text" in example:
        return {"text": example["text"]}

    return {"text": ""}


def format_messages(messages):
    """Format a list of messages into Qwen chat format."""
    formatted = ""
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        formatted += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    return formatted.strip()


def load_and_prepare_dataset():
    """Load and prepare the codeforces-cots dataset."""
    print(f"Loading dataset: {DATASET_NAME}")

    # Load the dataset
    try:
        dataset = load_dataset(DATASET_NAME)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("\nNote: Make sure you have network access to Hugging Face Hub.")
        print("You may need to set HF_TOKEN environment variable for gated datasets.")
        raise

    # Print dataset info
    print(f"Dataset structure: {dataset}")
    if "train" in dataset:
        print(f"Training examples: {len(dataset['train'])}")
        print(f"Sample keys: {list(dataset['train'][0].keys())}")

    return dataset


def create_model_and_tokenizer(device):
    """Load model and tokenizer with appropriate settings."""
    print(f"Loading model: {MODEL_NAME}")
    print(f"Device: {device}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        padding_side="right",
    )

    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Model loading configuration
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
    }

    # Use quantization on GPU for memory efficiency
    if device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["device_map"] = None

    # Load model
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_kwargs)

    # Prepare model for training
    if device == "cuda":
        model = prepare_model_for_kbit_training(model)

    # Enable gradient checkpointing
    model.gradient_checkpointing_enable()

    return model, tokenizer


def create_lora_config():
    """Create LoRA configuration for efficient fine-tuning."""
    return LoraConfig(
        r=16,  # LoRA rank
        lora_alpha=32,  # LoRA alpha scaling
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def main():
    """Main training function."""
    print("=" * 60)
    print("Fine-tuning Qwen3-0.6B on codeforces-cots")
    print("=" * 60)

    device = get_device()
    print(f"\nUsing device: {device}")

    # Load dataset
    dataset = load_and_prepare_dataset()

    # Get training split
    train_dataset = dataset.get("train", dataset.get("default"))
    if train_dataset is None:
        # If no standard split, use the first available
        split_name = list(dataset.keys())[0]
        train_dataset = dataset[split_name]

    print(f"\nTraining on {len(train_dataset)} examples")

    # Load model and tokenizer
    model, tokenizer = create_model_and_tokenizer(device)

    # Apply LoRA
    lora_config = create_lora_config()
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Training configuration
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1 if device == "cpu" else 4,
        gradient_accumulation_steps=8 if device == "cpu" else 4,
        learning_rate=2e-4,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        fp16=device == "cuda",
        bf16=False,
        optim="adamw_torch",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=False,
        report_to="none",  # Disable wandb/tensorboard for simplicity
        max_steps=100 if device == "cpu" else -1,  # Limit steps on CPU for demo
    )

    # Preprocess dataset
    print("\nPreprocessing dataset...")
    processed_dataset = train_dataset.map(
        format_example,
        remove_columns=train_dataset.column_names,
    )

    # Filter out empty examples
    processed_dataset = processed_dataset.filter(lambda x: len(x["text"]) > 0)
    print(f"Processed examples: {len(processed_dataset)}")

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=processed_dataset,
        tokenizer=tokenizer,
    )

    # Start training
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    trainer.train()

    # Save the final model
    print("\nSaving model...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"\nTraining complete! Model saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
