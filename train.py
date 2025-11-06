"""
train.py — Fine-tuning TinyOllama (1.1B) using Apple MLX + LoRA
Author: Sanjai (2025)
Description:
Fine-tunes TinyOllama on a custom conversational dataset using MLX and LoRA.
Only ~0.435% (≈4.6M) of parameters are trained for efficient performance.
"""

import os
from mlx_lm import load, train
from mlx_lm.utils import prepare_lora_model
from datasets import load_dataset

# -----------------------
# CONFIGURATION
# -----------------------
MODEL_NAME = "TinyOllama"           # Base model name
DATA_DIR = "./data"                 # Folder with train/test/valid
OUTPUT_DIR = "./adapter"            # Folder to save fine-tuned LoRA adapter
EPOCHS = 3
BATCH_SIZE = 4
LEARNING_RATE = 2e-4
MAX_LENGTH = 512

# -----------------------
# LOAD DATASET
# -----------------------
print("📚 Loading dataset...")
dataset = load_dataset("json", data_files={
    "train": os.path.join(DATA_DIR, "train/train.json"),
    "validation": os.path.join(DATA_DIR, "valid/valid.json"),
    "test": os.path.join(DATA_DIR, "test/test.json")
})

# -----------------------
# LOAD BASE MODEL
# -----------------------
print("🔍 Loading base model...")
model, tokenizer = load(MODEL_NAME)

# -----------------------
# PREPARE MODEL FOR LORA
# -----------------------
print("⚙️ Preparing model with LoRA...")
model = prepare_lora_model(model, r=8, lora_alpha=16, lora_dropout=0.05)
# r = rank of low-rank matrices
# lora_alpha = scaling factor
# lora_dropout = dropout for regularization

# -----------------------
# TOKENIZE DATA
# -----------------------
def tokenize_fn(example):
    prompt = example["prompt"] if "prompt" in example else example.get("instruction", "")
    response = example["response"] if "response" in example else example.get("output", "")
    text = f"{prompt}\n{response}"
    tokens = tokenizer(text, truncation=True, padding="max_length", max_length=MAX_LENGTH)
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

print("🧩 Tokenizing dataset...")
tokenized = dataset.map(tokenize_fn, batched=True)

# -----------------------
# TRAINING
# -----------------------
print("🚀 Starting fine-tuning...")
train(
    model=model,
    tokenizer=tokenizer,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    save_strategy="epoch",
)

print("✅ Training complete! Adapter saved to:", OUTPUT_DIR)
