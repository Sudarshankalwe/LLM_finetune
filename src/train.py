import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer

# Ensure local src modules can be imported when running from the repo root.
script_dir = Path(__file__).resolve().parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

from data_preparation import prepare_training_data

model_name = "Qwen/Qwen2-1.5B"
project_dir = script_dir.parent
raw_folder = project_dir / "data" / "raw"
processed_folder = project_dir / "data" / "processed"
train_file = processed_folder / "train.json"

if not raw_folder.exists():
    raise FileNotFoundError(f"Raw data folder not found: {raw_folder}")

prepare_training_data(str(raw_folder), str(processed_folder), str(train_file))

dataset = load_dataset("json", data_files=str(train_file))

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

model_kwargs = {"trust_remote_code": True}
if torch.cuda.is_available():
    model_kwargs.update({"load_in_4bit": True, "device_map": "auto"})
else:
    print("CUDA unavailable: loading model in full precision on CPU. Training will be slow.")

model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

training_args = TrainingArguments(
    output_dir="models/qwen-finetuned",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=10,
    save_steps=50,
    fp16=torch.cuda.is_available(),
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    processing_class=tokenizer,
    args=training_args,
)

trainer.train()

model.save_pretrained("models/qwen-finetuned")
tokenizer.save_pretrained("models/qwen-finetuned")