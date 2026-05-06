import os
import json
from pathlib import Path
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

BASE_MODEL_PATH = os.getenv("BASE_MODEL_PATH", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "./models/latest_adapter")
FEEDBACK_FILE = "user_feedback.jsonl"

def load_dataset():
    if not os.path.exists(FEEDBACK_FILE):
        print(f"Error: Feedback file {FEEDBACK_FILE} not found.")
        return None
        
    data = {"prompt": [], "chosen": [], "rejected": []}
    with open(FEEDBACK_FILE, "r") as f:
        for line in f:
            if not line.strip(): continue
            record = json.loads(line)
            # DPO requires both chosen and rejected. 
            # If rejected is empty (e.g. user just said "yes" to a generated command), 
            # DPO is tricky unless we generate a fake rejected, but it's better to just
            # skip it for DPO or only use corrections for training.
            if record.get("chosen") and record.get("rejected"):
                # Format prompt properly using chat template
                data["prompt"].append(record["prompt"])
                # We append the outputs directly
                data["chosen"].append(record["chosen"])
                data["rejected"].append(record["rejected"])
                
    if not data["prompt"]:
        print("No valid DPO pairs (prompt, chosen, rejected) found in dataset.")
        return None
        
    return Dataset.from_dict(data)

def format_prompt(example, tokenizer):
    # DPO trainer expects 'prompt', 'chosen', 'rejected' fields.
    system_prompt = "You are a strict kubectl command generator with step-by-step reasoning.\nOutput ONLY the valid kubectl command."
    
    # We construct the messages manually
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example["prompt"]}
    ]
    
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    # The chosen and rejected should be the raw text completion
    chosen = example["chosen"] + tokenizer.eos_token
    rejected = example["rejected"] + tokenizer.eos_token
    
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}

def main():
    print("Loading feedback dataset...")
    raw_dataset = load_dataset()
    if not raw_dataset:
        return
        
    print(f"Found {len(raw_dataset)} training pairs.")
    
    device_map = "auto" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device_map}")
    
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    dataset = raw_dataset.map(lambda x: format_prompt(x, tokenizer))
    
    print("Loading model...")
    # Load model. In a real scenario we'd load the base model and merge the existing adapter,
    # or train the existing adapter further. Here we assume we're training from the base model
    # or continuing an adapter.
    model_kwargs = {"device_map": device_map}
    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.bfloat16
        
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH, **model_kwargs)
    
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Check if we should resume from existing adapter
    adapter_dir = Path(ADAPTER_PATH)
    if adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
        print(f"Loading existing adapter from {ADAPTER_PATH} to continue training...")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER_PATH, is_trainable=True)
    else:
        print("Initializing new LoRA adapter...")
        model = get_peft_model(model, peft_config)
        
    dpo_args = DPOConfig(
        output_dir="./dpo_results",
        per_device_train_batch_size=2 if torch.cuda.is_available() else 1,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        num_train_epochs=3,
        logging_steps=1,
        save_strategy="no",
        remove_unused_columns=False,
        beta=0.1,
        max_length=1024,
        max_prompt_length=512,
    )
    
    trainer = DPOTrainer(
        model=model,
        ref_model=None, # if None, PEFT unloads the adapter to act as reference automatically
        args=dpo_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    
    print("Starting DPO training...")
    trainer.train()
    
    print(f"Saving updated adapter to {ADAPTER_PATH}...")
    trainer.model.save_pretrained(ADAPTER_PATH)
    print("Training complete!")

if __name__ == "__main__":
    main()
