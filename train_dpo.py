"""Train a LoRA adapter on generated correct/incorrect preferences."""
import argparse
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer
from common import MODEL, REVISION, read_jsonl

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--resume", default=None)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--save-steps", type=int, default=20)
    args = p.parse_args()
    records = []
    for row in read_jsonl(args.pairs):
        yes = [s for s, ok in zip(row["samples"], row["correct"]) if ok]
        no = [s for s, ok in zip(row["samples"], row["correct"]) if not ok]
        if yes and no:
            records.append({"prompt": row["prompt"], "chosen": yes[0], "rejected": no[0]})
    if not records:
        raise ValueError("No valid preference pairs")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = DPOConfig(output_dir=args.output, beta=args.beta, per_device_train_batch_size=1,
        gradient_accumulation_steps=4, num_train_epochs=1, learning_rate=5e-5,
        max_length=1024, logging_steps=1, save_steps=args.save_steps, save_total_limit=3,
        max_steps=args.max_steps,
        fp16=True, bf16=False, report_to="none", gradient_checkpointing=True)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    trainer = DPOTrainer(model=model, args=config, train_dataset=Dataset.from_list(records),
                         processing_class=tokenizer, peft_config=lora)
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(Path(args.output) / "final_adapter"))
    trainer.save_state()

if __name__ == "__main__":
    main()
