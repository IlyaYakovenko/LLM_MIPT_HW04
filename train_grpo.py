"""Train a LoRA adapter with the course's exact-answer reward."""
import argparse
import json
import os
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from common import MODEL, REVISION, prompt_for, read_jsonl
from score import is_correct

EVENT_PATH = None

def reward(completions, answer, **kwargs):
    values = [float(is_correct(c if isinstance(c, str) else c[0]["content"], a))
              for c, a in zip(completions, answer)]
    if EVENT_PATH is not None:
        state = kwargs.get("trainer_state")
        with EVENT_PATH.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"step": getattr(state, "global_step", None),
                                  "generations": len(completions), "reward_sum": sum(values)}) + "\n")
            log.flush()
            os.fsync(log.fileno())
    return values

def main():
    global EVENT_PATH
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--generations", type=int, default=4, choices=[2, 4])
    p.add_argument("--resume", default=None)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--save-steps", type=int, default=20)
    args = p.parse_args()
    if not 1 <= args.limit <= 1000 or args.limit % 2:
        p.error("limit must be even and between 2 and 1000")
    Path(args.output).mkdir(parents=True, exist_ok=True)
    EVENT_PATH = Path(args.output) / "generation_events.jsonl"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    records = []
    for row in read_jsonl(args.input)[:args.limit]:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_for(row["question"])}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        records.append({"prompt": prompt, "answer": str(row["answer"])})
    cfg = GRPOConfig(output_dir=args.output, per_device_train_batch_size=args.generations,
        gradient_accumulation_steps=2, num_generations=args.generations,
        num_train_epochs=1, learning_rate=5e-6, max_completion_length=256,
        logging_steps=1, save_steps=args.save_steps, save_total_limit=3, fp16=True, bf16=False,
        max_steps=args.max_steps, report_to="none", gradient_checkpointing=True)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    trainer = GRPOTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(records),
                          processing_class=tokenizer, reward_funcs=reward, peft_config=lora)
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(Path(args.output) / "final_adapter"))
    trainer.save_state()

if __name__ == "__main__":
    main()
