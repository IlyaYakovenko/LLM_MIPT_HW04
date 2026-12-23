"""Collect DPO preference pairs with resumable per-question output."""
import argparse
import json
import os
from pathlib import Path
import torch
from common import load_model, prompt_for, read_jsonl
from score import is_correct

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--samples", type=int, default=4, choices=[2, 3, 4])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not 1 <= args.limit <= 1000:
        p.error("limit must be between 1 and 1000")
    rows = read_jsonl(args.input)[:args.limit]
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    done_rows = read_jsonl(path) if path.exists() else []
    done = {r["id"] for r in done_rows}
    if len(done) != len(done_rows):
        raise ValueError("Duplicate IDs in output")
    model, tokenizer = load_model()
    for index, row in enumerate(rows):
        if row["id"] in done:
            continue
        torch.manual_seed(args.seed + index)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_for(row["question"])}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=256, do_sample=True,
                temperature=0.8, top_p=0.95, num_return_sequences=args.samples,
                pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        correct = [is_correct(text, row["answer"]) for text in texts]
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"id": row["id"], "prompt": prompt, "samples": texts,
                                  "correct": correct, "seed": args.seed + index}, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
        print(f"{index + 1}/{len(rows)}: {sum(correct)}/{len(correct)} correct", flush=True)

if __name__ == "__main__":
    main()
