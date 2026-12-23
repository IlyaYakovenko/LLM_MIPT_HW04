"""Generate deterministic HW04 predictions."""
import argparse
import json
from pathlib import Path
import torch
from common import load_model, prompt_for, read_jsonl
from score import extract_answer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    rows = read_jsonl(args.input)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate input IDs")
    model, tokenizer = load_model(args.adapter)
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    with destination.open("x", encoding="utf-8") as out:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            prompts = [tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_for(row["question"])}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ) for row in batch]
            inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                         pad_token_id=tokenizer.pad_token_id)
            texts = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for row, text in zip(batch, texts):
                out.write(json.dumps({"id": row["id"], "text": text, "answer": extract_answer(text)}, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Generated {min(start + len(batch), len(rows))}/{len(rows)}", flush=True)

if __name__ == "__main__":
    main()
