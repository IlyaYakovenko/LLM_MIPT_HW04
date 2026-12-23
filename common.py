import json
MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
PROMPT = "Solve the following math problem step by step. End your answer with a line in the exact format #### <number>.\n\n{question}"
def read_jsonl(path):
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]
def prompt_for(question):
    return PROMPT.format(question=question)
