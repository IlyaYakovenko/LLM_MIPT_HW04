# HW04 — DPO и GRPO

Илья Олегович Яковенко. Группа: уточняется.

[Задание и данные курса](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo).
[Релиз адаптеров DPO и GRPO](https://github.com/IlyaYakovenko/LLM_MIPT_HW04/releases).

## Воспроизведение

Python, CUDA, Colab T4. Версии зависимостей взяты из материалов курса; фактические версии среды требуют сверки.

```bash
pip install -r requirements.txt
git clone -b mipt_26f https://github.com/Dustin-RS/LLM_MIPT.git
cp -r LLM_MIPT/homeworks/hw04_dpo_grpo/data .
python collect_pairs.py --input data/train.jsonl --output samples.jsonl --limit 500 --samples 4
python train_dpo.py --pairs samples.jsonl --output dpo_main --beta 0.1
python train_grpo.py --input data/train.jsonl --output grpo_main --limit 500 --generations 4
```

GRPO в фактическом эксперименте возобновлялся из чекпоинта; повторные генерации учитываются отдельно.

Для оценки скачайте архивы из релиза и распакуйте каждый в отдельную папку (внутри находится final_adapter).

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter dpo/final_adapter --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter grpo/final_adapter --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
python predict.py --adapter none --input data/dev.jsonl --output dev_answers_base.jsonl
python predict.py --adapter dpo/final_adapter --input data/dev.jsonl --output dev_answers_dpo.jsonl
python predict.py --adapter grpo/final_adapter --input data/dev.jsonl --output dev_answers_grpo.jsonl
python score.py --pred dev_answers_dpo.jsonl --ref data/dev.jsonl --base dev_answers_base.jsonl
python score.py --pred dev_answers_grpo.jsonl --ref data/dev.jsonl --base dev_answers_base.jsonl
```

Модель, ревизия и промпт фиксированы в common.py. Генерация greedy, batch size 8, максимум 256 новых токенов. Данные и базовые веса не включены в репозиторий.
