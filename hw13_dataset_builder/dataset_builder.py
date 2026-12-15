"""ДЗ 13 - перетворення raw.json на датасет для файн-тюнінгу у форматі JSONL з перевіркою.

python dataset_builder.py   - прочитати raw.json і записати valid_dataset.jsonl

Кожен рядок результату - окремий JSON:
{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}
"""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent
RAW_FILE = BASE_DIR / "raw.json"
OUT_FILE = BASE_DIR / "valid_dataset.jsonl"

ROLES = ("system", "user", "assistant")
MIN_ASSISTANT_WORDS = 5
# у документації OpenAI мінімум для файн-тюнінгу - 10 прикладів
MIN_EXAMPLES = 10


def to_messages(item: dict) -> dict:
    # з {"system": ..., "user": ..., "assistant": ...} робиться формат messages.
    # ролі, якої немає в сирих даних, просто не буде, і перевірка це покаже
    messages = [
        {"role": role, "content": str(item[role]).strip()}
        for role in ROLES
        if role in item and item[role] is not None
    ]
    return {"messages": messages}


def check_line(line_no: int, record: dict) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    messages = record.get("messages", [])
    roles = [m.get("role") for m in messages]

    missing = [role for role in ROLES if role not in roles]
    if missing:
        errors.append(f"Error: у рядку {line_no} немає ролей: {', '.join(missing)}")
    elif roles != list(ROLES):
        errors.append(f"Error: у рядку {line_no} неправильний порядок ролей: {', '.join(roles)}")

    for m in messages:
        if not m.get("content"):
            errors.append(f"Error: у рядку {line_no} порожнє повідомлення {m.get('role')}")

    for m in messages:
        if m.get("role") == "assistant" and m.get("content"):
            words = len(m["content"].split())
            if words < MIN_ASSISTANT_WORDS:
                warnings.append(f"Warning: Занадто коротка відповідь у рядку {line_no} ({words} сл.)")

    return errors, warnings


def main() -> None:
    # в консолі Windows інакше може впасти на українських символах
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        raw = json.loads(RAW_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.exit(f"Немає файлу {RAW_FILE.name}.")
    except json.JSONDecodeError as e:
        sys.exit(f"{RAW_FILE.name} - некоректний JSON: {e}")

    if not isinstance(raw, list):
        sys.exit(f"{RAW_FILE.name} має містити список діалогів.")

    records = [to_messages(item) for item in raw]

    valid, all_warnings, error_count = [], [], 0
    for line_no, record in enumerate(records, start=1):
        errors, warnings = check_line(line_no, record)
        for message in errors + warnings:
            print(message)
        all_warnings += warnings
        error_count += len(errors)
        # рядки з помилками в датасет не потрапляють, з попередженнями - потрапляють,
        # але їх варто виправити в raw.json і запустити скрипт ще раз
        if not errors:
            valid.append(record)

    # ensure_ascii=False - щоб у файлі була кирилиця, а не дід
    with OUT_FILE.open("w", encoding="utf-8", newline="\n") as f:
        for record in valid:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"\nДіалогів у {RAW_FILE.name}: {len(records)}. Записано у {OUT_FILE.name}: {len(valid)}. "
        f"Помилок: {error_count}, попереджень: {len(all_warnings)}."
    )
    if len(valid) < MIN_EXAMPLES:
        print(f"Warning: для файн-тюнінгу потрібно щонайменше {MIN_EXAMPLES} прикладів.")


if __name__ == "__main__":
    main()
