"""ДЗ 4 - агент, який сам шукає товари на складі (tool calling).

python smart_agent.py "питання"   - одне питання
python smart_agent.py             - чат
"""

import json
import os
import sys

import openai
from dotenv import load_dotenv

# ключ лежить в .env в корені репо (він в гітігнорі)
load_dotenv()

# безкоштовна модель, яка вміє викликати функції
MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
MAX_TOKENS = 4000
TEMPERATURE = 0.2  # консультанту важлива точність, а не креатив
MAX_STEPS = 5  # щоб модель не викликала функцію по колу безкінечно

SYSTEM_PROMPT = (
    "Ти — консультант магазину техніки. Відповідай українською, коротко, без таблиць і Markdown. "
    "Ціни й наявність бери тільки з функції search_product, нічого не вигадуй. "
    "Якщо товару немає в наявності, так і скажи."
)

# замість справжньої бази даних
WAREHOUSE = [
    {"name": "Кавоварка Philips 2200", "price": 12999, "quantity": 4},
    {"name": "Кавоварка Krups Essential", "price": 14500, "quantity": 0},
    {"name": "Навушники Sony WH-1000XM5", "price": 13999, "quantity": 7},
    {"name": "Клавіатура Logitech K380", "price": 1899, "quantity": 15},
    {"name": "Миша Logitech M185", "price": 599, "quantity": 32},
]


def search_product(query: str) -> dict:
    """Імітує пошук товару на складі."""
    words = query.lower().split()
    found = [p for p in WAREHOUSE if words and all(word in p["name"].lower() for word in words)]
    if not found:
        return {"products": [], "message": f"За запитом '{query}' нічого не знайдено"}
    return {"products": found}


# опис функції для моделі: коду вона не бачить, тільки цей текст
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_product",
            "description": (
                "Шукає товари на складі магазину за назвою. Повертає список товарів: "
                "name (назва), price (ціна в гривнях), quantity (кількість на складі, 0 — немає в наявності). "
                "Викликай щоразу, коли питають про наявність, кількість або ціну товару. "
                "Якщо питають про кілька різних товарів, роби окремий виклик для кожного. "
                "Не викликай для привітань і загальних питань."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Тип товару, бренд або модель у називному відмінку, без зайвих слів. "
                            "Наприклад: 'кавоварка', 'Logitech', 'навушники Sony'"
                        ),
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }
]

FUNCTIONS = {"search_product": search_product}


def run_tool(call) -> str:
    # помилка теж повертається моделі, щоб вона могла виправити виклик
    print(f"[{call.function.name}: {call.function.arguments}]")
    try:
        result = FUNCTIONS[call.function.name](**json.loads(call.function.arguments))
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as e:
        result = {"error": f"Неправильний виклик функції: {e!r}"}
    return json.dumps(result, ensure_ascii=False)


def ask(client: openai.OpenAI, messages: list) -> str | None:
    for _ in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            messages=messages,
            tools=TOOLS,
        )
        # OpenRouter іноді повертає помилку зі статусом 200, тоді choices порожній
        if not response.choices:
            return None

        # повідомлення додається цілком, разом з tool_calls і міркуваннями моделі
        message = response.choices[0].message
        messages.append(message)
        if not message.tool_calls:
            return message.content

        # модель тільки просить викликати функцію, а виконує її цей код.
        # викликів може бути кілька одразу
        for call in message.tool_calls:
            messages.append({"role": "tool", "tool_call_id": call.id, "content": run_tool(call)})
    return None


def ask_safely(client: openai.OpenAI, messages: list) -> bool:
    # False якщо щось пішло не так
    try:
        answer = ask(client, messages)
    except openai.AuthenticationError:
        sys.exit("Невірний API-ключ. Перевір OPENROUTER_API_KEY у файлі .env.")
    except openai.RateLimitError:
        print("Забагато запитів або закінчився ліміт. Спробуй пізніше.")
        return False
    except openai.APIConnectionError:
        print("Немає з'єднання з API. Перевір інтернет.")
        return False
    except openai.APIStatusError as e:
        print(f"Помилка API ({e.status_code}): {e.message}")
        return False

    if not answer:
        print("Модель не дала відповіді. Спробуй ще раз.")
        return False
    print(f"Агент: {answer.strip()}")
    return True


def main() -> None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("Не знайдено OPENROUTER_API_KEY. Додай його у файл .env (приклад в .env.example).")

    # в консолі Windows інакше може впасти на емодзі у відповіді
    sys.stdout.reconfigure(encoding="utf-8")

    client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # одне питання з аргументів
    if len(sys.argv) > 1:
        messages.append({"role": "user", "content": " ".join(sys.argv[1:])})
        if not ask_safely(client, messages):
            sys.exit(1)
        return

    # чат
    print("Консультант магазину техніки. Вихід — exit.\n")
    while True:
        try:
            question = input("Ти: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "вихід"):
            break

        history_length = len(messages)
        messages.append({"role": "user", "content": question})
        if not ask_safely(client, messages):
            del messages[history_length:]  # невдалий хід прибирається з історії
        print()


if __name__ == "__main__":
    main()
