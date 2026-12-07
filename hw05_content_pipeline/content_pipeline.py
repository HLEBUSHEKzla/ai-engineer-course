"""ДЗ 5 - конвеєр на LangChain: тема -> заголовок -> вступ до статті.

python content_pipeline.py          - тема за замовчуванням
python content_pipeline.py "тема"   - своя тема
"""

import os
import sys

import openai
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

# ключ лежить в .env в корені репо (він в гітігнорі)
load_dotenv()

MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
MAX_TOKENS = 4000
TEMPERATURE = 0.7  # для заголовків треба трохи креативу

DEFAULT_TOPIC = "Майбутнє космічного туризму"


def build_chain(api_key: str):
    model = ChatOpenAI(
        model=MODEL,
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )

    # ланцюжок 1 - генератор ідей
    prompt1 = ChatPromptTemplate.from_template(
        "Придумай 1 яскравий заголовок українською для статті на тему: {topic}. "
        "Напиши тільки сам заголовок, без лапок і пояснень."
    )
    chain1 = prompt1 | model | StrOutputParser()

    # ланцюжок 2 - письменник
    prompt2 = ChatPromptTemplate.from_template(
        "Напиши українською короткий абзац-вступ (3-4 речення) для статті із заголовком: {title}. "
        "Напиши тільки сам абзац, без заголовка і Markdown."
    )
    chain2 = prompt2 | model | StrOutputParser()

    # assign додає в словник нове поле і передає його далі:
    # {topic} -> {topic, title} -> {topic, title, text}
    # якби заголовок не треба було виводити, вистачило б {"title": chain1} | chain2
    return RunnablePassthrough.assign(title=chain1) | RunnablePassthrough.assign(text=chain2)


def main() -> None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("Не знайдено OPENROUTER_API_KEY. Додай його у файл .env (приклад в .env.example).")

    # в консолі Windows інакше може впасти на емодзі у відповіді
    sys.stdout.reconfigure(encoding="utf-8")

    topic = " ".join(sys.argv[1:]) or DEFAULT_TOPIC
    overall_chain = build_chain(api_key)

    print(f"Тема: {topic}\n")
    try:
        result = overall_chain.invoke({"topic": topic})
    except openai.AuthenticationError:
        sys.exit("Невірний API-ключ. Перевір OPENROUTER_API_KEY у файлі .env.")
    except openai.RateLimitError:
        sys.exit("Забагато запитів або закінчився ліміт. Спробуй пізніше.")
    except openai.APIConnectionError:
        sys.exit("Немає з'єднання з API. Перевір інтернет.")
    except openai.APIStatusError as e:
        sys.exit(f"Помилка API ({e.status_code}): {e.message}")
    except ValueError as e:
        # OpenRouter іноді повертає помилку зі статусом 200, LangChain кидає на неї ValueError
        sys.exit(f"Помилка API: {e}")

    if not result["title"] or not result["text"]:
        sys.exit("Модель повернула порожню відповідь. Спробуй ще раз.")

    print(result["title"].strip())
    print()
    print(result["text"].strip())


if __name__ == "__main__":
    main()
