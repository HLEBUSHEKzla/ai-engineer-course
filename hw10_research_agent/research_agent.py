"""ДЗ 10 - ReAct-агент, який сам шукає у Вікіпедії і зберігає результат у файл.

python research_agent.py             - завдання про SpaceX з домашки
python research_agent.py "завдання"  - своє завдання
"""

import os
import sys
import warnings
from pathlib import Path
from urllib.parse import unquote

import httpx
import wikipedia
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openrouter import ChatOpenRouter
from langgraph.errors import GraphRecursionError
from openrouter import errors

# у LangGraph 1.x create_react_agent перенесли в langchain.agents.create_agent,
# але в завданні потрібен саме він, тому попередження про перенесення приховане
warnings.filterwarnings("ignore", message=".*create_react_agent has been moved.*")
from langgraph.prebuilt import create_react_agent  # noqa: E402

# ключ лежить в .env в корені репо (він в гітігнорі)
load_dotenv()

BASE_DIR = Path(__file__).parent

MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
MAX_TOKENS = 4000
TEMPERATURE = 0.2  # як в ДЗ 4: на стандартній температурі модель вставляла символи інших мов
THOUGHT_LIMIT = 400  # міркування буває довгим, у консоль іде початок

WIKI_LANG = "uk"
WIKI_SENTENCES = 8
# Вікіпедія вимагає від програм свій User-Agent. Стандартний з бібліотеки
# wikipedia ділять усі її користувачі, і на нього часто приходить 429
WIKI_USER_AGENT = "ai-course-research-agent/1.0 (educational homework script) python-wikipedia/1.4.0"
ALLOWED_SUFFIXES = (".txt", ".md")
# один крок агента - це два вузли графа (модель і інструменти),
# тож 12 дає приблизно 5 викликів інструментів
RECURSION_LIMIT = 12

DEFAULT_TASK = (
    "Знайди у Вікіпедії інформацію про компанію SpaceX. Напиши коротке есе на основі "
    "знайденого (2 абзаци) і збережи його у файл 'spacex_report.txt'."
)

SYSTEM_PROMPT = """Ти агент-дослідник. У тебе є два інструменти:
- search_wikipedia - шукає статтю у Вікіпедії і повертає її короткий зміст;
- save_to_file - зберігає текст у файл.

Працюй крок за кроком: подумай, що потрібно зробити далі, виклич потрібний інструмент, подивись на результат і тоді вирішуй, що робити далі.
Пиши тільки те, що є в результатах пошуку, нічого не вигадуй. Якщо пошук нічого не знайшов, спробуй інший запит.
Коли завдання виконано, коротко повідом про це користувачу. Відповідай українською."""

wikipedia.set_lang(WIKI_LANG)
wikipedia.set_user_agent(WIKI_USER_AGENT)


@tool
def search_wikipedia(query: str) -> str:
    """Шукає статтю у Вікіпедії і повертає її короткий зміст. query - назва статті або тема."""
    try:
        # auto_suggest=False, бо підказка Вікіпедії інколи підміняє запит іншою статтею
        page = wikipedia.page(query, auto_suggest=False)
        summary = wikipedia.summary(page.title, sentences=WIKI_SENTENCES, auto_suggest=False)
        return f"Стаття «{page.title}» ({unquote(page.url)}):\n{summary}"
    except wikipedia.DisambiguationError as e:
        options = ", ".join(dict.fromkeys(e.options[:10]))
        return f"Запит «{query}» неоднозначний. Можливі статті: {options}. Уточни запит."
    except wikipedia.PageError:
        found = wikipedia.search(query, results=5)
        if found:
            return f"Статті «{query}» немає. Схожі статті: {', '.join(found)}."
        return f"За запитом «{query}» нічого не знайдено."
    except Exception as e:
        # помилку мережі краще віддати моделі, ніж обірвати всю роботу агента.
        # на 429 бібліотека падає з помилкою розбору JSON, бо отримує звичайний текст
        return f"Вікіпедія зараз не відповідає ({type(e).__name__}). Повторювати пошук немає сенсу."


@tool
def save_to_file(filename: str, content: str) -> str:
    """Створює текстовий файл з іменем filename і записує в нього content."""
    # з імені береться тільки сама назва, щоб агент не міг записати файл
    # кудись поза папкою з завданням (наприклад, "../../something")
    path = BASE_DIR / Path(filename).name
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        return f"Помилка: можна зберігати тільки файли {', '.join(ALLOWED_SUFFIXES)}."
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return "Успішно збережено"


def shorten(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "..."


def print_step(message) -> None:
    if isinstance(message, AIMessage):
        # ChatOpenRouter, на відміну від ChatOpenAI, не викидає міркування моделі,
        # а кладе їх в reasoning_content. Це і є Thought з ReAct
        thought = message.additional_kwargs.get("reasoning_content")
        if thought:
            print(f"\nThought: {shorten(thought, THOUGHT_LIMIT)}")
        for call in message.tool_calls:
            args = ", ".join(f"{key}={shorten(repr(value), 120)}" for key, value in call["args"].items())
            print(f"\nAction: {call['name']}({args})")
        if message.text and not message.tool_calls:
            print(f"\nFinal Answer: {message.text.strip()}")
    elif isinstance(message, ToolMessage):
        print(f"\nObservation: {shorten(message.text)}")


def main() -> None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("Не знайдено OPENROUTER_API_KEY. Додай його у файл .env (приклад в .env.example).")

    # в консолі Windows інакше може впасти на емодзі у відповіді
    sys.stdout.reconfigure(encoding="utf-8")

    llm = ChatOpenRouter(model=MODEL, api_key=api_key, max_tokens=MAX_TOKENS, temperature=TEMPERATURE)
    agent = create_react_agent(llm, tools=[search_wikipedia, save_to_file], prompt=SYSTEM_PROMPT)

    task = " ".join(sys.argv[1:]) or DEFAULT_TASK
    print(f"Завдання: {task}")
    last_message = None

    try:
        # stream_mode="updates" віддає результат кожного вузла графа окремо,
        # тому кроки агента видно одразу, а не тільки в кінці
        for update in agent.stream(
            {"messages": [("user", task)]},
            config={"recursion_limit": RECURSION_LIMIT},
            stream_mode="updates",
        ):
            for node_output in update.values():
                for message in node_output.get("messages", []):
                    print_step(message)
                    last_message = message
    except GraphRecursionError:
        sys.exit(f"\nАгент не впорався за {RECURSION_LIMIT} кроків і був зупинений.")
    except errors.UnauthorizedResponseError:
        sys.exit("Невірний API-ключ. Перевір OPENROUTER_API_KEY у файлі .env.")
    except errors.TooManyRequestsResponseError:
        sys.exit("Забагато запитів або закінчився ліміт. Спробуй пізніше.")
    except errors.OpenRouterError as e:
        sys.exit(f"Помилка API ({e.status_code}): {e.message}")
    except httpx.TransportError:
        sys.exit("Немає з'єднання з API. Перевір інтернет.")
    except ValueError as e:
        # OpenRouter іноді повертає помилку зі статусом 200, LangChain кидає на неї ValueError
        sys.exit(f"Помилка API: {e}")

    # коли кроки майже закінчились, create_react_agent не падає, а сам
    # відповідає цією фразою замість моделі
    if last_message is not None and last_message.text.startswith("Sorry, need more steps"):
        print(f"\nАгента зупинено: ліміт у {RECURSION_LIMIT} кроків вичерпано.")


if __name__ == "__main__":
    main()
