"""ДЗ 11 - команда з двох агентів (Architect і Coder) під керуванням супервізора.

python startup_team.py          - мета з завдання (хрестики-нулики)
python startup_team.py "мета"   - своя мета

Supervisor -> Architect -> Supervisor -> Coder -> Supervisor -> FINISH
"""

import operator
import os
import re
import sys
from pathlib import Path
from typing import Annotated, TypedDict

import httpx
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from openrouter import errors

# ключ лежить в .env в корені репо (він в гітігнорі)
load_dotenv()

BASE_DIR = Path(__file__).parent
CODE_FILE = BASE_DIR / "tic_tac_toe.py"

MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
MAX_TOKENS = 12000  # кодеру треба вмістити і міркування, і цілий файл з кодом
TEMPERATURE = 0.2

WORKERS = ("Architect", "Coder")
# супервізор, два працівники і ще раз супервізор - це вже 5 кроків графа,
# тож 10 залишає запас на одне повторне звернення, але не на нескінченне коло
RECURSION_LIMIT = 10

DEFAULT_GOAL = "Я хочу консольну гру 'Хрестики-нулики' на Python."

# промпти агентів взято з завдання, дописано тільки формат відповіді
ARCHITECT_PROMPT = (
    "Ти Software Architect. Твоя задача – прочитати бізнес-ідею і скласти чітку технічну структуру: "
    "які функції треба написати і яку логіку використати. Ти не пишеш код.\n"
    "Відповідай українською, коротко і структуровано: класи або функції, що кожна робить, "
    "і основний ігровий цикл."
)

CODER_PROMPT = (
    "Ти Senior Python Developer. Твоя задача – писати код виключно на основі архітектурного плану "
    "від Архітектора. Нічого не придумуй сам.\n"
    "Поверни один повний файл Python у блоці ```python ... ```, без пояснень до і після. "
    "Коментарі в коді пиши українською."
)

SUPERVISOR_PROMPT = """Ти менеджер команди розробки. У тебе є два працівники:
- Architect - складає технічний план, код не пише;
- Coder - пише код за планом архітектора.

Подивись на мету і на те, що команда вже зробила, і виріши, хто працює наступним.
Правила:
- якщо плану ще немає, наступний Architect;
- якщо план є, а коду немає, наступний Coder;
- якщо є і план, і код, який відповідає плану, роботу завершено - FINISH.

Відповідай ОДНИМ словом: Architect, Coder або FINISH."""


class TeamState(TypedDict):
    goal: str
    # operator.add - нові повідомлення дописуються в кінець, а не замінюють старі
    history: Annotated[list[tuple[str, str]], operator.add]
    next: str


def make_llm() -> ChatOpenRouter:
    return ChatOpenRouter(model=MODEL, max_tokens=MAX_TOKENS, temperature=TEMPERATURE)


def ask(system_prompt: str, user_text: str) -> str:
    answer = make_llm().invoke([("system", system_prompt), ("user", user_text)]).text.strip()
    if not answer:
        raise ValueError("модель повернула порожню відповідь")
    return answer


def last_from(state: TeamState, name: str) -> str | None:
    for author, text in reversed(state["history"]):
        if author == name:
            return text
    return None


def supervisor(state: TeamState) -> dict:
    # супервізор бачить роботу повністю. коли код обрізався до 1500 символів,
    # він вирішував, що код недописаний, і відправляв кодера писати його знову
    done = "\n\n".join(f"[{author}]\n{text}" for author, text in state["history"]) or "Ще нічого не зроблено."
    answer = ask(SUPERVISOR_PROMPT, f"Мета: {state['goal']}\n\nЩо вже зроблено:\n{done}")

    # модель може відповісти "Coder." або "**FINISH**", тому зайве прибирається
    choice = answer.split()[0].strip(" .*\"'`").capitalize()
    choice = "FINISH" if choice == "Finish" else choice
    if choice not in (*WORKERS, "FINISH"):
        raise ValueError(f"супервізор відповів незрозуміло: {answer[:100]}")

    return {"next": choice}


def architect(state: TeamState) -> dict:
    plan = ask(ARCHITECT_PROMPT, f"Бізнес-ідея: {state['goal']}")
    return {"history": [("Architect", plan)]}


def coder(state: TeamState) -> dict:
    plan = last_from(state, "Architect") or "Плану немає."
    code = ask(CODER_PROMPT, f"Мета: {state['goal']}\n\nАрхітектурний план:\n{plan}")
    return {"history": [("Coder", code)]}


def route(state: TeamState) -> str:
    return END if state["next"] == "FINISH" else state["next"]


def build_graph():
    graph = StateGraph(TeamState)
    graph.add_node("Supervisor", supervisor)
    graph.add_node("Architect", architect)
    graph.add_node("Coder", coder)

    graph.add_edge(START, "Supervisor")
    graph.add_conditional_edges("Supervisor", route, {"Architect": "Architect", "Coder": "Coder", END: END})
    # працівники завжди віддають результат назад супервізору
    graph.add_edge("Architect", "Supervisor")
    graph.add_edge("Coder", "Supervisor")
    return graph.compile()


def save_code(answer: str) -> bool:
    match = re.search(r"```python\s*\n(.*?)```", answer, re.DOTALL)
    if not match:
        return False
    CODE_FILE.write_text(match.group(1).strip() + "\n", encoding="utf-8")
    return True


def main() -> None:
    if not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("Не знайдено OPENROUTER_API_KEY. Додай його у файл .env (приклад в .env.example).")

    # в консолі Windows інакше може впасти на емодзі у відповіді
    sys.stdout.reconfigure(encoding="utf-8")

    goal = " ".join(sys.argv[1:]) or DEFAULT_GOAL
    print(f"Мета: {goal}\n")

    code = None
    try:
        # stream_mode="updates" віддає результат кожного вузла, щойно він відпрацював
        for update in build_graph().stream(
            {"goal": goal, "history": [], "next": ""},
            config={"recursion_limit": RECURSION_LIMIT},
            stream_mode="updates",
        ):
            for node, output in update.items():
                if node == "Supervisor":
                    print(f">>> Supervisor: далі {output['next']}")
                    continue
                for author, text in output["history"]:
                    print(f"\n{'=' * 25} {author} {'=' * 25}\n\n{text}\n")
                    if author == "Coder":
                        code = text
    except GraphRecursionError:
        sys.exit(f"Команда не впоралась за {RECURSION_LIMIT} кроків і була зупинена.")
    except errors.UnauthorizedResponseError:
        sys.exit("Невірний API-ключ. Перевір OPENROUTER_API_KEY у файлі .env.")
    except errors.TooManyRequestsResponseError:
        sys.exit("Забагато запитів або закінчився ліміт. Спробуй пізніше.")
    except errors.OpenRouterError as e:
        sys.exit(f"Помилка API ({e.status_code}): {e.message}")
    except httpx.TransportError:
        sys.exit("Немає з'єднання з API. Перевір інтернет.")
    except ValueError as e:
        sys.exit(f"Помилка: {e}")

    if code and save_code(code):
        print(f"\nКод збережено у {CODE_FILE.name}")


if __name__ == "__main__":
    main()
