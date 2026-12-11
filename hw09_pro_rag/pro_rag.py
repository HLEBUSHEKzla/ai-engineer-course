"""ДЗ 9 (8-1) - RAG з переписуванням запиту і переранжуванням через FlashRank.

python pro_rag.py              - тестове питання з завдання
python pro_rag.py "питання"    - своє питання
"""

import os
import sys
import warnings
from operator import itemgetter
from pathlib import Path

import ollama
import openai
from dotenv import load_dotenv
from flashrank import Ranker
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI

warnings.filterwarnings("ignore", message=".*langchain-community.*")
from langchain_community.document_compressors import FlashrankRerank  # noqa: E402
from langchain_community.vectorstores import LanceDB  # noqa: E402

# ключ лежить в .env в корені репо (він в гітігнорі)
load_dotenv()

BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / ".lancedb"
# flashrank за замовчуванням кладе модель в /tmp, на Windows це C:\tmp
RERANK_CACHE_DIR = BASE_DIR / ".flashrank"

EMBEDDING_MODEL = "bge-m3"
# у README flashrank вона позначена як найкращий cross-encoder
RERANK_MODEL = "ms-marco-MiniLM-L-12-v2"
MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
MAX_TOKENS = 4000
TEMPERATURE = 0.0

SEARCH_K = 8  # скільки кандидатів дає векторний пошук
RERANK_TOP_N = 3  # скільки з них лишає реранкер

DEFAULT_QUESTION = "Коли вони випустили свій перший комп'ютер?"

# факти англійською, бо реранкери flashrank навчені на англійських текстах
# (чому не багатомовна MultiBERT - в README)
FACTS = [
    "Apple was founded by Steve Jobs, Steve Wozniak and Ronald Wayne on April 1, 1976, in California.",
    "Ronald Wayne left Apple just 12 days after it was founded and sold his 10% stake for $800.",
    "Apple's first computer, the Apple I, was released in July 1976. Wozniak hand-built the boards, and it sold for $666.66.",
    "The Apple II was introduced in April 1977. It became one of the first mass-market personal computers and could display color graphics.",
    "Apple went public in December 1980. Its IPO was the largest since Ford went public in 1956.",
    "The Apple Lisa, released in 1983, was one of the first computers with a graphical interface and a mouse, but it cost $9,995 and sold poorly.",
    "The Macintosh was introduced on January 24, 1984, two days after the \"1984\" commercial directed by Ridley Scott aired during the Super Bowl.",
    "In 1985, after a conflict with the board and CEO John Sculley, Steve Jobs left Apple and founded NeXT.",
    "In early 1997 Apple completed its purchase of NeXT, and Jobs returned to the company, later becoming its CEO again.",
    "The iMac G3 came out in 1998 in a translucent Bondi Blue case and helped Apple recover from its crisis.",
    "The first iPod was released in October 2001 and held about a thousand songs.",
    "The iPhone was introduced on January 9, 2007, at the Macworld conference.",
    "In January 2007 the company changed its name from Apple Computer, Inc. to Apple Inc.",
    "In November 2020 Apple unveiled its own M1 chip and began moving the Mac from Intel processors to Apple silicon.",
    "On August 2, 2018, Apple became the first US public company to reach a market value of $1 trillion.",
]

# промпт з завдання, дописано тільки мову запиту
REWRITE_PROMPT = (
    "Користувач задав питання: {question}. Перепиши його так, щоб воно звучало як ідеальний "
    "пошуковий запит для енциклопедії. Поверни ТІЛЬКИ текст нового запиту. "
    "Запит напиши англійською мовою."
)

ANSWER_SYSTEM_PROMPT = """Ти відповідаєш на питання про історію компаній.
Користуйся тільки фактами в тегах <context> (вони англійською). Якщо там немає відповіді, напиши: «У базі фактів немає відповіді на це питання.»
Відповідай українською одним-двома реченнями, без Markdown."""

ANSWER_USER_PROMPT = """<context>
{context}
</context>

Питання: {question}"""


def build_store() -> LanceDB:
    docs = [Document(page_content=fact, metadata={"fact_id": i}) for i, fact in enumerate(FACTS, start=1)]
    # overwrite - щоб при повторному запуску факти не дублювались
    return LanceDB.from_documents(
        docs,
        OllamaEmbeddings(model=EMBEDDING_MODEL),
        uri=str(DB_DIR),
        table_name="facts",
        mode="overwrite",
    )


def format_docs(docs: list[Document]) -> str:
    return "\n".join(f"- {doc.page_content}" for doc in docs)


def build_pipeline(store: LanceDB, api_key: str):
    llm = ChatOpenAI(
        model=MODEL,
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )

    rewrite_prompt = ChatPromptTemplate.from_template(REWRITE_PROMPT)
    rewrite_chain = rewrite_prompt | llm | StrOutputParser()

    # векторний пошук бере з запасом, а реранкер перечитує кожну пару
    # "запит + факт" разом і лишає тільки найкращі
    base_retriever = store.as_retriever(search_kwargs={"k": SEARCH_K})
    ranker = Ranker(model_name=RERANK_MODEL, cache_dir=str(RERANK_CACHE_DIR), log_level="WARNING")
    compressor = FlashrankRerank(client=ranker, model=RERANK_MODEL, top_n=RERANK_TOP_N)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=base_retriever
    )

    answer_prompt = ChatPromptTemplate.from_messages(
        [("system", ANSWER_SYSTEM_PROMPT), ("human", ANSWER_USER_PROMPT)]
    )
    answer_chain = (
        {"context": lambda x: format_docs(x["documents"]), "question": itemgetter("question")}
        | answer_prompt
        | llm
        | StrOutputParser()
    )

    # {question} -> {question, search_query} -> {..., documents} -> {..., answer}
    # проміжні поля лишаються в результаті, щоб їх можна було показати
    return (
        RunnablePassthrough.assign(search_query=rewrite_chain)
        | RunnablePassthrough.assign(documents=itemgetter("search_query") | compression_retriever)
        | RunnablePassthrough.assign(answer=answer_chain)
    )


def main() -> None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("Не знайдено OPENROUTER_API_KEY. Додай його у файл .env (приклад в .env.example).")

    # в консолі Windows інакше може впасти на емодзі у відповіді
    sys.stdout.reconfigure(encoding="utf-8")

    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION

    print(f"Індексація фактів: {len(FACTS)}...")
    try:
        store = build_store()
        pipeline = build_pipeline(store, api_key)
        result = pipeline.invoke({"question": question})
    except ConnectionError:
        sys.exit("Ollama не запущена. Запусти її і спробуй ще раз.")
    except ollama.ResponseError as e:
        sys.exit(f"Помилка Ollama: {e.error}\nЯкщо моделі немає, виконай: ollama pull {EMBEDDING_MODEL}")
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

    print(f"\nПитання: {question}")
    print(f"Пошуковий запит: {result['search_query'].strip()}")
    print(f"\nПісля реранкінгу (з {SEARCH_K} кандидатів лишилось {len(result['documents'])}):")
    for doc in result["documents"]:
        print(f"  [{doc.metadata['relevance_score']:.3f}] {doc.page_content}")
    print(f"\nВідповідь: {result['answer'].strip() or '(модель повернула порожню відповідь)'}")


if __name__ == "__main__":
    main()
