"""ДЗ 12 - RAG, який повністю працює на своєму комп'ютері (Ollama: bge-m3 + qwen2.5:7b).

python offline_rag.py   - проіндексувати private_data.txt і ставити питання в циклі

Інтернет і API-ключі не потрібні, текст нікуди не відправляється.
"""

import sys
import warnings
from pathlib import Path

import ollama
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# той самий конектор до LanceDB, що і в ДЗ 7 (про причину там у коментарі)
warnings.filterwarnings("ignore", message=".*langchain-community.*")
from langchain_community.vectorstores import LanceDB  # noqa: E402

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "private_data.txt"
DB_DIR = BASE_DIR / ".lancedb"

EMBEDDING_MODEL = "bge-m3"
# qwen2.5 українською пише помітно краще, ніж llama3.2 такого ж класу
LLM_MODEL = "qwen2.5:7b"
TEMPERATURE = 0.0

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3

# промпт з завдання без змін
PROMPT = (
    "Ти конфіденційний асистент. Дай відповідь на запитання, базуючись лише на цьому тексті: "
    "{context}. Запитання: {question}"
)


def load_chunks() -> list[Document]:
    text = DATA_FILE.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.create_documents([text], metadatas=[{"source": DATA_FILE.name}])


def build_store(chunks: list[Document]) -> LanceDB:
    # overwrite - щоб при повторному запуску чанки не дублювались
    return LanceDB.from_documents(
        chunks,
        OllamaEmbeddings(model=EMBEDDING_MODEL),
        uri=str(DB_DIR),
        table_name="private",
        mode="overwrite",
    )


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain(store: LanceDB):
    retriever = store.as_retriever(search_kwargs={"k": TOP_K})
    prompt = ChatPromptTemplate.from_template(PROMPT)
    llm = ChatOllama(model=LLM_MODEL, temperature=TEMPERATURE)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def chat_loop(chain) -> None:
    while True:
        try:
            question = input("Ви: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in ("exit", "вихід"):
            break

        # відповідь друкується частинами, щойно модель їх генерує,
        # бо на звичайному ноутбуці локальна модель відповідає не миттєво
        print("Бот: ", end="", flush=True)
        for piece in chain.stream(question):
            print(piece, end="", flush=True)
        print("\n")


def main() -> None:
    # в консолі Windows інакше може впасти на емодзі у відповіді, а введений
    # через пайп або консоль PyCharm текст прочитається як cp1251
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")

    chunks = load_chunks()
    print(f"Індексація {DATA_FILE.name}, чанків: {len(chunks)}...")
    try:
        store = build_store(chunks)
        print(f"Готово. Модель: {LLM_MODEL}. Питайте ('exit' для виходу).\n")
        chat_loop(build_chain(store))
    except ConnectionError:
        sys.exit("Ollama не запущена. Запусти її і спробуй ще раз.")
    except ollama.ResponseError as e:
        sys.exit(
            f"Помилка Ollama: {e.error}\n"
            f"Якщо моделі немає, виконай: ollama pull {EMBEDDING_MODEL} і ollama pull {LLM_MODEL}"
        )


if __name__ == "__main__":
    main()


# Приклади запитів (qwen2.5:7b, temperature 0.0, без інтернету):
#
# Ви: Яка виручка за квартал і який чистий прибуток?
# Бот: Згідно з наданим внутрішнім фінансовим звітом за III квартал 2026 року:
# - Виручка за квартал склала 18 400 000 грн.
# - Чистий прибуток за квартал - 2 150 000 грн.
#
# Ви: Скільки коштував новий ростер і що зробили зі старим?
# Бот: Новий ростер Giesen W30 коштував 2 350 000 грн. Старий ростер був проданий пекарні «Тепла Скоринка» за 380 000 грн.
#
# Ви: Яку компанію планують купити і за яку максимальну ціну?
# Бот: Компанію, яку планують купити, є "Чорний Бобер" з Тернополя. Максимальна ціна, яку засновники готові заплатити, становить 6 500 000 грн.
#
# Питання не по темі промпт з завдання не забороняє, тому модель відповідає з власних знань:
#
# Ви: Яка столиця Франції?
# Бот: Запитання про столицю Франції не пов'язане з інформацією, яку ви надали. Однак, відповідь на ваше запитання є: столиця Франції - Париж.
