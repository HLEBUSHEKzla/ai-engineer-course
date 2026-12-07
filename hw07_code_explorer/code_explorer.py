"""ДЗ 7 - пошук по коду за змістом (bge-m3 через Ollama + LanceDB).

python code_explorer.py   - проіндексувати my_project і шукати по ньому
"""

import sys
import warnings
from pathlib import Path

import ollama
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

# langchain-community більше не розвивають, про що воно пише при кожному запуску.
# але в новому пакеті langchain-lancedb поле source перезаписується шляхом до бази
warnings.filterwarnings("ignore", message=".*langchain-community.*")
from langchain_community.vectorstores import LanceDB  # noqa: E402

BASE_DIR = Path(__file__).parent
PROJECT_DIR = BASE_DIR / "my_project"
DB_DIR = BASE_DIR / ".lancedb"

EMBEDDING_MODEL = "bge-m3"
CHUNK_SIZE = 600  # у символах, приблизно одна невелика функція
CHUNK_OVERLAP = 60
TOP_K = 2


def load_chunks() -> list[Document]:
    # ріже спочатку по class і def, і тільки якщо шматок завеликий - по рядках
    splitter = RecursiveCharacterTextSplitter.from_language(
        Language.PYTHON, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = []
    for path in sorted(PROJECT_DIR.glob("*.py")):
        code = path.read_text(encoding="utf-8")
        chunks += splitter.create_documents([code], metadatas=[{"source": path.name}])
    return chunks


def build_store(chunks: list[Document]) -> LanceDB:
    # overwrite - щоб при повторному запуску чанки не дублювались
    return LanceDB.from_documents(
        chunks,
        OllamaEmbeddings(model=EMBEDDING_MODEL),
        uri=str(DB_DIR),
        table_name="code",
        mode="overwrite",
    )


def search_loop(store: LanceDB) -> None:
    while True:
        try:
            query = input("Що ви хочете знайти у коді? (або 'exit' для виходу): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() == "exit":
            break

        for number, doc in enumerate(store.similarity_search(query, k=TOP_K), start=1):
            print(f"\n--- {number}. {doc.metadata['source']} ---")
            print(doc.page_content)
        print()


def main() -> None:
    # в консолі Windows інакше може впасти на емодзі в коді
    sys.stdout.reconfigure(encoding="utf-8")

    chunks = load_chunks()
    if not chunks:
        sys.exit(f"У папці {PROJECT_DIR.name} немає Python-файлів.")

    print(f"Індексація, чанків: {len(chunks)}...")
    try:
        store = build_store(chunks)
        print("Готово.\n")
        search_loop(store)
    except ConnectionError:
        sys.exit("Ollama не запущена. Запусти її і спробуй ще раз.")
    except ollama.ResponseError as e:
        sys.exit(f"Помилка Ollama: {e.error}\nЯкщо моделі немає, виконай: ollama pull {EMBEDDING_MODEL}")


if __name__ == "__main__":
    main()
