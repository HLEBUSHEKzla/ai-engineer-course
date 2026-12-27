"""
ДЗ 14 - бекенд для чат-бота на FastAPI.

POST /chat               - повідомлення від користувача, відповідь від LLM
GET  /history/{user_id}  - уся переписка користувача
GET  /                   - перевірка, що сервер живий (без ключа)

Обидва робочі ендпоінти пускають тільки з заголовком X-API-Key.
Історія живе у звичайному словнику, тож після перезапуску сервера все зникає.

Запуск (з папки hw14_api_server):
    uvicorn api_server:app --reload
Документація: http://localhost:8000/docs
"""

import os
import secrets

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
# модель міркує перед відповіддю, тому токенів треба із запасом
MAX_TOKENS = 4000
TEMPERATURE = 0.5
# скільки останніх повідомлень з історії віддавати моделі, щоб промпт не ріс безкінечно
HISTORY_LIMIT = 20

SYSTEM_PROMPT = (
    "Ти привітний асистент. Відповідай українською, коротко і по суті. "
    "Пам'ятай, про що йшлося раніше в розмові."
)

# ключ, з яким клієнти ходять до цього сервера. це не ключ OpenRouter,
# а окремий пароль саме для нашого API
SERVER_API_KEY = os.getenv("SERVER_API_KEY")
if not SERVER_API_KEY:
    raise RuntimeError("Немає SERVER_API_KEY у .env або в змінних середовища")
if not os.getenv("OPENROUTER_API_KEY"):
    raise RuntimeError("Немає OPENROUTER_API_KEY у .env або в змінних середовища")

llm = ChatOpenAI(
    model=MODEL,
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_tokens=MAX_TOKENS,
    temperature=TEMPERATURE,
    timeout=120,
)

# "база даних": user_id -> список повідомлень {"role": ..., "content": ...}
fake_db: dict[str, list[dict[str, str]]] = {}


# --- захист ---

# auto_error=False, щоб помилку з однаковим текстом кидати самому
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: str | None = Security(api_key_header)) -> None:
    # compare_digest порівнює за однаковий час, щоб ключ не підбирали по таймінгу
    if not api_key or not secrets.compare_digest(api_key, SERVER_API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Невірний або відсутній API ключ",
        )


# --- схеми запитів і відповідей ---

class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64, examples=["123"])
    message: str = Field(min_length=1, max_length=4000, examples=["Привіт, як справи?"])


class ChatResponse(BaseModel):
    response: str


class Message(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    user_id: str
    history: list[Message]


# --- застосунок ---

app = FastAPI(
    title="AI Chat API",
    description="Чат з LLM, історія по user_id. Потрібен заголовок X-API-Key.",
    version="1.0.0",
)


def to_langchain(history: list[dict[str, str]]) -> list:
    """переганяє історію з бази у повідомлення для LangChain"""
    messages = []
    for item in history[-HISTORY_LIMIT:]:
        if item["role"] == "user":
            messages.append(HumanMessage(item["content"]))
        else:
            messages.append(AIMessage(item["content"]))
    return messages


@app.get("/", tags=["service"])
async def health():
    # без ключа - щоб хостинг міг перевіряти, що сервіс піднявся
    return {"status": "ok"}


@app.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["chat"],
)
async def chat(request: ChatRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Порожнє повідомлення")

    history = fake_db.get(request.user_id, [])
    prompt = [SystemMessage(SYSTEM_PROMPT), *to_langchain(history), HumanMessage(message)]

    # ainvoke - той самий invoke, тільки не блокує сервер, поки модель думає
    try:
        answer = await llm.ainvoke(prompt)
    except Exception as e:
        # у відповідь клієнту тільки тип помилки, без подробиць
        print(f"помилка LLM: {type(e).__name__}: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM не відповіла ({type(e).__name__})",
        )

    text = answer.content.strip() if isinstance(answer.content, str) else ""
    if not text:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM повернула порожню відповідь",
        )

    # зберігаємо тільки коли все вдалось, щоб в історії не висіли питання без відповіді
    fake_db.setdefault(request.user_id, []).extend([
        {"role": "user", "content": message},
        {"role": "assistant", "content": text},
    ])
    return ChatResponse(response=text)


@app.get(
    "/history/{user_id}",
    response_model=HistoryResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["chat"],
)
async def get_history(user_id: str):
    if user_id not in fake_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Користувача {user_id} не знайдено",
        )
    return HistoryResponse(user_id=user_id, history=fake_db[user_id])
