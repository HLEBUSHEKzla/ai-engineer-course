# AI Engineer: домашні завдання

Домашні завдання з курсу AI Engineer (Web Academy). Кожне завдання лежить в окремій папці:

- [`hw01_ask_claude`](hw01_ask_claude): скрипт, що ставить запитання Claude через API
- [`hw02_temperature_arena`](hw02_temperature_arena): порівняння відповідей з temperature 0.0 і 1.0
- [`hw03_support_extractor`](hw03_support_extractor): розбір повідомлень служби підтримки в JSON через OpenRouter
- [`hw04_smart_agent`](hw04_smart_agent): агент, який сам шукає товари на складі
- [`hw05_content_pipeline`](hw05_content_pipeline): заголовок і вступ до статті через ланцюжки LangChain
- [`hw06_moderator_graph`](hw06_moderator_graph): модерація коментарів через граф на LangGraph
- [`hw07_code_explorer`](hw07_code_explorer): пошук по коду за змістом, локально через Ollama і LanceDB
- [`hw08_router_faq_bot`](hw08_router_faq_bot): бот підтримки роутера, який відповідає тільки за довідником (RAG)
- [`hw09_pro_rag`](hw09_pro_rag): RAG з переписуванням запиту через LLM і реранкером FlashRank
- [`hw10_research_agent`](hw10_research_agent): ReAct-агент, який сам шукає у Вікіпедії і зберігає есе у файл
- [`hw11_startup_team`](hw11_startup_team): команда агентів (архітектор і кодер) під керуванням супервізора на LangGraph
- [`hw12_offline_rag`](hw12_offline_rag): RAG по приватному файлу повністю локально, з моделлю qwen2.5 в Ollama
- [`hw13_dataset_builder`](hw13_dataset_builder): підготовка і перевірка датасету для файн-тюнінгу у форматі JSONL
- [`hw14_api_server`](hw14_api_server): бекенд на FastAPI з історією чатів і захистом через API-ключ
- [`hw15_deploy`](hw15_deploy): той самий бекенд у Docker-контейнері, підготовлений до розгортання на Render

Ідея фінального проєкту описана у [`FINAL_PROJECT.md`](FINAL_PROJECT.md).

## Запуск

Потрібен Python 3.10 або новіший. Віртуальне середовище, залежності й API-ключі спільні для всього репозиторію, тому налаштування робиться один раз у корені.

```bash
git clone https://github.com/HLEBUSHEKzla/ai-engineer-course.git
cd ai-engineer-course
```

Створення й активація venv на Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

На macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

У PyCharm цей інтерпретатор обирається так: Settings → Project → Python Interpreter → Add Interpreter → Existing, далі `venv/Scripts/python.exe` (Windows) або `venv/bin/python` (macOS / Linux).

Встановлення залежностей:

```bash
pip install -r requirements.txt
```

API-ключі зберігаються у файлі `.env` у корені репозиторію: достатньо скопіювати `.env.example` в `.env` і вписати свій `ANTHROPIC_API_KEY` (ДЗ 1 і 2) та `OPENROUTER_API_KEY` (ДЗ 3–6, 8–11, 14 і 15). Для ДЗ 14 і 15 потрібен ще `SERVER_API_KEY` - пароль від власного API, будь-який довгий випадковий рядок. Файл `.env` додано в `.gitignore`, тож на GitHub ключі не потраплять. Скрипти з будь-якої папки знаходять їх автоматично. Для ДЗ 7 ключ не потрібен, але треба встановити [Ollama](https://ollama.com/download), вона ж потрібна і для ДЗ 8, 9 та 12. ДЗ 12 працює взагалі без ключів і без інтернету.

## Додавання нового завдання

Кожне нове завдання отримує окрему папку `hwNN_назва`. Нові бібліотеки дописуються в кореневий `requirements.txt`, а саме завдання додається до списку вище.
