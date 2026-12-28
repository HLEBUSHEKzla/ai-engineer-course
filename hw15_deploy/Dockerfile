FROM python:3.12-slim

# без .pyc і без буферизації, щоб логи одразу йшли в консоль Render
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# спочатку тільки залежності: поки requirements.txt не змінився,
# docker бере цей шар з кешу і не перевстановлює все при кожній правці коду
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api_server.py .

# не запускати сервер від root
RUN useradd --create-home appuser
USER appuser

# Render передає порт у змінній PORT (за замовчуванням 10000)
EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn api_server:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips='*'"]
