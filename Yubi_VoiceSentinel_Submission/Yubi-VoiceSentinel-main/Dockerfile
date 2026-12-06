FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock

COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/

CMD ["python", "-m", "voice_audit", "run"]
