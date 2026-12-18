# Multi-architecture container (linux/amd64, linux/arm64).
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    PROXY_MODEL_ID=gemini-2.0-flash \
    PROTECTED_TERMS_FILE=/data/protected_terms.txt \
    DEBUG_DUMP_DIR=/tmp/redaction-debug

RUN groupadd --gid 1000 app \
    && useradd --uid 1000 --gid 1000 --home-dir /app --shell /usr/sbin/nologin --no-create-home app \
    && mkdir -p /app /data /tmp/redaction-debug \
    && chown -R app:app /app /data /tmp/redaction-debug

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY app /app/app
COPY protected_terms.example.txt /app/protected_terms.example.txt

RUN chown -R app:app /app

USER app

EXPOSE 8080

CMD ["python", "-m", "app"]
