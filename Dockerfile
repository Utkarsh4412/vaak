FROM python:3.12.13-slim-bookworm AS builder
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /bin/uv
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

FROM python:3.12.13-slim-bookworm
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl ffmpeg libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/.venv /app/.venv
COPY vaak /app/vaak
COPY config.example.yaml pyproject.toml ./
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app PYTHONUNBUFFERED=1 VAAK_HOST=0.0.0.0 VAAK_PORT=7860 HF_HOME=/data/hf XDG_CACHE_HOME=/data/cache GRADIO_ANALYTICS_ENABLED=False
EXPOSE 7860
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=3 CMD curl -f http://localhost:7860/ready || exit 1
CMD ["python", "-m", "vaak.cli", "--server-name", "0.0.0.0"]
