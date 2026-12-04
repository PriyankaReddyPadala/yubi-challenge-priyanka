# Pinned base image tag + pinned lockfile = reproducible build.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app

COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

COPY src ./src
COPY tests ./tests

# Default: run the test suite, then the full evaluation (~20 s total).
CMD ["sh", "-c", "python -m pytest -q && python -m illiquid_valuation --out /app/results"]
