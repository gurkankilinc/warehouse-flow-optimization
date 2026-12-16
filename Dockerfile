FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt starlette uvicorn

COPY config.py ./
COPY src ./src
COPY app ./app
COPY data ./data
COPY tests/fixtures ./tests/fixtures

EXPOSE 8000 8501

CMD ["python", "-m", "src.api.app", "--host", "0.0.0.0", "--port", "8000"]
