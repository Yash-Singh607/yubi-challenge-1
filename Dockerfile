FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock

COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/
COPY scripts/ ./scripts/
COPY README.md SUBMISSION.md Makefile run.py ./

RUN pip install --no-cache-dir --no-deps --no-build-isolation -e .

CMD ["python", "-m", "bond_engine", "run"]
