FROM python:3.12-slim

# llama-cpp-python compiles llama.cpp for the CPU it is built on.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data_spec ./data_spec
RUN pip install --no-cache-dir ".[llm]"

# Databases, questions and model are downloaded (and SHA-256 checked) on first start into /app/data and /app/models.
ENV TEXT2SQL_HOME=/app
EXPOSE 8000
CMD ["text2sql-eval", "serve", "--host", "0.0.0.0", "--port", "8000"]
