# Aging Cure AI Agent System - production image
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application
COPY config/ config/
COPY src/ src/
COPY simulations/ simulations/
COPY agents/ agents/

# Default: run agent system (override with docker run or compose)
ENV PYTHONPATH=/app
ENV LLM_PROVIDER=mock
CMD ["python", "-m", "src.main"]
