FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# (optional but helps with some deps)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./

# 1) Install CPU PyTorch from the official CPU wheel index (fast & correct)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.4.1

# 2) Install the rest of the deps
RUN pip install --no-cache-dir -r requirements.txt

# 3) Pre-download the multilingual model (speeds up container start)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"

COPY app.py ./
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "app:app", "--host=0.0.0.0", "--port=8080", "--workers=1"]
