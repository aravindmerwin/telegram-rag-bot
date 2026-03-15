FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Pre-download HuggingFace models at build time (speeds up first start)
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
from transformers import pipeline; \
pipeline('text2text-generation', model='google/flan-t5-base')"

CMD ["python", "bot.py"]
