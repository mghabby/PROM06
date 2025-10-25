FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app/ ./app/
COPY .streamlit/ ./.streamlit/
COPY main.py .

# Create necessary directories
RUN mkdir -p /app/data /app/logs

# Set Hugging Face cache environment variables
ENV HF_HOME=/app/.cache/hf
ENV TRANSFORMERS_CACHE=/app/.cache/hf/transformers
ENV HF_DATASETS_CACHE=/app/.cache/hf/datasets
ENV TRANSFORMERS_OFFLINE=0

# Create cache directory
RUN mkdir -p /app/.cache/hf

# Optional: Pre-warm models (comment out if HF Spaces blocks network during build)
RUN python - <<'PY'
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    
    print("Pre-warming sentiment model...")
    tok = AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment-latest", use_fast=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        use_safetensors=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    
    print("Pre-warming emotion model...")
    tok = AutoTokenizer.from_pretrained("SamLowe/roberta-base-go_emotions", use_fast=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        "SamLowe/roberta-base-go_emotions",
        use_safetensors=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    
    print("Model pre-warming completed successfully!")
except Exception as e:
    print(f"Model pre-warming failed (will use first-run cache): {e}")
PY

# Expose port 7860 (Hugging Face Spaces default)
EXPOSE 7860

# Start Streamlit
CMD ["streamlit", "run", "main.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
