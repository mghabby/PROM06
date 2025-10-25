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
ENV HF_HOME=/home/user/.cache/huggingface
ENV TRANSFORMERS_CACHE=/home/user/.cache/huggingface/transformers
ENV HF_DATASETS_CACHE=/home/user/.cache/huggingface/datasets

# Expose port 7860 (Hugging Face Spaces default)
EXPOSE 7860

# Start Streamlit
CMD ["streamlit", "run", "main.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
