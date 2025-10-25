FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

# Hugging Face Spaces expects apps to listen on port 7860
EXPOSE 7860

CMD ["streamlit", "run", "app/ui/main.py", "--server.port=7860", "--server.address=0.0.0.0"]
