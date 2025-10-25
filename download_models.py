#!/usr/bin/env python3
"""
Pre-download Hugging Face models for Docker build
"""

import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def main():
    # Set cache directories
    os.environ['HF_HOME'] = '/app/cache/huggingface'
    os.environ['TRANSFORMERS_CACHE'] = '/app/cache/huggingface'
    os.environ['HF_DATASETS_CACHE'] = '/app/cache/huggingface'
    
    print("Downloading sentiment model...")
    try:
        tokenizer = AutoTokenizer.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment')
        model = AutoModelForSequenceClassification.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment')
        print("✅ Sentiment model downloaded successfully!")
    except Exception as e:
        print(f"❌ Error downloading sentiment model: {e}")
    
    print("Downloading emotion model...")
    try:
        tokenizer = AutoTokenizer.from_pretrained('j-hartmann/emotion-english-distilroberta-base')
        model = AutoModelForSequenceClassification.from_pretrained('j-hartmann/emotion-english-distilroberta-base')
        print("✅ Emotion model downloaded successfully!")
    except Exception as e:
        print(f"❌ Error downloading emotion model: {e}")
    
    print("🎉 Model download complete!")

if __name__ == "__main__":
    main()
