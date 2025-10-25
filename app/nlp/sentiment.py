"""
Sentiment Analysis Pipeline
Lightweight sentiment analysis using cardiffnlp/twitter-roberta-base-sentiment-latest
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
from typing import List, Dict, Any
import logging
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

logger = logging.getLogger(__name__)

SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

@st.cache_resource(show_spinner=False)
def _load_sentiment_pipe():
    """Load sentiment model with safetensors and low memory usage"""
    try:
        tok = AutoTokenizer.from_pretrained(SENTIMENT_MODEL, use_fast=True, trust_remote_code=False)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            SENTIMENT_MODEL,
            use_safetensors=True,              # Force safetensors
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        return pipeline(
            "text-classification",
            model=mdl,
            tokenizer=tok,
            device=-1,                         # CPU
            top_k=None,                        # Replaces return_all_scores=True
            batch_size=16,                     # Batch processing for speed
            truncation=True,                   # Handle long texts
            max_length=128                     # Explicitly set max length
        )
    except Exception as e:
        logger.warning(f"Sentiment model load failed, falling back to rule-based: {e}")
        return None

class SentimentPipeline:
    """Sentiment analysis pipeline"""
    
    def __init__(self):
        """Initialize sentiment pipeline"""
        self.model = _load_sentiment_pipe()
    
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict sentiment for tweets"""
        
        if self.model is None:
            logger.warning("Sentiment model not available, using fallback")
            return self._fallback_sentiment(df)
        
        if df.empty or "text" not in df.columns:
            return df
        
        try:
            # Get texts
            texts = df["text"].tolist()
            
            # Predict in batches to avoid memory issues
            batch_size = 32
            all_predictions = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                batch_predictions = self.model(batch_texts)
                all_predictions.extend(batch_predictions)
            
            # Extract sentiment labels and scores
            sentiments = []
            sentiment_scores = []
            
            for prediction in all_predictions:
                # Get the highest scoring sentiment
                best_sentiment = max(prediction, key=lambda x: x['score'])
                sentiments.append(best_sentiment['label'].lower())
                sentiment_scores.append(best_sentiment['score'])
            
            # Add to DataFrame
            df = df.copy()
            df["sentiment"] = sentiments
            df["sentiment_score"] = sentiment_scores
            
            logger.info(f"Predicted sentiment for {len(df)} tweets")
            return df
            
        except Exception as e:
            logger.error(f"Sentiment prediction failed: {e}")
            return self._fallback_sentiment(df)
    
    def _fallback_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fallback sentiment analysis using simple heuristics"""
        
        if df.empty:
            return df
        
        df = df.copy()
        
        # Simple keyword-based sentiment
        positive_words = ["good", "great", "excellent", "amazing", "love", "best", "happy", "wonderful"]
        negative_words = ["bad", "terrible", "awful", "hate", "worst", "sad", "angry", "disappointed"]
        
        sentiments = []
        sentiment_scores = []
        
        for text in df["text"]:
            text_lower = text.lower()
            
            pos_count = sum(1 for word in positive_words if word in text_lower)
            neg_count = sum(1 for word in negative_words if word in text_lower)
            
            if pos_count > neg_count:
                sentiments.append("positive")
                sentiment_scores.append(0.7)
            elif neg_count > pos_count:
                sentiments.append("negative")
                sentiment_scores.append(0.7)
            else:
                sentiments.append("neutral")
                sentiment_scores.append(0.5)
        
        df["sentiment"] = sentiments
        df["sentiment_score"] = sentiment_scores
        
        logger.info("Used fallback sentiment analysis")
        return df
    
    def get_sentiment_distribution(self, df: pd.DataFrame) -> Dict[str, int]:
        """Get sentiment distribution"""
        if "sentiment" not in df.columns:
            return {"positive": 0, "negative": 0, "neutral": 0}
        
        return df["sentiment"].value_counts().to_dict()
