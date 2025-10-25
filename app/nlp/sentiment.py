"""
Sentiment Analysis Pipeline
Lightweight sentiment analysis using cardiffnlp/twitter-roberta-base-sentiment-latest
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

@st.cache_resource
def _load_sentiment_model():
    """Load sentiment model with caching"""
    try:
        from transformers import pipeline
        
        # Use Twitter-specific model for better domain fit
        sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            return_all_scores=True
        )
        
        logger.info("Sentiment model loaded successfully")
        return sentiment_pipeline
        
    except Exception as e:
        logger.error(f"Failed to load sentiment model: {e}")
        return None

class SentimentPipeline:
    """Sentiment analysis pipeline"""
    
    def __init__(self):
        """Initialize sentiment pipeline"""
        self.model = _load_sentiment_model()
    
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
