"""
Emotion Analysis Pipeline
Lightweight emotion analysis using SamLowe/roberta-base-go_emotions
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
from typing import List, Dict, Any
import logging
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

logger = logging.getLogger(__name__)

EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"

@st.cache_resource(show_spinner=False)
def _load_emotion_pipe():
    """Load emotion model with safetensors and low memory usage"""
    try:
        tok = AutoTokenizer.from_pretrained(EMOTION_MODEL, use_fast=True, trust_remote_code=False)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            EMOTION_MODEL,
            use_safetensors=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        return pipeline(
            "text-classification",
            model=mdl,
            tokenizer=tok,
            device=-1,
            top_k=None,
            batch_size=16,                     # Batch processing for speed
            truncation=True,                    # Handle long texts
            max_length=128                     # Explicitly set max length
        )
    except Exception as e:
        logger.warning(f"Emotion model load failed, falling back to rule-based: {e}")
        return None

class EmotionPipeline:
    """Emotion analysis pipeline"""
    
    def __init__(self):
        """Initialize emotion pipeline"""
        self.model = _load_emotion_pipe()
        
        # GoEmotions label mapping to readable names
        self.emotion_labels = {
            "admiration": "admiration",
            "amusement": "amusement", 
            "anger": "anger",
            "annoyance": "annoyance",
            "approval": "approval",
            "caring": "caring",
            "confusion": "confusion",
            "curiosity": "curiosity",
            "desire": "desire",
            "disappointment": "disappointment",
            "disapproval": "disapproval",
            "disgust": "disgust",
            "embarrassment": "embarrassment",
            "excitement": "excitement",
            "fear": "fear",
            "gratitude": "gratitude",
            "grief": "grief",
            "joy": "joy",
            "love": "love",
            "nervousness": "nervousness",
            "optimism": "optimism",
            "pride": "pride",
            "realization": "realization",
            "relief": "relief",
            "remorse": "remorse",
            "sadness": "sadness",
            "surprise": "surprise",
            "neutral": "neutral"
        }
    
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict emotions for tweets"""
        
        if self.model is None:
            logger.warning("Emotion model not available, using fallback")
            return self._fallback_emotion(df)
        
        if df.empty or "text" not in df.columns:
            return df
        
        try:
            # Get texts
            texts = df["text"].tolist()
            
            # Predict in batches to avoid memory issues
            batch_size = 16  # Smaller batch for emotion model
            all_predictions = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                batch_predictions = self.model(batch_texts)
                all_predictions.extend(batch_predictions)
            
            # Extract emotion labels and scores
            emotions = []
            emotion_scores = []
            
            for prediction in all_predictions:
                # Get the highest scoring emotion
                best_emotion = max(prediction, key=lambda x: x['score'])
                emotion_label = best_emotion['label']
                
                # Map to readable name
                readable_emotion = self.emotion_labels.get(emotion_label, emotion_label)
                
                emotions.append(readable_emotion)
                emotion_scores.append(best_emotion['score'])
            
            # Add to DataFrame
            df = df.copy()
            df["emotion"] = emotions
            df["emotion_score"] = emotion_scores
            
            logger.info(f"Predicted emotions for {len(df)} tweets")
            return df
            
        except Exception as e:
            logger.error(f"Emotion prediction failed: {e}")
            return self._fallback_emotion(df)
    
    def _fallback_emotion(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fallback emotion analysis using simple heuristics"""
        
        if df.empty:
            return df
        
        df = df.copy()
        
        # Simple keyword-based emotion detection
        emotion_keywords = {
            "joy": ["happy", "excited", "great", "amazing", "wonderful", "fantastic"],
            "sadness": ["sad", "depressed", "unhappy", "disappointed", "upset"],
            "anger": ["angry", "mad", "furious", "annoyed", "irritated"],
            "fear": ["scared", "afraid", "worried", "nervous", "anxious"],
            "surprise": ["surprised", "shocked", "unexpected", "wow"],
            "love": ["love", "adore", "cherish", "heart", "romantic"],
            "neutral": ["ok", "fine", "normal", "regular", "standard"]
        }
        
        emotions = []
        emotion_scores = []
        
        for text in df["text"]:
            text_lower = text.lower()
            
            # Count keyword matches for each emotion
            emotion_counts = {}
            for emotion, keywords in emotion_keywords.items():
                count = sum(1 for keyword in keywords if keyword in text_lower)
                emotion_counts[emotion] = count
            
            # Get emotion with highest count
            if emotion_counts:
                best_emotion = max(emotion_counts, key=emotion_counts.get)
                best_count = emotion_counts[best_emotion]
                
                if best_count > 0:
                    emotions.append(best_emotion)
                    emotion_scores.append(min(0.8, 0.5 + best_count * 0.1))
                else:
                    emotions.append("neutral")
                    emotion_scores.append(0.5)
            else:
                emotions.append("neutral")
                emotion_scores.append(0.5)
        
        df["emotion"] = emotions
        df["emotion_score"] = emotion_scores
        
        logger.info("Used fallback emotion analysis")
        return df
    
    def get_emotion_distribution(self, df: pd.DataFrame) -> Dict[str, int]:
        """Get emotion distribution"""
        if "emotion" not in df.columns:
            return {"neutral": 0}
        
        return df["emotion"].value_counts().to_dict()
    
    def get_top_emotions(self, df: pd.DataFrame, top_n: int = 10) -> Dict[str, int]:
        """Get top N emotions"""
        if "emotion" not in df.columns:
            return {"neutral": 0}
        
        return df["emotion"].value_counts().head(top_n).to_dict()
