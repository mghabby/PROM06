"""
GoEmotions-based emotion classification model
"""

import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

logger = logging.getLogger(__name__)


class GoEmotionsModel:
    """GoEmotions-based emotion classification model with multi-label support"""

    def __init__(
        self, model_name: str = "j-hartmann/emotion-english-distilroberta-base"
    ):
        """Initialize the emotion model"""
        self.config = get_config()
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_length = self.config["model"]["max_length"]
        self.batch_size = self.config["model"]["batch_size"]
        self.inference_timeout = self.config["model"]["inference_timeout"]
        self.cache_size = self.config["model"]["cache_size"]

        # Initialize components
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.cache = {}
        self.cache_lock = threading.Lock()

        # Performance tracking
        self.inference_times = []
        self.cache_hits = 0
        self.cache_misses = 0

        # GoEmotions labels (28 categories)
        self.emotion_labels = [
            "admiration",
            "amusement",
            "anger",
            "annoyance",
            "approval",
            "caring",
            "confusion",
            "curiosity",
            "desire",
            "disappointment",
            "disapproval",
            "disgust",
            "embarrassment",
            "excitement",
            "fear",
            "gratitude",
            "grief",
            "joy",
            "love",
            "nervousness",
            "optimism",
            "pride",
            "realization",
            "relief",
            "remorse",
            "sadness",
            "surprise",
            "neutral",
        ]

        # Emotion categories for grouping
        self.emotion_categories = {
            "positive": [
                "admiration",
                "amusement",
                "approval",
                "caring",
                "excitement",
                "gratitude",
                "joy",
                "love",
                "optimism",
                "pride",
                "relief",
                "surprise",
            ],
            "negative": [
                "anger",
                "annoyance",
                "disappointment",
                "disapproval",
                "disgust",
                "embarrassment",
                "fear",
                "grief",
                "nervousness",
                "remorse",
                "sadness",
            ],
            "neutral": ["confusion", "curiosity", "desire", "realization", "neutral"],
        }

        # Load model
        self._load_model()

    def _load_model(self):
        """Load the GoEmotions model and tokenizer"""
        try:
            logger.info(f"Loading emotion model: {self.model_name}")
            start_time = time.time()

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, use_fast=True, padding_side="right"
            )

            # Load model
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            )

            # Move to device
            self.model.to(self.device)
            self.model.eval()

            # Create pipeline for easier inference
            self.pipeline = pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                return_all_scores=True,
            )

            load_time = time.time() - start_time
            logger.info(
                f"Emotion model loaded successfully in {load_time:.2f}s on {self.device}"
            )

        except Exception as e:
            logger.error(f"Error loading emotion model: {e}")
            raise

    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for emotion classification"""
        if not isinstance(text, str):
            return ""

        # Basic text cleaning
        text = text.strip()

        # Remove extra whitespace
        text = " ".join(text.split())

        # Truncate if too long
        if len(text) > 512:
            text = text[:512]

        return text

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        return hash(text.strip().lower())

    def _predict_single(self, text: str, threshold: float = 0.3) -> Dict[str, Any]:
        """Predict emotions for a single text"""
        try:
            # Check cache first
            cache_key = self._get_cache_key(text)

            with self.cache_lock:
                if cache_key in self.cache:
                    self.cache_hits += 1
                    return self.cache[cache_key]

            # Preprocess text
            processed_text = self._preprocess_text(text)

            if not processed_text:
                return {
                    "emotions": ["neutral"],
                    "scores": [1.0],
                    "confidence": 0.0,
                    "inference_time": 0.0,
                }

            # Predict emotions
            start_time = time.time()

            with torch.no_grad():
                results = self.pipeline(processed_text)

            inference_time = time.time() - start_time

            # Process results
            if isinstance(results, list) and len(results) > 0:
                result = results[0]

                # Extract emotions above threshold
                emotions = []
                scores = []

                for item in result:
                    if item["score"] >= threshold:
                        emotions.append(item["label"])
                        scores.append(item["score"])

                # If no emotions above threshold, take the top one
                if not emotions:
                    top_emotion = max(result, key=lambda x: x["score"])
                    emotions = [top_emotion["label"]]
                    scores = [top_emotion["score"]]

                # Calculate confidence
                confidence = max(scores) if scores else 0.0

            else:
                emotions = ["neutral"]
                scores = [1.0]
                confidence = 0.0

            prediction = {
                "emotions": emotions,
                "scores": scores,
                "confidence": confidence,
                "inference_time": inference_time,
            }

            # Cache the result
            with self.cache_lock:
                if len(self.cache) < self.cache_size:
                    self.cache[cache_key] = prediction
                else:
                    # Remove oldest entry (simple FIFO)
                    oldest_key = next(iter(self.cache))
                    del self.cache[oldest_key]
                    self.cache[cache_key] = prediction

            self.cache_misses += 1
            self.inference_times.append(inference_time)

            return prediction

        except Exception as e:
            logger.error(f"Error predicting emotions for text: {e}")
            return {
                "emotions": ["neutral"],
                "scores": [1.0],
                "confidence": 0.0,
                "inference_time": 0.0,
            }

    def predict_batch(
        self, texts: List[str], threshold: float = 0.3
    ) -> List[Dict[str, Any]]:
        """Predict emotions for a batch of texts"""
        try:
            if not texts:
                return []

            # Preprocess texts
            processed_texts = [self._preprocess_text(text) for text in texts]

            # Filter out empty texts
            valid_texts = [text for text in processed_texts if text]
            valid_indices = [i for i, text in enumerate(processed_texts) if text]

            if not valid_texts:
                return [
                    {
                        "emotions": ["neutral"],
                        "scores": [1.0],
                        "confidence": 0.0,
                        "inference_time": 0.0,
                    }
                    for _ in texts
                ]

            # Batch prediction
            start_time = time.time()

            with torch.no_grad():
                results = self.pipeline(valid_texts, batch_size=self.batch_size)

            batch_time = time.time() - start_time
            avg_time_per_text = batch_time / len(valid_texts)

            # Process results
            predictions = []
            result_idx = 0

            for i, _text in enumerate(texts):
                if i in valid_indices:
                    # Valid text
                    result = results[result_idx]
                    result_idx += 1

                    # Extract emotions above threshold
                    emotions = []
                    scores = []

                    for item in result:
                        if item["score"] >= threshold:
                            emotions.append(item["label"])
                            scores.append(item["score"])

                    # If no emotions above threshold, take the top one
                    if not emotions:
                        top_emotion = max(result, key=lambda x: x["score"])
                        emotions = [top_emotion["label"]]
                        scores = [top_emotion["score"]]

                    # Calculate confidence
                    confidence = max(scores) if scores else 0.0

                    predictions.append(
                        {
                            "emotions": emotions,
                            "scores": scores,
                            "confidence": confidence,
                            "inference_time": avg_time_per_text,
                        }
                    )
                else:
                    # Empty text
                    predictions.append(
                        {
                            "emotions": ["neutral"],
                            "scores": [1.0],
                            "confidence": 0.0,
                            "inference_time": 0.0,
                        }
                    )

            return predictions

        except Exception as e:
            logger.error(f"Error in batch emotion prediction: {e}")
            return [
                {
                    "emotions": ["neutral"],
                    "scores": [1.0],
                    "confidence": 0.0,
                    "inference_time": 0.0,
                }
                for _ in texts
            ]

    def predict_dataframe(
        self, df: pd.DataFrame, text_column: str = "text", threshold: float = 0.3
    ) -> pd.DataFrame:
        """Predict emotions for a DataFrame"""
        try:
            if df is None or df.empty:
                return df

            # Extract texts
            texts = df[text_column].tolist()

            # Predict emotions
            predictions = self.predict_batch(texts, threshold)

            # Add predictions to DataFrame
            result_df = df.copy()

            # Extract prediction components
            result_df["emotions"] = [pred["emotions"] for pred in predictions]
            result_df["emotion_scores"] = [pred["scores"] for pred in predictions]
            result_df["emotion_confidence"] = [
                pred["confidence"] for pred in predictions
            ]
            result_df["emotion_inference_time"] = [
                pred["inference_time"] for pred in predictions
            ]

            # Add primary emotion (highest scoring)
            result_df["primary_emotion"] = [
                pred["emotions"][0] if pred["emotions"] else "neutral"
                for pred in predictions
            ]

            # Add emotion category
            result_df["emotion_category"] = result_df["primary_emotion"].apply(
                self._get_emotion_category
            )

            # Add multi-label flag
            result_df["is_multi_label"] = [
                len(pred["emotions"]) > 1 for pred in predictions
            ]

            return result_df

        except Exception as e:
            logger.error(f"Error predicting emotions for DataFrame: {e}")
            return df

    def _get_emotion_category(self, emotion: str) -> str:
        """Get emotion category (positive, negative, neutral)"""
        for category, emotions in self.emotion_categories.items():
            if emotion in emotions:
                return category
        return "neutral"

    def get_emotion_distribution(self, df: pd.DataFrame) -> Dict[str, int]:
        """Get emotion distribution from DataFrame"""
        try:
            if df is None or df.empty or "primary_emotion" not in df.columns:
                return dict.fromkeys(self.emotion_labels, 0)

            # Count primary emotions
            emotion_counts = df["primary_emotion"].value_counts()

            # Create distribution dictionary
            distribution = {
                emotion: emotion_counts.get(emotion, 0)
                for emotion in self.emotion_labels
            }

            return distribution

        except Exception as e:
            logger.error(f"Error getting emotion distribution: {e}")
            return dict.fromkeys(self.emotion_labels, 0)

    def get_emotion_category_distribution(self, df: pd.DataFrame) -> Dict[str, int]:
        """Get emotion category distribution from DataFrame"""
        try:
            if df is None or df.empty or "emotion_category" not in df.columns:
                return {"positive": 0, "negative": 0, "neutral": 0}

            # Count emotion categories
            category_counts = df["emotion_category"].value_counts()

            # Create distribution dictionary
            distribution = {
                "positive": category_counts.get("positive", 0),
                "negative": category_counts.get("negative", 0),
                "neutral": category_counts.get("neutral", 0),
            }

            return distribution

        except Exception as e:
            logger.error(f"Error getting emotion category distribution: {e}")
            return {"positive": 0, "negative": 0, "neutral": 0}

    def get_multi_label_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get multi-label statistics from DataFrame"""
        try:
            if df is None or df.empty or "is_multi_label" not in df.columns:
                return {
                    "multi_label_count": 0,
                    "multi_label_percentage": 0.0,
                    "avg_emotions_per_tweet": 1.0,
                }

            # Calculate multi-label statistics
            multi_label_count = df["is_multi_label"].sum()
            total_tweets = len(df)
            multi_label_percentage = (
                (multi_label_count / total_tweets * 100) if total_tweets > 0 else 0.0
            )

            # Calculate average emotions per tweet
            if "emotions" in df.columns:
                avg_emotions_per_tweet = df["emotions"].apply(len).mean()
            else:
                avg_emotions_per_tweet = 1.0

            return {
                "multi_label_count": multi_label_count,
                "multi_label_percentage": multi_label_percentage,
                "avg_emotions_per_tweet": avg_emotions_per_tweet,
            }

        except Exception as e:
            logger.error(f"Error getting multi-label stats: {e}")
            return {
                "multi_label_count": 0,
                "multi_label_percentage": 0.0,
                "avg_emotions_per_tweet": 1.0,
            }

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get model performance statistics"""
        try:
            stats = {
                "model_name": self.model_name,
                "device": self.device,
                "cache_size": len(self.cache),
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
                "cache_hit_rate": (
                    self.cache_hits / (self.cache_hits + self.cache_misses)
                    if (self.cache_hits + self.cache_misses) > 0
                    else 0
                ),
                "total_inferences": len(self.inference_times),
                "avg_inference_time": (
                    np.mean(self.inference_times) if self.inference_times else 0
                ),
                "max_inference_time": (
                    np.max(self.inference_times) if self.inference_times else 0
                ),
                "min_inference_time": (
                    np.min(self.inference_times) if self.inference_times else 0
                ),
                "inference_timeout": self.inference_timeout,
                "meets_timeout": (
                    np.mean(self.inference_times) < self.inference_timeout
                    if self.inference_times
                    else True
                ),
                "emotion_labels": len(self.emotion_labels),
                "emotion_categories": len(self.emotion_categories),
            }

            return stats

        except Exception as e:
            logger.error(f"Error getting performance stats: {e}")
            return {}

    def clear_cache(self):
        """Clear the prediction cache"""
        with self.cache_lock:
            self.cache.clear()
        logger.info("Emotion model cache cleared")

    def reset_stats(self):
        """Reset performance statistics"""
        self.inference_times = []
        self.cache_hits = 0
        self.cache_misses = 0
        logger.info("Emotion model statistics reset")

    def test_performance(self, num_samples: int = 100) -> Dict[str, Any]:
        """Test model performance with sample texts"""
        try:
            # Generate sample texts
            sample_texts = [
                "I love this! It's amazing!",
                "This is terrible. I hate it.",
                "I'm so excited about this!",
                "I'm really disappointed.",
                "This makes me so happy!",
                "I'm worried about this.",
                "I'm grateful for this opportunity.",
                "This is confusing.",
                "I'm proud of this achievement.",
                "I'm sad about this news.",
            ] * (num_samples // 10)

            # Test single predictions
            single_times = []
            for text in sample_texts[:10]:
                start_time = time.time()
                self._predict_single(text)
                single_times.append(time.time() - start_time)

            # Test batch predictions
            batch_start = time.time()
            self.predict_batch(sample_texts)
            batch_time = time.time() - batch_start

            # Calculate statistics
            stats = {
                "num_samples": num_samples,
                "single_prediction_avg": np.mean(single_times),
                "single_prediction_max": np.max(single_times),
                "single_prediction_min": np.min(single_times),
                "batch_prediction_total": batch_time,
                "batch_prediction_avg": batch_time / num_samples,
                "meets_timeout_single": np.mean(single_times) < self.inference_timeout,
                "meets_timeout_batch": (batch_time / num_samples)
                < self.inference_timeout,
                "throughput_per_second": (
                    num_samples / batch_time if batch_time > 0 else 0
                ),
            }

            return stats

        except Exception as e:
            logger.error(f"Error testing performance: {e}")
            return {}

    def get_emotion_labels(self) -> List[str]:
        """Get list of emotion labels"""
        return self.emotion_labels.copy()

    def get_emotion_categories(self) -> Dict[str, List[str]]:
        """Get emotion categories mapping"""
        return self.emotion_categories.copy()

    def save_model(self, path: str):
        """Save the model to disk"""
        try:
            model_path = Path(path)
            model_path.mkdir(parents=True, exist_ok=True)

            # Save model and tokenizer
            self.model.save_pretrained(str(model_path))
            self.tokenizer.save_pretrained(str(model_path))

            # Save configuration
            config = {
                "model_name": self.model_name,
                "max_length": self.max_length,
                "batch_size": self.batch_size,
                "inference_timeout": self.inference_timeout,
                "cache_size": self.cache_size,
                "device": self.device,
                "emotion_labels": self.emotion_labels,
                "emotion_categories": self.emotion_categories,
            }

            with open(model_path / "config.json", "w") as f:
                json.dump(config, f, indent=2)

            logger.info(f"Emotion model saved to {model_path}")

        except Exception as e:
            logger.error(f"Error saving emotion model: {e}")

    def load_model(self, path: str):
        """Load the model from disk"""
        try:
            model_path = Path(path)

            if not model_path.exists():
                logger.error(f"Model path does not exist: {model_path}")
                return

            # Load configuration
            config_path = model_path / "config.json"
            if config_path.exists():
                with open(config_path) as f:
                    config = json.load(f)

                # Update configuration
                self.max_length = config.get("max_length", self.max_length)
                self.batch_size = config.get("batch_size", self.batch_size)
                self.inference_timeout = config.get(
                    "inference_timeout", self.inference_timeout
                )
                self.cache_size = config.get("cache_size", self.cache_size)
                self.emotion_labels = config.get("emotion_labels", self.emotion_labels)
                self.emotion_categories = config.get(
                    "emotion_categories", self.emotion_categories
                )

            # Load model and tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(model_path)
            )
            self.model.to(self.device)
            self.model.eval()

            # Recreate pipeline
            self.pipeline = pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                return_all_scores=True,
            )

            logger.info(f"Emotion model loaded from {model_path}")

        except Exception as e:
            logger.error(f"Error loading emotion model: {e}")
