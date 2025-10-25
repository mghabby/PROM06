"""
DistilBERT-based sentiment analysis model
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


class DistilBERTSentimentModel:
    """DistilBERT-based sentiment analysis model with caching and optimization"""

    def __init__(self, model_name: str = "cardiffnlp/twitter-roberta-base-sentiment"):
        """Initialize the sentiment model"""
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

        # Load model
        self._load_model()

    def _load_model(self):
        """Load the DistilBERT model and tokenizer"""
        try:
            logger.info(f"Loading sentiment model: {self.model_name}")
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
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                return_all_scores=True,
            )

            load_time = time.time() - start_time
            logger.info(
                f"Model loaded successfully in {load_time:.2f}s on {self.device}"
            )

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for sentiment analysis"""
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

    def _predict_single(self, text: str) -> Dict[str, Any]:
        """Predict sentiment for a single text"""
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
                return {"label": "NEUTRAL", "score": 0.5, "confidence": 0.0}

            # Predict sentiment
            start_time = time.time()

            with torch.no_grad():
                results = self.pipeline(processed_text)

            inference_time = time.time() - start_time

            # Process results
            if isinstance(results, list) and len(results) > 0:
                result = results[0]

                # Extract the highest confidence prediction
                if isinstance(result, list) and len(result) > 0:
                    best_prediction = max(result, key=lambda x: x["score"])
                    label = best_prediction["label"]
                    score = best_prediction["score"]
                else:
                    label = result["label"]
                    score = result["score"]
            else:
                label = "NEUTRAL"
                score = 0.5

            # Map labels to standard format
            label_mapping = {
                "LABEL_0": "NEGATIVE",
                "LABEL_1": "NEUTRAL",
                "LABEL_2": "POSITIVE",
                "NEGATIVE": "NEGATIVE",
                "NEUTRAL": "NEUTRAL",
                "POSITIVE": "POSITIVE",
            }

            mapped_label = label_mapping.get(label, "NEUTRAL")

            # Calculate confidence
            confidence = score if mapped_label != "NEUTRAL" else 1.0 - score

            prediction = {
                "label": mapped_label,
                "score": score,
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
            logger.error(f"Error predicting sentiment for text: {e}")
            return {
                "label": "NEUTRAL",
                "score": 0.5,
                "confidence": 0.0,
                "inference_time": 0.0,
            }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict sentiment for a batch of texts"""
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
                    {"label": "NEUTRAL", "score": 0.5, "confidence": 0.0} for _ in texts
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

                    # Extract the highest confidence prediction
                    if isinstance(result, list) and len(result) > 0:
                        best_prediction = max(result, key=lambda x: x["score"])
                        label = best_prediction["label"]
                        score = best_prediction["score"]
                    else:
                        label = result["label"]
                        score = result["score"]

                    # Map labels
                    label_mapping = {
                        "LABEL_0": "NEGATIVE",
                        "LABEL_1": "NEUTRAL",
                        "LABEL_2": "POSITIVE",
                        "NEGATIVE": "NEGATIVE",
                        "NEUTRAL": "NEUTRAL",
                        "POSITIVE": "POSITIVE",
                    }

                    mapped_label = label_mapping.get(label, "NEUTRAL")
                    confidence = score if mapped_label != "NEUTRAL" else 1.0 - score

                    predictions.append(
                        {
                            "label": mapped_label,
                            "score": score,
                            "confidence": confidence,
                            "inference_time": avg_time_per_text,
                        }
                    )
                else:
                    # Empty text
                    predictions.append(
                        {
                            "label": "NEUTRAL",
                            "score": 0.5,
                            "confidence": 0.0,
                            "inference_time": 0.0,
                        }
                    )

            return predictions

        except Exception as e:
            logger.error(f"Error in batch prediction: {e}")
            return [
                {"label": "NEUTRAL", "score": 0.5, "confidence": 0.0} for _ in texts
            ]

    def predict_dataframe(
        self, df: pd.DataFrame, text_column: str = "text"
    ) -> pd.DataFrame:
        """Predict sentiment for a DataFrame"""
        try:
            if df is None or df.empty:
                return df

            # Extract texts
            texts = df[text_column].tolist()

            # Predict sentiment
            predictions = self.predict_batch(texts)

            # Add predictions to DataFrame
            result_df = df.copy()

            # Extract prediction components
            result_df["sentiment_label"] = [pred["label"] for pred in predictions]
            result_df["sentiment_score"] = [pred["score"] for pred in predictions]
            result_df["sentiment_confidence"] = [
                pred["confidence"] for pred in predictions
            ]
            result_df["inference_time"] = [
                pred["inference_time"] for pred in predictions
            ]

            # Add binary sentiment for compatibility
            result_df["sentiment"] = result_df["sentiment_label"].map(
                {"POSITIVE": "Positive", "NEUTRAL": "Neutral", "NEGATIVE": "Negative"}
            )

            return result_df

        except Exception as e:
            logger.error(f"Error predicting sentiment for DataFrame: {e}")
            return df

    def get_sentiment_distribution(self, df: pd.DataFrame) -> Dict[str, int]:
        """Get sentiment distribution from DataFrame"""
        try:
            if df is None or df.empty or "sentiment_label" not in df.columns:
                return {"POSITIVE": 0, "NEUTRAL": 0, "NEGATIVE": 0}

            # Count sentiment labels
            sentiment_counts = df["sentiment_label"].value_counts()

            # Map to standard format
            distribution = {
                "POSITIVE": sentiment_counts.get("POSITIVE", 0),
                "NEUTRAL": sentiment_counts.get("NEUTRAL", 0),
                "NEGATIVE": sentiment_counts.get("NEGATIVE", 0),
            }

            return distribution

        except Exception as e:
            logger.error(f"Error getting sentiment distribution: {e}")
            return {"POSITIVE": 0, "NEUTRAL": 0, "NEGATIVE": 0}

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
            }

            return stats

        except Exception as e:
            logger.error(f"Error getting performance stats: {e}")
            return {}

    def clear_cache(self):
        """Clear the prediction cache"""
        with self.cache_lock:
            self.cache.clear()
        logger.info("Sentiment model cache cleared")

    def reset_stats(self):
        """Reset performance statistics"""
        self.inference_times = []
        self.cache_hits = 0
        self.cache_misses = 0
        logger.info("Sentiment model statistics reset")

    def test_performance(self, num_samples: int = 100) -> Dict[str, Any]:
        """Test model performance with sample texts"""
        try:
            # Generate sample texts
            sample_texts = [
                "This is amazing! I love it!",
                "This is terrible. I hate it.",
                "This is okay, nothing special.",
                "Great product, highly recommended!",
                "Worst experience ever, avoid at all costs.",
                "It's fine, could be better.",
                "Absolutely fantastic!",
                "Completely disappointed.",
                "Not bad, but not great either.",
                "Outstanding quality and service!",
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
            }

            with open(model_path / "config.json", "w") as f:
                json.dump(config, f, indent=2)

            logger.info(f"Model saved to {model_path}")

        except Exception as e:
            logger.error(f"Error saving model: {e}")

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

            # Load model and tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(model_path)
            )
            self.model.to(self.device)
            self.model.eval()

            # Recreate pipeline
            self.pipeline = pipeline(
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                return_all_scores=True,
            )

            logger.info(f"Model loaded from {model_path}")

        except Exception as e:
            logger.error(f"Error loading model: {e}")
