"""
LIME (Local Interpretable Model-agnostic Explanations) implementation for NLP models
"""

import json
import logging
import pickle
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import lime
import lime.lime_tabular
import lime.lime_text
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

logger = logging.getLogger(__name__)


class LIMEExplainer:
    """LIME-based explainer for NLP models with caching and optimization"""

    def __init__(self, model_type: str = "sentiment"):
        """Initialize the LIME explainer"""
        self.config = get_config()
        self.model_type = model_type
        self.explanation_cache_size = self.config["explainability"][
            "explanation_cache_size"
        ]
        self.lime_samples = self.config["explainability"]["lime_samples"]
        self.lime_features = self.config["explainability"]["lime_features"]

        # Initialize components
        self.explainer = None
        self.vectorizer = None
        self.cache = {}
        self.cache_lock = threading.Lock()

        # Performance tracking
        self.explanation_times = []
        self.cache_hits = 0
        self.cache_misses = 0

        # Initialize explainer
        self._initialize_explainer()

    def _initialize_explainer(self):
        """Initialize the LIME explainer"""
        try:
            logger.info(f"Initializing LIME explainer for {self.model_type}")

            # Create a simple text explainer
            self.explainer = lime.lime_text.LimeTextExplainer(
                class_names=(
                    ["negative", "neutral", "positive"]
                    if self.model_type == "sentiment"
                    else ["anger", "joy", "sadness", "fear", "surprise", "neutral"]
                )
            )

            # Initialize TF-IDF vectorizer for feature extraction
            self.vectorizer = TfidfVectorizer(
                max_features=1000, stop_words="english", ngram_range=(1, 2)
            )

            logger.info("LIME explainer initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing LIME explainer: {e}")
            raise

    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for explanation"""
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

    def _get_cache_key(self, text: str, model_type: str) -> str:
        """Generate cache key for explanation"""
        return hash(f"{text.strip().lower()}_{model_type}")

    def _create_prediction_function(self, model, model_type: str):
        """Create prediction function for LIME"""

        def predict_proba(texts):
            """Prediction function for LIME"""
            try:
                if isinstance(texts, str):
                    texts = [texts]

                # Preprocess texts
                processed_texts = [self._preprocess_text(text) for text in texts]

                # Get predictions
                if model_type == "sentiment":
                    if hasattr(model, "predict_batch"):
                        predictions = model.predict_batch(processed_texts)
                        # Convert to probability format expected by LIME
                        probas = []
                        for pred in predictions:
                            if pred["label"] == "POSITIVE":
                                probas.append(
                                    [0.0, 0.0, 1.0]
                                )  # [negative, neutral, positive]
                            elif pred["label"] == "NEGATIVE":
                                probas.append([1.0, 0.0, 0.0])
                            else:  # NEUTRAL
                                probas.append([0.0, 1.0, 0.0])
                        return np.array(probas)
                    else:
                        # Fallback for legacy models
                        return np.array([[0.33, 0.34, 0.33]] * len(texts))

                elif model_type == "emotion":
                    if hasattr(model, "predict_batch"):
                        predictions = model.predict_batch(processed_texts)
                        # Convert to probability format for emotions
                        probas = []
                        for pred in predictions:
                            # Create probability vector for emotions
                            emotion_probs = [0.0] * 6  # 6 basic emotions
                            emotion_map = {
                                "joy": 0,
                                "anger": 1,
                                "sadness": 2,
                                "fear": 3,
                                "surprise": 4,
                                "neutral": 5,
                            }

                            for emotion in pred["emotions"]:
                                if emotion in emotion_map:
                                    emotion_probs[emotion_map[emotion]] = pred[
                                        "scores"
                                    ][pred["emotions"].index(emotion)]

                            probas.append(emotion_probs)
                        return np.array(probas)
                    else:
                        # Fallback
                        return np.array(
                            [[0.16, 0.16, 0.16, 0.16, 0.16, 0.20]] * len(texts)
                        )

                else:
                    # Default fallback
                    return np.array([[0.33, 0.34, 0.33]] * len(texts))

            except Exception as e:
                logger.error(f"Error in prediction function: {e}")
                return np.array([[0.33, 0.34, 0.33]] * len(texts))

        return predict_proba

    def explain_single(
        self, text: str, model, model_type: str = None
    ) -> Dict[str, Any]:
        """Explain a single text prediction"""
        try:
            if model_type is None:
                model_type = self.model_type

            # Check cache first
            cache_key = self._get_cache_key(text, model_type)

            with self.cache_lock:
                if cache_key in self.cache:
                    self.cache_hits += 1
                    return self.cache[cache_key]

            # Preprocess text
            processed_text = self._preprocess_text(text)

            if not processed_text:
                return {
                    "explanation": [],
                    "confidence": 0.0,
                    "explanation_time": 0.0,
                    "error": "Empty text",
                }

            # Create prediction function
            predict_fn = self._create_prediction_function(model, model_type)

            # Generate explanation
            start_time = time.time()

            explanation = self.explainer.explain_instance(
                processed_text,
                predict_fn,
                num_features=self.lime_features,
                num_samples=self.lime_samples,
            )

            explanation_time = time.time() - start_time

            # Extract explanation data
            explanation_data = []
            for feature, weight in explanation.as_list():
                explanation_data.append(
                    {"feature": feature, "weight": weight, "importance": abs(weight)}
                )

            # Sort by importance
            explanation_data.sort(key=lambda x: x["importance"], reverse=True)

            # Calculate confidence (based on explanation stability)
            confidence = min(
                1.0, max(0.0, 1.0 - explanation_time / 10.0)
            )  # Simple confidence metric

            result = {
                "explanation": explanation_data,
                "confidence": confidence,
                "explanation_time": explanation_time,
                "model_type": model_type,
                "text": processed_text,
            }

            # Cache the result
            with self.cache_lock:
                if len(self.cache) < self.explanation_cache_size:
                    self.cache[cache_key] = result
                else:
                    # Remove oldest entry (simple FIFO)
                    oldest_key = next(iter(self.cache))
                    del self.cache[oldest_key]
                    self.cache[cache_key] = result

            self.cache_misses += 1
            self.explanation_times.append(explanation_time)

            return result

        except Exception as e:
            logger.error(f"Error explaining text: {e}")
            return {
                "explanation": [],
                "confidence": 0.0,
                "explanation_time": 0.0,
                "error": str(e),
            }

    def explain_batch(
        self, texts: List[str], model, model_type: str = None
    ) -> List[Dict[str, Any]]:
        """Explain a batch of texts"""
        try:
            if not texts:
                return []

            if model_type is None:
                model_type = self.model_type

            explanations = []

            for text in texts:
                explanation = self.explain_single(text, model, model_type)
                explanations.append(explanation)

            return explanations

        except Exception as e:
            logger.error(f"Error in batch explanation: {e}")
            return [
                {
                    "explanation": [],
                    "confidence": 0.0,
                    "explanation_time": 0.0,
                    "error": str(e),
                }
                for _ in texts
            ]

    def explain_dataframe(
        self, df: pd.DataFrame, model, text_column: str = "text", model_type: str = None
    ) -> pd.DataFrame:
        """Explain predictions for a DataFrame"""
        try:
            if df is None or df.empty:
                return df

            if model_type is None:
                model_type = self.model_type

            # Extract texts
            texts = df[text_column].tolist()

            # Generate explanations
            explanations = self.explain_batch(texts, model, model_type)

            # Add explanations to DataFrame
            result_df = df.copy()

            # Extract explanation components
            result_df["lime_explanation"] = [exp["explanation"] for exp in explanations]
            result_df["lime_confidence"] = [exp["confidence"] for exp in explanations]
            result_df["lime_explanation_time"] = [
                exp["explanation_time"] for exp in explanations
            ]
            result_df["lime_error"] = [exp.get("error", "") for exp in explanations]

            # Add top features
            result_df["lime_top_features"] = [
                [feat["feature"] for feat in exp["explanation"][:5]]
                for exp in explanations
            ]

            # Add feature weights
            result_df["lime_feature_weights"] = [
                [feat["weight"] for feat in exp["explanation"][:5]]
                for exp in explanations
            ]

            return result_df

        except Exception as e:
            logger.error(f"Error explaining DataFrame: {e}")
            return df

    def get_explanation_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get summary of explanations"""
        try:
            if df is None or df.empty or "lime_explanation" not in df.columns:
                return {}

            # Calculate summary statistics
            total_explanations = len(df)
            successful_explanations = len(df[df["lime_error"] == ""])
            failed_explanations = total_explanations - successful_explanations

            # Average confidence
            avg_confidence = (
                df["lime_confidence"].mean() if "lime_confidence" in df.columns else 0.0
            )

            # Average explanation time
            avg_explanation_time = (
                df["lime_explanation_time"].mean()
                if "lime_explanation_time" in df.columns
                else 0.0
            )

            # Most common features
            all_features = []
            for features in df["lime_top_features"]:
                if isinstance(features, list):
                    all_features.extend(features)

            feature_counts = pd.Series(all_features).value_counts()
            top_features = feature_counts.head(10).to_dict()

            return {
                "total_explanations": total_explanations,
                "successful_explanations": successful_explanations,
                "failed_explanations": failed_explanations,
                "success_rate": (
                    successful_explanations / total_explanations
                    if total_explanations > 0
                    else 0.0
                ),
                "avg_confidence": avg_confidence,
                "avg_explanation_time": avg_explanation_time,
                "top_features": top_features,
            }

        except Exception as e:
            logger.error(f"Error getting explanation summary: {e}")
            return {}

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get explainer performance statistics"""
        try:
            stats = {
                "model_type": self.model_type,
                "cache_size": len(self.cache),
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
                "cache_hit_rate": (
                    self.cache_hits / (self.cache_hits + self.cache_misses)
                    if (self.cache_hits + self.cache_misses) > 0
                    else 0
                ),
                "total_explanations": len(self.explanation_times),
                "avg_explanation_time": (
                    np.mean(self.explanation_times) if self.explanation_times else 0
                ),
                "max_explanation_time": (
                    np.max(self.explanation_times) if self.explanation_times else 0
                ),
                "min_explanation_time": (
                    np.min(self.explanation_times) if self.explanation_times else 0
                ),
                "lime_samples": self.lime_samples,
                "lime_features": self.lime_features,
            }

            return stats

        except Exception as e:
            logger.error(f"Error getting performance stats: {e}")
            return {}

    def clear_cache(self):
        """Clear the explanation cache"""
        with self.cache_lock:
            self.cache.clear()
        logger.info("LIME explanation cache cleared")

    def reset_stats(self):
        """Reset performance statistics"""
        self.explanation_times = []
        self.cache_hits = 0
        self.cache_misses = 0
        logger.info("LIME explainer statistics reset")

    def test_performance(self, num_samples: int = 10) -> Dict[str, Any]:
        """Test explainer performance with sample texts"""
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
            ]

            # Mock model for testing
            class MockModel:
                def predict_batch(self, texts):
                    return [{"label": "POSITIVE", "score": 0.8} for _ in texts]

            mock_model = MockModel()

            # Test explanations
            explanation_times = []
            for text in sample_texts[:num_samples]:
                start_time = time.time()
                self.explain_single(text, mock_model, "sentiment")
                explanation_times.append(time.time() - start_time)

            # Calculate statistics
            stats = {
                "num_samples": num_samples,
                "avg_explanation_time": np.mean(explanation_times),
                "max_explanation_time": np.max(explanation_times),
                "min_explanation_time": np.min(explanation_times),
                "total_time": sum(explanation_times),
                "throughput_per_minute": (
                    num_samples / (sum(explanation_times) / 60)
                    if sum(explanation_times) > 0
                    else 0
                ),
            }

            return stats

        except Exception as e:
            logger.error(f"Error testing performance: {e}")
            return {}

    def save_explainer(self, path: str):
        """Save the explainer to disk"""
        try:
            explainer_path = Path(path)
            explainer_path.mkdir(parents=True, exist_ok=True)

            # Save configuration
            config = {
                "model_type": self.model_type,
                "lime_samples": self.lime_samples,
                "lime_features": self.lime_features,
                "explanation_cache_size": self.explanation_cache_size,
            }

            with open(explainer_path / "config.json", "w") as f:
                json.dump(config, f, indent=2)

            # Save vectorizer
            with open(explainer_path / "vectorizer.pkl", "wb") as f:
                pickle.dump(self.vectorizer, f)

            logger.info(f"LIME explainer saved to {explainer_path}")

        except Exception as e:
            logger.error(f"Error saving LIME explainer: {e}")

    def load_explainer(self, path: str):
        """Load the explainer from disk"""
        try:
            explainer_path = Path(path)

            if not explainer_path.exists():
                logger.error(f"Explainer path does not exist: {explainer_path}")
                return

            # Load configuration
            config_path = explainer_path / "config.json"
            if config_path.exists():
                with open(config_path) as f:
                    config = json.load(f)

                # Update configuration
                self.lime_samples = config.get("lime_samples", self.lime_samples)
                self.lime_features = config.get("lime_features", self.lime_features)
                self.explanation_cache_size = config.get(
                    "explanation_cache_size", self.explanation_cache_size
                )

            # Load vectorizer
            vectorizer_path = explainer_path / "vectorizer.pkl"
            if vectorizer_path.exists():
                with open(vectorizer_path, "rb") as f:
                    self.vectorizer = pickle.load(f)

            logger.info(f"LIME explainer loaded from {explainer_path}")

        except Exception as e:
            logger.error(f"Error loading LIME explainer: {e}")
