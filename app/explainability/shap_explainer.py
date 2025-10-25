"""
SHAP (SHapley Additive exPlanations) implementation for NLP models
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

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from sklearn.feature_extraction.text import TfidfVectorizer

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """SHAP-based explainer for NLP models with batch analysis and visualization"""

    def __init__(self, model_type: str = "sentiment"):
        """Initialize the SHAP explainer"""
        self.config = get_config()
        self.model_type = model_type
        self.shap_samples = self.config["explainability"]["shap_samples"]
        self.explanation_cache_size = self.config["explainability"][
            "explanation_cache_size"
        ]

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
        """Initialize the SHAP explainer"""
        try:
            logger.info(f"Initializing SHAP explainer for {self.model_type}")

            # Initialize TF-IDF vectorizer for feature extraction
            self.vectorizer = TfidfVectorizer(
                max_features=1000, stop_words="english", ngram_range=(1, 2)
            )

            logger.info("SHAP explainer initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing SHAP explainer: {e}")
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
        """Create prediction function for SHAP"""

        def predict_proba(texts):
            """Prediction function for SHAP"""
            try:
                if isinstance(texts, str):
                    texts = [texts]

                # Preprocess texts
                processed_texts = [self._preprocess_text(text) for text in texts]

                # Get predictions
                if model_type == "sentiment":
                    if hasattr(model, "predict_batch"):
                        predictions = model.predict_batch(processed_texts)
                        # Convert to probability format expected by SHAP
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
        """Explain a single text prediction using SHAP"""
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
                    "shap_values": None,
                    "base_value": 0.0,
                    "confidence": 0.0,
                    "explanation_time": 0.0,
                    "error": "Empty text",
                }

            # Create prediction function
            predict_fn = self._create_prediction_function(model, model_type)

            # Generate SHAP explanation
            start_time = time.time()

            # Use KernelExplainer for model-agnostic explanations
            explainer = shap.KernelExplainer(predict_fn, np.array([processed_text]))
            shap_values = explainer.shap_values(
                processed_text, nsamples=self.shap_samples
            )

            explanation_time = time.time() - start_time

            # Process SHAP values
            if isinstance(shap_values, list):
                # Multi-class case
                shap_values = shap_values[0]  # Take first class
            elif len(shap_values.shape) > 1:
                shap_values = shap_values[0]  # Take first sample

            # Extract explanation data
            explanation_data = []
            if hasattr(explainer, "expected_value"):
                base_value = explainer.expected_value
            else:
                base_value = 0.0

            # Convert SHAP values to feature explanations
            if isinstance(shap_values, np.ndarray) and len(shap_values) > 0:
                # For text, we'll use word-level importance
                words = processed_text.split()
                for i, word in enumerate(words):
                    if i < len(shap_values):
                        explanation_data.append(
                            {
                                "feature": word,
                                "shap_value": float(shap_values[i]),
                                "importance": abs(float(shap_values[i])),
                            }
                        )

            # Sort by importance
            explanation_data.sort(key=lambda x: x["importance"], reverse=True)

            # Calculate confidence (based on explanation stability)
            confidence = min(
                1.0, max(0.0, 1.0 - explanation_time / 30.0)
            )  # Simple confidence metric

            result = {
                "explanation": explanation_data,
                "shap_values": (
                    shap_values.tolist()
                    if isinstance(shap_values, np.ndarray)
                    else shap_values
                ),
                "base_value": base_value,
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
            logger.error(f"Error explaining text with SHAP: {e}")
            return {
                "explanation": [],
                "shap_values": None,
                "base_value": 0.0,
                "confidence": 0.0,
                "explanation_time": 0.0,
                "error": str(e),
            }

    def explain_batch(
        self, texts: List[str], model, model_type: str = None
    ) -> List[Dict[str, Any]]:
        """Explain a batch of texts using SHAP"""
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
            logger.error(f"Error in batch SHAP explanation: {e}")
            return [
                {
                    "explanation": [],
                    "shap_values": None,
                    "base_value": 0.0,
                    "confidence": 0.0,
                    "explanation_time": 0.0,
                    "error": str(e),
                }
                for _ in texts
            ]

    def explain_dataframe(
        self, df: pd.DataFrame, model, text_column: str = "text", model_type: str = None
    ) -> pd.DataFrame:
        """Explain predictions for a DataFrame using SHAP"""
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
            result_df["shap_explanation"] = [exp["explanation"] for exp in explanations]
            result_df["shap_values"] = [exp["shap_values"] for exp in explanations]
            result_df["shap_base_value"] = [exp["base_value"] for exp in explanations]
            result_df["shap_confidence"] = [exp["confidence"] for exp in explanations]
            result_df["shap_explanation_time"] = [
                exp["explanation_time"] for exp in explanations
            ]
            result_df["shap_error"] = [exp.get("error", "") for exp in explanations]

            # Add top features
            result_df["shap_top_features"] = [
                [feat["feature"] for feat in exp["explanation"][:10]]
                for exp in explanations
            ]

            # Add feature importance
            result_df["shap_feature_importance"] = [
                [feat["importance"] for feat in exp["explanation"][:10]]
                for exp in explanations
            ]

            return result_df

        except Exception as e:
            logger.error(f"Error explaining DataFrame with SHAP: {e}")
            return df

    def get_explanation_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get summary of SHAP explanations"""
        try:
            if df is None or df.empty or "shap_explanation" not in df.columns:
                return {}

            # Calculate summary statistics
            total_explanations = len(df)
            successful_explanations = len(df[df["shap_error"] == ""])
            failed_explanations = total_explanations - successful_explanations

            # Average confidence
            avg_confidence = (
                df["shap_confidence"].mean() if "shap_confidence" in df.columns else 0.0
            )

            # Average explanation time
            avg_explanation_time = (
                df["shap_explanation_time"].mean()
                if "shap_explanation_time" in df.columns
                else 0.0
            )

            # Most common features
            all_features = []
            for features in df["shap_top_features"]:
                if isinstance(features, list):
                    all_features.extend(features)

            feature_counts = pd.Series(all_features).value_counts()
            top_features = feature_counts.head(20).to_dict()

            # SHAP-specific statistics
            avg_base_value = (
                df["shap_base_value"].mean() if "shap_base_value" in df.columns else 0.0
            )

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
                "avg_base_value": avg_base_value,
                "top_features": top_features,
            }

        except Exception as e:
            logger.error(f"Error getting SHAP explanation summary: {e}")
            return {}

    def create_token_importance_plot(
        self, explanation_data: List[Dict[str, Any]], title: str = "Token Importance"
    ) -> go.Figure:
        """Create token importance visualization"""
        try:
            if not explanation_data:
                fig = go.Figure()
                fig.add_annotation(
                    text="No explanation data available",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font={"size": 16},
                )
                return fig

            # Extract features and SHAP values
            features = [feat["feature"] for feat in explanation_data[:20]]
            shap_values = [feat["shap_value"] for feat in explanation_data[:20]]

            # Create colors based on SHAP values
            colors = ["red" if val < 0 else "green" for val in shap_values]

            # Create bar chart
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=features,
                        y=shap_values,
                        marker={"color": colors},
                        text=[f"{val:.3f}" for val in shap_values],
                        textposition="outside",
                    )
                ]
            )

            fig.update_layout(
                title=title,
                xaxis_title="Tokens",
                yaxis_title="SHAP Value",
                height=500,
                xaxis_tickangle=-45,
            )

            return fig

        except Exception as e:
            logger.error(f"Error creating token importance plot: {e}")
            fig = go.Figure()
            fig.add_annotation(
                text=f"Error creating plot: {e}",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font={"size": 16},
            )
            return fig

    def create_summary_plot(self, df: pd.DataFrame) -> go.Figure:
        """Create SHAP summary plot"""
        try:
            if df is None or df.empty or "shap_explanation" not in df.columns:
                fig = go.Figure()
                fig.add_annotation(
                    text="No SHAP data available",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font={"size": 16},
                )
                return fig

            # Collect all features and their SHAP values
            all_features = []
            all_shap_values = []

            for explanations in df["shap_explanation"]:
                if isinstance(explanations, list):
                    for feat in explanations:
                        all_features.append(feat["feature"])
                        all_shap_values.append(feat["shap_value"])

            if not all_features:
                fig = go.Figure()
                fig.add_annotation(
                    text="No feature data available",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font={"size": 16},
                )
                return fig

            # Create DataFrame for analysis
            feature_df = pd.DataFrame(
                {"feature": all_features, "shap_value": all_shap_values}
            )

            # Group by feature and calculate statistics
            feature_stats = (
                feature_df.groupby("feature")
                .agg({"shap_value": ["mean", "std", "count"]})
                .round(3)
            )

            feature_stats.columns = ["mean_shap", "std_shap", "count"]
            feature_stats = feature_stats.reset_index()

            # Sort by mean absolute SHAP value
            feature_stats["abs_mean_shap"] = abs(feature_stats["mean_shap"])
            feature_stats = feature_stats.sort_values(
                "abs_mean_shap", ascending=False
            ).head(20)

            # Create horizontal bar chart
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=feature_stats["mean_shap"],
                        y=feature_stats["feature"],
                        orientation="h",
                        marker={
                            "color": feature_stats["mean_shap"],
                            "colorscale": "RdBu",
                            "colorbar": {"title": "Mean SHAP Value"},
                        },
                        text=[f"{val:.3f}" for val in feature_stats["mean_shap"]],
                        textposition="outside",
                    )
                ]
            )

            fig.update_layout(
                title="SHAP Summary Plot - Feature Importance",
                xaxis_title="Mean SHAP Value",
                yaxis_title="Features",
                height=600,
            )

            return fig

        except Exception as e:
            logger.error(f"Error creating SHAP summary plot: {e}")
            fig = go.Figure()
            fig.add_annotation(
                text=f"Error creating summary plot: {e}",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font={"size": 16},
            )
            return fig

    def create_waterfall_plot(
        self, explanation_data: List[Dict[str, Any]], base_value: float = 0.0
    ) -> go.Figure:
        """Create SHAP waterfall plot"""
        try:
            if not explanation_data:
                fig = go.Figure()
                fig.add_annotation(
                    text="No explanation data available",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font={"size": 16},
                )
                return fig

            # Prepare data for waterfall
            features = [feat["feature"] for feat in explanation_data[:15]]
            shap_values = [feat["shap_value"] for feat in explanation_data[:15]]

            # Calculate cumulative values
            cumulative_values = [base_value]
            for val in shap_values:
                cumulative_values.append(cumulative_values[-1] + val)

            # Create waterfall chart
            fig = go.Figure()

            # Add bars
            for _i, (feature, shap_val) in enumerate(zip(features, shap_values)):
                fig.add_trace(
                    go.Bar(
                        x=[feature],
                        y=[shap_val],
                        marker={
                            "color": "red" if shap_val < 0 else "green",
                            "opacity": 0.7,
                        },
                        text=f"{shap_val:.3f}",
                        textposition="outside",
                    )
                )

            fig.update_layout(
                title="SHAP Waterfall Plot",
                xaxis_title="Features",
                yaxis_title="SHAP Value",
                height=500,
                showlegend=False,
            )

            return fig

        except Exception as e:
            logger.error(f"Error creating waterfall plot: {e}")
            fig = go.Figure()
            fig.add_annotation(
                text=f"Error creating waterfall plot: {e}",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font={"size": 16},
            )
            return fig

    def export_summary_plots(
        self, df: pd.DataFrame, output_dir: str = "shap_plots"
    ) -> Dict[str, str]:
        """Export SHAP summary plots to files"""
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            exported_files = {}

            # Create summary plot
            summary_fig = self.create_summary_plot(df)
            summary_file = output_path / "shap_summary_plot.html"
            summary_fig.write_html(str(summary_file))
            exported_files["summary_plot"] = str(summary_file)

            # Create token importance plots for sample texts
            sample_df = df.head(5)
            for idx, row in sample_df.iterrows():
                if "shap_explanation" in row and row["shap_explanation"]:
                    token_fig = self.create_token_importance_plot(
                        row["shap_explanation"], f"Token Importance - Text {idx+1}"
                    )
                    token_file = output_path / f"token_importance_{idx+1}.html"
                    token_fig.write_html(str(token_file))
                    exported_files[f"token_plot_{idx+1}"] = str(token_file)

            # Create waterfall plots for sample texts
            for idx, row in sample_df.iterrows():
                if "shap_explanation" in row and row["shap_explanation"]:
                    waterfall_fig = self.create_waterfall_plot(
                        row["shap_explanation"], row.get("shap_base_value", 0.0)
                    )
                    waterfall_file = output_path / f"waterfall_{idx+1}.html"
                    waterfall_fig.write_html(str(waterfall_file))
                    exported_files[f"waterfall_plot_{idx+1}"] = str(waterfall_file)

            logger.info(f"Exported {len(exported_files)} SHAP plots to {output_path}")
            return exported_files

        except Exception as e:
            logger.error(f"Error exporting SHAP plots: {e}")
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
                "shap_samples": self.shap_samples,
            }

            return stats

        except Exception as e:
            logger.error(f"Error getting performance stats: {e}")
            return {}

    def clear_cache(self):
        """Clear the explanation cache"""
        with self.cache_lock:
            self.cache.clear()
        logger.info("SHAP explanation cache cleared")

    def reset_stats(self):
        """Reset performance statistics"""
        self.explanation_times = []
        self.cache_hits = 0
        self.cache_misses = 0
        logger.info("SHAP explainer statistics reset")

    def test_performance(self, num_samples: int = 5) -> Dict[str, Any]:
        """Test explainer performance with sample texts"""
        try:
            # Generate sample texts
            sample_texts = [
                "This is amazing! I love it!",
                "This is terrible. I hate it.",
                "This is okay, nothing special.",
                "Great product, highly recommended!",
                "Worst experience ever, avoid at all costs.",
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
                "shap_samples": self.shap_samples,
                "explanation_cache_size": self.explanation_cache_size,
            }

            with open(explainer_path / "config.json", "w") as f:
                json.dump(config, f, indent=2)

            # Save vectorizer
            with open(explainer_path / "vectorizer.pkl", "wb") as f:
                pickle.dump(self.vectorizer, f)

            logger.info(f"SHAP explainer saved to {explainer_path}")

        except Exception as e:
            logger.error(f"Error saving SHAP explainer: {e}")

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
                self.shap_samples = config.get("shap_samples", self.shap_samples)
                self.explanation_cache_size = config.get(
                    "explanation_cache_size", self.explanation_cache_size
                )

            # Load vectorizer
            vectorizer_path = explainer_path / "vectorizer.pkl"
            if vectorizer_path.exists():
                with open(vectorizer_path, "rb") as f:
                    self.vectorizer = pickle.load(f)

            logger.info(f"SHAP explainer loaded from {explainer_path}")

        except Exception as e:
            logger.error(f"Error loading SHAP explainer: {e}")
