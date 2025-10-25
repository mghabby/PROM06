"""
Model Evaluation Scripts for Performance Assessment and Statistical Analysis
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Model Evaluation System for Performance Assessment
    """

    def __init__(self):
        self.config = get_config()
        self.evaluation_results = {}

    def calculate_basic_metrics(
        self, y_true: List[int], y_pred: List[int], average: str = "macro"
    ) -> Dict[str, float]:
        """
        Calculate basic performance metrics

        Args:
            y_true: True labels
            y_pred: Predicted labels
            average: Averaging method for multi-class

        Returns:
            Dictionary of metrics
        """
        try:
            metrics = {
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(
                    y_true, y_pred, average=average, zero_division=0
                ),
                "recall": recall_score(
                    y_true, y_pred, average=average, zero_division=0
                ),
                "f1_score": f1_score(y_true, y_pred, average=average, zero_division=0),
                "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
                "weighted_f1": f1_score(
                    y_true, y_pred, average="weighted", zero_division=0
                ),
            }

            # Add per-class metrics for multi-class
            if len(set(y_true)) > 2:
                precision_per_class = precision_score(
                    y_true, y_pred, average=None, zero_division=0
                )
                recall_per_class = recall_score(
                    y_true, y_pred, average=None, zero_division=0
                )
                f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

                metrics["precision_per_class"] = precision_per_class.tolist()
                metrics["recall_per_class"] = recall_per_class.tolist()
                metrics["f1_per_class"] = f1_per_class.tolist()

            return metrics

        except Exception as e:
            logger.error(f"Error calculating basic metrics: {e}")
            return {}

    def bootstrap_confidence_intervals(
        self,
        y_true: List[int],
        y_pred: List[int],
        metric_func,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
    ) -> Dict[str, float]:
        """
        Calculate bootstrap confidence intervals for a metric

        Args:
            y_true: True labels
            y_pred: Predicted labels
            metric_func: Function to calculate metric
            n_bootstrap: Number of bootstrap samples
            confidence_level: Confidence level (e.g., 0.95 for 95%)

        Returns:
            Dictionary with confidence interval bounds
        """
        try:
            n_samples = len(y_true)
            bootstrap_scores = []

            # Generate bootstrap samples
            for _ in range(n_bootstrap):
                # Sample with replacement
                indices = np.random.choice(n_samples, size=n_samples, replace=True)
                y_true_boot = [y_true[i] for i in indices]
                y_pred_boot = [y_pred[i] for i in indices]

                # Calculate metric for bootstrap sample
                score = metric_func(y_true_boot, y_pred_boot)
                bootstrap_scores.append(score)

            # Calculate confidence interval
            alpha = 1 - confidence_level
            lower_percentile = (alpha / 2) * 100
            upper_percentile = (1 - alpha / 2) * 100

            ci_lower = np.percentile(bootstrap_scores, lower_percentile)
            ci_upper = np.percentile(bootstrap_scores, upper_percentile)

            return {
                "mean": np.mean(bootstrap_scores),
                "std": np.std(bootstrap_scores),
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "confidence_level": confidence_level,
                "n_bootstrap": n_bootstrap,
            }

        except Exception as e:
            logger.error(f"Error calculating bootstrap confidence intervals: {e}")
            return {}

    def mcnemar_test(
        self, y_true: List[int], y_pred1: List[int], y_pred2: List[int]
    ) -> Dict[str, Any]:
        """
        Perform McNemar's test for comparing two classifiers

        Args:
            y_true: True labels
            y_pred1: Predictions from first classifier
            y_pred2: Predictions from second classifier

        Returns:
            Dictionary with test results
        """
        try:
            # Create contingency table
            # Both correct, First correct, Second correct, Both wrong
            both_correct = sum(
                1
                for i in range(len(y_true))
                if y_pred1[i] == y_true[i] and y_pred2[i] == y_true[i]
            )
            first_correct = sum(
                1
                for i in range(len(y_true))
                if y_pred1[i] == y_true[i] and y_pred2[i] != y_true[i]
            )
            second_correct = sum(
                1
                for i in range(len(y_true))
                if y_pred1[i] != y_true[i] and y_pred2[i] == y_true[i]
            )
            both_wrong = sum(
                1
                for i in range(len(y_true))
                if y_pred1[i] != y_true[i] and y_pred2[i] != y_true[i]
            )

            # Create contingency table
            contingency_table = np.array(
                [[both_correct, first_correct], [second_correct, both_wrong]]
            )

            # Perform McNemar's test
            # Corrected McNemar's test statistic
            b = first_correct
            c = second_correct

            if b + c == 0:
                chi2_stat = 0
                p_value = 1.0
            else:
                chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
                p_value = 1 - stats.chi2.cdf(chi2_stat, df=1)

            # Calculate effect size (Cohen's g)
            n = b + c
            if n > 0:
                cohens_g = abs(b - c) / n
            else:
                cohens_g = 0

            return {
                "contingency_table": contingency_table.tolist(),
                "chi2_statistic": chi2_stat,
                "p_value": p_value,
                "significant": p_value < 0.05,
                "cohens_g": cohens_g,
                "effect_size": (
                    "small"
                    if cohens_g < 0.2
                    else "medium" if cohens_g < 0.5 else "large"
                ),
                "n_disagreements": b + c,
                "first_correct": b,
                "second_correct": c,
            }

        except Exception as e:
            logger.error(f"Error performing McNemar's test: {e}")
            return {}

    def cross_validation_evaluation(
        self, X: List[str], y: List[int], model_func, cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        Perform cross-validation evaluation

        Args:
            X: Input features (text data)
            y: True labels
            model_func: Function that returns model predictions
            cv_folds: Number of cross-validation folds

        Returns:
            Dictionary with CV results
        """
        try:
            # Convert to numpy arrays
            X = np.array(X)
            y = np.array(y)

            # Stratified K-Fold
            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

            cv_scores = {"accuracy": [], "precision": [], "recall": [], "f1_score": []}

            fold_results = []

            for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
                _X_train, X_test = X[train_idx], X[test_idx]
                _y_train, y_test = y[train_idx], y[test_idx]

                # Get predictions from model function
                y_pred = model_func(X_test)

                # Calculate metrics for this fold
                fold_metrics = self.calculate_basic_metrics(y_test.tolist(), y_pred)

                for metric in cv_scores.keys():
                    if metric in fold_metrics:
                        cv_scores[metric].append(fold_metrics[metric])

                fold_results.append(
                    {
                        "fold": fold + 1,
                        "test_size": len(test_idx),
                        "metrics": fold_metrics,
                    }
                )

            # Calculate summary statistics
            summary = {}
            for metric, scores in cv_scores.items():
                if scores:
                    summary[metric] = {
                        "mean": np.mean(scores),
                        "std": np.std(scores),
                        "min": np.min(scores),
                        "max": np.max(scores),
                        "scores": scores,
                    }

            return {
                "summary": summary,
                "fold_results": fold_results,
                "cv_folds": cv_folds,
                "total_samples": len(X),
            }

        except Exception as e:
            logger.error(f"Error performing cross-validation: {e}")
            return {}

    def performance_benchmarking(
        self, y_true: List[int], y_pred: List[int], baseline_pred: List[int] = None
    ) -> Dict[str, Any]:
        """
        Performance benchmarking against baselines

        Args:
            y_true: True labels
            y_pred: Model predictions
            baseline_pred: Baseline predictions (optional)

        Returns:
            Dictionary with benchmarking results
        """
        try:
            # Calculate model metrics
            model_metrics = self.calculate_basic_metrics(y_true, y_pred)

            # Calculate baseline metrics if provided
            baseline_metrics = {}
            if baseline_pred:
                baseline_metrics = self.calculate_basic_metrics(y_true, baseline_pred)

            # Calculate random baseline (majority class)
            majority_class = max(set(y_true), key=y_true.count)
            random_pred = [majority_class] * len(y_true)
            random_metrics = self.calculate_basic_metrics(y_true, random_pred)

            # Calculate improvement over baselines
            improvements = {}
            if baseline_metrics:
                for metric in ["accuracy", "precision", "recall", "f1_score"]:
                    if metric in model_metrics and metric in baseline_metrics:
                        improvement = model_metrics[metric] - baseline_metrics[metric]
                        relative_improvement = (
                            improvement / baseline_metrics[metric]
                        ) * 100
                        improvements[f"{metric}_vs_baseline"] = {
                            "absolute": improvement,
                            "relative": relative_improvement,
                        }

            # Calculate improvement over random baseline
            for metric in ["accuracy", "precision", "recall", "f1_score"]:
                if metric in model_metrics and metric in random_metrics:
                    improvement = model_metrics[metric] - random_metrics[metric]
                    relative_improvement = (improvement / random_metrics[metric]) * 100
                    improvements[f"{metric}_vs_random"] = {
                        "absolute": improvement,
                        "relative": relative_improvement,
                    }

            return {
                "model_metrics": model_metrics,
                "baseline_metrics": baseline_metrics,
                "random_metrics": random_metrics,
                "improvements": improvements,
                "sample_size": len(y_true),
                "class_distribution": self._get_class_distribution(y_true),
            }

        except Exception as e:
            logger.error(f"Error performing performance benchmarking: {e}")
            return {}

    def _get_class_distribution(self, y_true: List[int]) -> Dict[str, int]:
        """Get class distribution"""
        from collections import Counter

        return dict(Counter(y_true))

    def comprehensive_evaluation(
        self,
        y_true: List[int],
        y_pred: List[int],
        y_pred_baseline: List[int] = None,
        model_name: str = "Model",
    ) -> Dict[str, Any]:
        """
        Perform comprehensive evaluation

        Args:
            y_true: True labels
            y_pred: Model predictions
            y_pred_baseline: Baseline predictions (optional)
            model_name: Name of the model

        Returns:
            Dictionary with comprehensive evaluation results
        """
        try:
            results = {
                "model_name": model_name,
                "evaluation_date": datetime.now().isoformat(),
                "sample_size": len(y_true),
                "class_distribution": self._get_class_distribution(y_true),
            }

            # Basic metrics
            results["basic_metrics"] = self.calculate_basic_metrics(y_true, y_pred)

            # Bootstrap confidence intervals for key metrics
            bootstrap_results = {}
            for metric_name, metric_func in [
                ("accuracy", lambda y_true, y_pred: accuracy_score(y_true, y_pred)),
                (
                    "f1_score",
                    lambda y_true, y_pred: f1_score(
                        y_true, y_pred, average="macro", zero_division=0
                    ),
                ),
            ]:
                bootstrap_results[metric_name] = self.bootstrap_confidence_intervals(
                    y_true, y_pred, metric_func
                )

            results["bootstrap_ci"] = bootstrap_results

            # McNemar's test if baseline provided
            if y_pred_baseline:
                results["mcnemar_test"] = self.mcnemar_test(
                    y_true, y_pred, y_pred_baseline
                )

            # Performance benchmarking
            results["benchmarking"] = self.performance_benchmarking(
                y_true, y_pred, y_pred_baseline
            )

            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            results["confusion_matrix"] = {
                "matrix": cm.tolist(),
                "labels": sorted(set(y_true)),
            }

            # Classification report
            results["classification_report"] = classification_report(
                y_true, y_pred, output_dict=True, zero_division=0
            )

            return results

        except Exception as e:
            logger.error(f"Error performing comprehensive evaluation: {e}")
            return {}


def create_evaluation_interface():
    """Create evaluation interface for Streamlit"""

    st.header("📊 Model Evaluation & Performance Assessment")

    # Initialize evaluator
    if "model_evaluator" not in st.session_state:
        st.session_state.model_evaluator = ModelEvaluator()

    evaluator = st.session_state.model_evaluator

    # Create tabs for different evaluation aspects
    tabs = st.tabs(
        [
            "📈 Basic Metrics",
            "🎯 Bootstrap CI",
            "⚖️ McNemar's Test",
            "🏆 Performance Benchmarking",
            "📊 Comprehensive Evaluation",
        ]
    )

    with tabs[0]:
        create_basic_metrics_tab(evaluator)

    with tabs[1]:
        create_bootstrap_ci_tab(evaluator)

    with tabs[2]:
        create_mcnemar_test_tab(evaluator)

    with tabs[3]:
        create_benchmarking_tab(evaluator)

    with tabs[4]:
        create_comprehensive_evaluation_tab(evaluator)


def create_basic_metrics_tab(evaluator):
    """Create basic metrics evaluation tab"""

    st.subheader("📈 Basic Performance Metrics")

    st.markdown(
        """
    **Basic Metrics Calculation:**
    - **Accuracy:** Overall correctness
    - **Precision:** True positives / (True positives + False positives)
    - **Recall:** True positives / (True positives + False negatives)
    - **F1 Score:** Harmonic mean of precision and recall
    - **Macro-F1:** Average F1 across all classes
    - **Micro-F1:** Global F1 considering all classes
    - **Weighted-F1:** F1 weighted by class frequency
    """
    )

    # Sample data for demonstration
    st.markdown("### Sample Evaluation")

    # Generate sample data
    np.random.seed(42)
    n_samples = 1000

    # True labels
    y_true = np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.4, 0.3])

    # Model predictions (with some noise)
    y_pred = y_true.copy()
    noise_indices = np.random.choice(
        n_samples, size=int(0.15 * n_samples), replace=False
    )
    y_pred[noise_indices] = np.random.choice([0, 1, 2], len(noise_indices))

    # Calculate metrics
    metrics = evaluator.calculate_basic_metrics(y_true.tolist(), y_pred.tolist())

    if metrics:
        st.markdown("#### Performance Metrics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.3f}")

        with col2:
            st.metric("Precision", f"{metrics['precision']:.3f}")

        with col3:
            st.metric("Recall", f"{metrics['recall']:.3f}")

        with col4:
            st.metric("F1 Score", f"{metrics['f1_score']:.3f}")

        # Additional metrics
        st.markdown("#### Additional Metrics")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Macro-F1", f"{metrics['macro_f1']:.3f}")

        with col2:
            st.metric("Micro-F1", f"{metrics['micro_f1']:.3f}")

        with col3:
            st.metric("Weighted-F1", f"{metrics['weighted_f1']:.3f}")

        # Per-class metrics
        if "precision_per_class" in metrics:
            st.markdown("#### Per-Class Metrics")

            class_data = []
            for i, (prec, rec, f1) in enumerate(
                zip(
                    metrics["precision_per_class"],
                    metrics["recall_per_class"],
                    metrics["f1_per_class"],
                )
            ):
                class_data.append(
                    {
                        "Class": f"Class {i}",
                        "Precision": f"{prec:.3f}",
                        "Recall": f"{rec:.3f}",
                        "F1 Score": f"{f1:.3f}",
                    }
                )

            df_classes = pd.DataFrame(class_data)
            st.dataframe(df_classes, use_container_width=True)

        # Confusion Matrix
        st.markdown("#### Confusion Matrix")

        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(y_true, y_pred)

        fig = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            title="Confusion Matrix",
            labels={"x": "Predicted", "y": "Actual"},
        )
        st.plotly_chart(fig, use_container_width=True)

        # Classification Report
        st.markdown("#### Classification Report")

        from sklearn.metrics import classification_report

        report = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )

        # Convert to DataFrame for better display
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, use_container_width=True)


def create_bootstrap_ci_tab(evaluator):
    """Create bootstrap confidence intervals tab"""

    st.subheader("🎯 Bootstrap Confidence Intervals")

    st.markdown(
        """
    **Bootstrap Confidence Intervals:**
    Bootstrap confidence intervals provide uncertainty estimates for performance metrics
    by resampling the data with replacement and calculating the metric multiple times.

    **Parameters:**
    - **Bootstrap Samples:** Number of bootstrap samples (default: 1000)
    - **Confidence Level:** Confidence level for intervals (default: 95%)
    """
    )

    # Sample data for demonstration
    st.markdown("### Sample Bootstrap Analysis")

    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    y_true = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    y_pred = y_true.copy()
    noise_indices = np.random.choice(
        n_samples, size=int(0.15 * n_samples), replace=False
    )
    y_pred[noise_indices] = 1 - y_pred[noise_indices]

    # Bootstrap parameters
    col1, col2 = st.columns(2)

    with col1:
        n_bootstrap = st.slider("Bootstrap Samples", 100, 2000, 1000)

    with col2:
        confidence_level = st.slider("Confidence Level", 0.8, 0.99, 0.95)

    # Calculate bootstrap confidence intervals
    from sklearn.metrics import accuracy_score, f1_score

    # Accuracy CI
    accuracy_ci = evaluator.bootstrap_confidence_intervals(
        y_true.tolist(), y_pred.tolist(), accuracy_score, n_bootstrap, confidence_level
    )

    # F1 Score CI
    f1_ci = evaluator.bootstrap_confidence_intervals(
        y_true.tolist(),
        y_pred.tolist(),
        lambda y_true, y_pred: f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        n_bootstrap,
        confidence_level,
    )

    if accuracy_ci and f1_ci:
        st.markdown("#### Bootstrap Confidence Intervals")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Accuracy**")
            st.metric("Mean", f"{accuracy_ci['mean']:.3f}")
            st.metric("Std", f"{accuracy_ci['std']:.3f}")
            st.metric("CI Lower", f"{accuracy_ci['ci_lower']:.3f}")
            st.metric("CI Upper", f"{accuracy_ci['ci_upper']:.3f}")

        with col2:
            st.markdown("**F1 Score**")
            st.metric("Mean", f"{f1_ci['mean']:.3f}")
            st.metric("Std", f"{f1_ci['std']:.3f}")
            st.metric("CI Lower", f"{f1_ci['ci_lower']:.3f}")
            st.metric("CI Upper", f"{f1_ci['ci_upper']:.3f}")

        # Visualization
        st.markdown("#### Confidence Interval Visualization")

        metrics_data = [
            {
                "Metric": "Accuracy",
                "Mean": accuracy_ci["mean"],
                "CI_Lower": accuracy_ci["ci_lower"],
                "CI_Upper": accuracy_ci["ci_upper"],
            },
            {
                "Metric": "F1 Score",
                "Mean": f1_ci["mean"],
                "CI_Lower": f1_ci["ci_lower"],
                "CI_Upper": f1_ci["ci_upper"],
            },
        ]

        df_metrics = pd.DataFrame(metrics_data)

        fig = go.Figure()

        for _, row in df_metrics.iterrows():
            fig.add_trace(
                go.Scatter(
                    x=[row["Metric"], row["Metric"]],
                    y=[row["CI_Lower"], row["CI_Upper"]],
                    mode="lines",
                    name=f"{row['Metric']} CI",
                    line={"width": 4},
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=[row["Metric"]],
                    y=[row["Mean"]],
                    mode="markers",
                    name=f"{row['Metric']} Mean",
                    marker={"size": 10, "color": "red"},
                )
            )

        fig.update_layout(
            title="Bootstrap Confidence Intervals",
            xaxis_title="Metrics",
            yaxis_title="Score",
            height=400,
        )

        st.plotly_chart(fig, use_container_width=True)

        # Bootstrap distribution
        st.markdown("#### Bootstrap Distribution")

        # Generate bootstrap samples for visualization
        bootstrap_scores = []
        for _ in range(n_bootstrap):
            indices = np.random.choice(len(y_true), size=len(y_true), replace=True)
            y_true_boot = [y_true[i] for i in indices]
            y_pred_boot = [y_pred[i] for i in indices]
            score = accuracy_score(y_true_boot, y_pred_boot)
            bootstrap_scores.append(score)

        fig = px.histogram(
            x=bootstrap_scores,
            nbins=50,
            title="Bootstrap Distribution of Accuracy",
            labels={"x": "Accuracy", "y": "Frequency"},
        )

        # Add confidence interval lines
        fig.add_vline(x=accuracy_ci["ci_lower"], line_dash="dash", line_color="red")
        fig.add_vline(x=accuracy_ci["ci_upper"], line_dash="dash", line_color="red")
        fig.add_vline(x=accuracy_ci["mean"], line_dash="solid", line_color="green")

        st.plotly_chart(fig, use_container_width=True)


def create_mcnemar_test_tab(evaluator):
    """Create McNemar's test tab"""

    st.subheader("⚖️ McNemar's Test")

    st.markdown(
        """
    **McNemar's Test:**
    McNemar's test is used to compare the performance of two classifiers on the same dataset.
    It's particularly useful for paired data where the same samples are classified by both models.

    **Test Statistic:**
    χ² = (|b - c| - 1)² / (b + c)

    Where:
    - b = samples classified correctly by model 1 but incorrectly by model 2
    - c = samples classified correctly by model 2 but incorrectly by model 1
    """
    )

    # Sample data for demonstration
    st.markdown("### Sample McNemar's Test")

    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    y_true = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])

    # Model 1 predictions
    y_pred1 = y_true.copy()
    noise_indices1 = np.random.choice(
        n_samples, size=int(0.15 * n_samples), replace=False
    )
    y_pred1[noise_indices1] = 1 - y_pred1[noise_indices1]

    # Model 2 predictions (slightly different)
    y_pred2 = y_true.copy()
    noise_indices2 = np.random.choice(
        n_samples, size=int(0.12 * n_samples), replace=False
    )
    y_pred2[noise_indices2] = 1 - y_pred2[noise_indices2]

    # Perform McNemar's test
    mcnemar_results = evaluator.mcnemar_test(
        y_true.tolist(), y_pred1.tolist(), y_pred2.tolist()
    )

    if mcnemar_results:
        st.markdown("#### McNemar's Test Results")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Chi² Statistic", f"{mcnemar_results['chi2_statistic']:.3f}")

        with col2:
            st.metric("P-value", f"{mcnemar_results['p_value']:.3f}")

        with col3:
            significance = (
                "Significant" if mcnemar_results["significant"] else "Not Significant"
            )
            st.metric("Significance", significance)

        with col4:
            st.metric("Cohen's g", f"{mcnemar_results['cohens_g']:.3f}")

        # Effect size interpretation
        st.markdown("#### Effect Size Interpretation")
        effect_size = mcnemar_results["effect_size"]
        if effect_size == "small":
            st.info("🔵 Small effect size")
        elif effect_size == "medium":
            st.warning("🟡 Medium effect size")
        else:
            st.error("🔴 Large effect size")

        # Contingency table
        st.markdown("#### Contingency Table")

        contingency_table = np.array(mcnemar_results["contingency_table"])

        fig = px.imshow(
            contingency_table,
            text_auto=True,
            aspect="auto",
            title="McNemar's Test Contingency Table",
            labels={"x": "Model 2", "y": "Model 1"},
        )

        # Add labels
        fig.update_layout(
            xaxis_title="Model 2: Correct | Incorrect",
            yaxis_title="Model 1: Correct | Incorrect",
        )

        st.plotly_chart(fig, use_container_width=True)

        # Interpretation
        st.markdown("#### Test Interpretation")

        if mcnemar_results["significant"]:
            if mcnemar_results["first_correct"] > mcnemar_results["second_correct"]:
                st.success("✅ Model 1 performs significantly better than Model 2")
            else:
                st.success("✅ Model 2 performs significantly better than Model 1")
        else:
            st.info("ℹ️ No significant difference between the two models")

        # Detailed results
        st.markdown("#### Detailed Results")

        results_data = [
            {
                "Metric": "Both Correct",
                "Count": contingency_table[0, 0],
                "Percentage": f"{(contingency_table[0, 0] / n_samples * 100):.1f}%",
            },
            {
                "Metric": "Model 1 Correct, Model 2 Incorrect",
                "Count": mcnemar_results["first_correct"],
                "Percentage": f"{(mcnemar_results['first_correct'] / n_samples * 100):.1f}%",
            },
            {
                "Metric": "Model 1 Incorrect, Model 2 Correct",
                "Count": mcnemar_results["second_correct"],
                "Percentage": f"{(mcnemar_results['second_correct'] / n_samples * 100):.1f}%",
            },
            {
                "Metric": "Both Incorrect",
                "Count": contingency_table[1, 1],
                "Percentage": f"{(contingency_table[1, 1] / n_samples * 100):.1f}%",
            },
        ]

        df_results = pd.DataFrame(results_data)
        st.dataframe(df_results, use_container_width=True)


def create_benchmarking_tab(evaluator):
    """Create performance benchmarking tab"""

    st.subheader("🏆 Performance Benchmarking")

    st.markdown(
        """
    **Performance Benchmarking:**
    Compare model performance against baselines and random classifiers.
    This helps understand the value added by the model over simple approaches.

    **Baselines:**
    - **Random Baseline:** Majority class classifier
    - **Custom Baseline:** User-provided baseline predictions
    - **Model Performance:** Current model predictions
    """
    )

    # Sample data for demonstration
    st.markdown("### Sample Performance Benchmarking")

    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    y_true = np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.4, 0.3])

    # Model predictions
    y_pred = y_true.copy()
    noise_indices = np.random.choice(
        n_samples, size=int(0.15 * n_samples), replace=False
    )
    y_pred[noise_indices] = np.random.choice([0, 1, 2], len(noise_indices))

    # Baseline predictions (worse performance)
    y_pred_baseline = y_true.copy()
    noise_indices_baseline = np.random.choice(
        n_samples, size=int(0.25 * n_samples), replace=False
    )
    y_pred_baseline[noise_indices_baseline] = np.random.choice(
        [0, 1, 2], len(noise_indices_baseline)
    )

    # Perform benchmarking
    benchmarking_results = evaluator.performance_benchmarking(
        y_true.tolist(), y_pred.tolist(), y_pred_baseline.tolist()
    )

    if benchmarking_results:
        st.markdown("#### Performance Comparison")

        # Model metrics
        model_metrics = benchmarking_results["model_metrics"]
        baseline_metrics = benchmarking_results["baseline_metrics"]
        random_metrics = benchmarking_results["random_metrics"]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Model Performance**")
            st.metric("Accuracy", f"{model_metrics['accuracy']:.3f}")
            st.metric("Precision", f"{model_metrics['precision']:.3f}")
            st.metric("Recall", f"{model_metrics['recall']:.3f}")
            st.metric("F1 Score", f"{model_metrics['f1_score']:.3f}")

        with col2:
            st.markdown("**Baseline Performance**")
            st.metric("Accuracy", f"{baseline_metrics['accuracy']:.3f}")
            st.metric("Precision", f"{baseline_metrics['precision']:.3f}")
            st.metric("Recall", f"{baseline_metrics['recall']:.3f}")
            st.metric("F1 Score", f"{baseline_metrics['f1_score']:.3f}")

        with col3:
            st.markdown("**Random Baseline**")
            st.metric("Accuracy", f"{random_metrics['accuracy']:.3f}")
            st.metric("Precision", f"{random_metrics['precision']:.3f}")
            st.metric("Recall", f"{random_metrics['recall']:.3f}")
            st.metric("F1 Score", f"{random_metrics['f1_score']:.3f}")

        # Improvements
        st.markdown("#### Performance Improvements")

        improvements = benchmarking_results["improvements"]

        improvement_data = []
        for metric, improvement in improvements.items():
            improvement_data.append(
                {
                    "Metric": metric.replace("_vs_", " vs ").replace("_", " ").title(),
                    "Absolute Improvement": f"{improvement['absolute']:.3f}",
                    "Relative Improvement": f"{improvement['relative']:.1f}%",
                }
            )

        df_improvements = pd.DataFrame(improvement_data)
        st.dataframe(df_improvements, use_container_width=True)

        # Visualization
        st.markdown("#### Performance Comparison Chart")

        metrics = ["accuracy", "precision", "recall", "f1_score"]
        model_scores = [model_metrics[m] for m in metrics]
        baseline_scores = [baseline_metrics[m] for m in metrics]
        random_scores = [random_metrics[m] for m in metrics]

        fig = go.Figure()

        fig.add_trace(
            go.Bar(name="Model", x=metrics, y=model_scores, marker_color="green")
        )

        fig.add_trace(
            go.Bar(name="Baseline", x=metrics, y=baseline_scores, marker_color="orange")
        )

        fig.add_trace(
            go.Bar(name="Random", x=metrics, y=random_scores, marker_color="red")
        )

        fig.update_layout(
            title="Performance Comparison",
            xaxis_title="Metrics",
            yaxis_title="Score",
            barmode="group",
            height=400,
        )

        st.plotly_chart(fig, use_container_width=True)

        # Class distribution
        st.markdown("#### Class Distribution")

        class_dist = benchmarking_results["class_distribution"]

        fig = px.pie(
            values=list(class_dist.values()),
            names=[f"Class {k}" for k in class_dist.keys()],
            title="Class Distribution in Dataset",
        )

        st.plotly_chart(fig, use_container_width=True)


def create_comprehensive_evaluation_tab(evaluator):
    """Create comprehensive evaluation tab"""

    st.subheader("📊 Comprehensive Evaluation")

    st.markdown(
        """
    **Comprehensive Evaluation:**
    Complete evaluation including all metrics, statistical tests, and benchmarking.
    This provides a holistic view of model performance and significance.
    """
    )

    # Sample data for demonstration
    st.markdown("### Sample Comprehensive Evaluation")

    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    y_true = np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.4, 0.3])

    # Model predictions
    y_pred = y_true.copy()
    noise_indices = np.random.choice(
        n_samples, size=int(0.15 * n_samples), replace=False
    )
    y_pred[noise_indices] = np.random.choice([0, 1, 2], len(noise_indices))

    # Baseline predictions
    y_pred_baseline = y_true.copy()
    noise_indices_baseline = np.random.choice(
        n_samples, size=int(0.25 * n_samples), replace=False
    )
    y_pred_baseline[noise_indices_baseline] = np.random.choice(
        [0, 1, 2], len(noise_indices_baseline)
    )

    # Perform comprehensive evaluation
    comprehensive_results = evaluator.comprehensive_evaluation(
        y_true.tolist(), y_pred.tolist(), y_pred_baseline.tolist(), "Sample Model"
    )

    if comprehensive_results:
        st.markdown("#### Evaluation Summary")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Model", comprehensive_results["model_name"])

        with col2:
            st.metric("Sample Size", comprehensive_results["sample_size"])

        with col3:
            st.metric("Classes", len(comprehensive_results["class_distribution"]))

        with col4:
            st.metric("Evaluation Date", comprehensive_results["evaluation_date"][:10])

        # Basic metrics
        st.markdown("#### Basic Metrics")

        basic_metrics = comprehensive_results["basic_metrics"]

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Accuracy", f"{basic_metrics['accuracy']:.3f}")

        with col2:
            st.metric("Precision", f"{basic_metrics['precision']:.3f}")

        with col3:
            st.metric("Recall", f"{basic_metrics['recall']:.3f}")

        with col4:
            st.metric("F1 Score", f"{basic_metrics['f1_score']:.3f}")

        # Bootstrap confidence intervals
        st.markdown("#### Bootstrap Confidence Intervals")

        bootstrap_ci = comprehensive_results["bootstrap_ci"]

        for metric_name, ci_results in bootstrap_ci.items():
            st.markdown(f"**{metric_name.title()}:**")
            st.write(f"Mean: {ci_results['mean']:.3f} ± {ci_results['std']:.3f}")
            st.write(
                f"95% CI: [{ci_results['ci_lower']:.3f}, {ci_results['ci_upper']:.3f}]"
            )

        # McNemar's test
        st.markdown("#### McNemar's Test")

        mcnemar_test = comprehensive_results["mcnemar_test"]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Chi² Statistic", f"{mcnemar_test['chi2_statistic']:.3f}")

        with col2:
            st.metric("P-value", f"{mcnemar_test['p_value']:.3f}")

        with col3:
            significance = (
                "Significant" if mcnemar_test["significant"] else "Not Significant"
            )
            st.metric("Significance", significance)

        # Performance benchmarking
        st.markdown("#### Performance Benchmarking")

        benchmarking = comprehensive_results["benchmarking"]

        st.markdown("**Model vs Baselines:**")

        improvements = benchmarking["improvements"]
        for metric, improvement in improvements.items():
            st.write(
                f"- {metric.replace('_vs_', ' vs ').replace('_', ' ').title()}: "
                f"{improvement['absolute']:.3f} ({improvement['relative']:.1f}%)"
            )

        # Confusion matrix
        st.markdown("#### Confusion Matrix")

        cm_data = comprehensive_results["confusion_matrix"]
        cm = np.array(cm_data["matrix"])

        fig = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            title="Confusion Matrix",
            labels={"x": "Predicted", "y": "Actual"},
        )

        st.plotly_chart(fig, use_container_width=True)

        # Classification report
        st.markdown("#### Classification Report")

        classification_report = comprehensive_results["classification_report"]

        # Convert to DataFrame for better display
        report_df = pd.DataFrame(classification_report).transpose()
        st.dataframe(report_df, use_container_width=True)

        # Export results
        st.markdown("#### Export Results")

        if st.button("Export Evaluation Results"):
            # Convert numpy arrays to lists for JSON serialization
            export_results = comprehensive_results.copy()

            # Handle numpy arrays in confusion matrix
            if "confusion_matrix" in export_results:
                export_results["confusion_matrix"]["matrix"] = export_results[
                    "confusion_matrix"
                ]["matrix"]

            # Export as JSON
            results_json = json.dumps(export_results, indent=2)

            st.download_button(
                label="Download Evaluation Results",
                data=results_json,
                file_name=f"evaluation_results_{datetime.now().strftime('%Y%m%d')}.json",
                mime="application/json",
            )
