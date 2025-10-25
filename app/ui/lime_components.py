"""
LIME explainability components for the Streamlit dashboard
"""

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from app.explainability import LIMEExplainer


def create_lime_explainer_status():
    """Create LIME explainer status display"""

    st.subheader("🔍 LIME Explainer Status")

    # Initialize explainer if not in session state
    if "lime_explainer" not in st.session_state:
        with st.spinner("Loading LIME explainer..."):
            try:
                st.session_state.lime_explainer = LIMEExplainer("sentiment")
                st.success("✅ LIME explainer loaded successfully!")
            except Exception as e:
                st.error(f"❌ Error loading LIME explainer: {e}")
                return False

    explainer = st.session_state.lime_explainer

    # Display explainer information
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Explainer", "LIME")
        st.metric("Model Type", explainer.model_type)

    with col2:
        st.metric("LIME Samples", explainer.lime_samples)
        st.metric("LIME Features", explainer.lime_features)

    with col3:
        st.metric("Cache Size", len(explainer.cache))
        st.metric(
            "Cache Hit Rate",
            (
                f"{explainer.cache_hits / (explainer.cache_hits + explainer.cache_misses) * 100:.1f}%"
                if (explainer.cache_hits + explainer.cache_misses) > 0
                else "0%"
            ),
        )

    # Performance statistics
    stats = explainer.get_performance_stats()

    if stats:
        st.subheader("📊 Performance Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Explanations", stats["total_explanations"])
            st.metric("Cache Hits", stats["cache_hits"])

        with col2:
            st.metric("Avg Explanation Time", f"{stats['avg_explanation_time']:.3f}s")
            st.metric("Max Explanation Time", f"{stats['max_explanation_time']:.3f}s")

        with col3:
            st.metric("Min Explanation Time", f"{stats['min_explanation_time']:.3f}s")
            st.metric("Cache Misses", stats["cache_misses"])

        with col4:
            st.metric("LIME Samples", stats["lime_samples"])
            st.metric("LIME Features", stats["lime_features"])

    return True


def create_lime_test_interface():
    """Create interface for testing LIME explainer"""

    st.subheader("🧪 Test LIME Explainer")

    # Test text input
    test_text = st.text_area(
        "Enter text to explain:", value="This is amazing! I love it!", height=100
    )

    # Model selection
    model_type = st.selectbox(
        "Model Type",
        ["sentiment", "emotion"],
        help="Select the type of model to explain",
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔍 Explain Text"):
            if test_text and "lime_explainer" in st.session_state:
                explainer = st.session_state.lime_explainer

                # Get model from session state
                model = None
                if model_type == "sentiment" and "sentiment_model" in st.session_state:
                    model = st.session_state.sentiment_model
                elif model_type == "emotion" and "emotion_model" in st.session_state:
                    model = st.session_state.emotion_model

                if model:
                    with st.spinner("Generating explanation..."):
                        start_time = time.time()
                        result = explainer.explain_single(test_text, model, model_type)
                        total_time = time.time() - start_time

                    # Display results
                    st.success("Explanation complete!")

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Confidence", f"{result['confidence']:.3f}")
                    with col2:
                        st.metric(
                            "Explanation Time", f"{result['explanation_time']:.3f}s"
                        )
                    with col3:
                        st.metric("Total Time", f"{total_time:.3f}s")

                    # Display explanation
                    if result["explanation"]:
                        st.subheader("📊 Feature Importance")

                        # Create bar chart
                        features = [
                            feat["feature"] for feat in result["explanation"][:10]
                        ]
                        weights = [
                            feat["weight"] for feat in result["explanation"][:10]
                        ]

                        fig = go.Figure(
                            data=[
                                go.Bar(
                                    x=weights,
                                    y=features,
                                    orientation="h",
                                    marker={
                                        "color": list(weights),
                                        "colorscale": "RdBu",
                                        "colorbar": {"title": "Weight"},
                                    },
                                )
                            ]
                        )

                        fig.update_layout(
                            title="Feature Importance (LIME)",
                            xaxis_title="Weight",
                            yaxis_title="Feature",
                            height=400,
                        )

                        st.plotly_chart(fig, use_container_width=True)

                        # Display feature list
                        st.subheader("📝 Feature Details")
                        for i, feat in enumerate(result["explanation"][:10]):
                            "green" if feat["weight"] > 0 else "red"
                            st.markdown(
                                f"**{i+1}.** {feat['feature']} - Weight: {feat['weight']:.3f}"
                            )
                    else:
                        st.warning("No explanation generated")
                else:
                    st.error(f"Please load the {model_type} model first")

    with col2:
        if st.button("📊 Performance Test"):
            if "lime_explainer" in st.session_state:
                explainer = st.session_state.lime_explainer

                with st.spinner("Running performance test..."):
                    stats = explainer.test_performance(num_samples=10)

                if stats:
                    st.success("Performance test complete!")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("Samples Tested", stats["num_samples"])
                        st.metric(
                            "Avg Explanation Time",
                            f"{stats['avg_explanation_time']:.3f}s",
                        )
                        st.metric(
                            "Max Explanation Time",
                            f"{stats['max_explanation_time']:.3f}s",
                        )

                    with col2:
                        st.metric(
                            "Min Explanation Time",
                            f"{stats['min_explanation_time']:.3f}s",
                        )
                        st.metric("Total Time", f"{stats['total_time']:.3f}s")
                        st.metric(
                            "Throughput",
                            f"{stats['throughput_per_minute']:.1f} explanations/min",
                        )


def create_word_level_contribution_chart(
    explanation_data: List[Dict[str, Any]],
) -> go.Figure:
    """Create word-level contribution chart"""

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

    try:
        # Extract features and weights
        features = [feat["feature"] for feat in explanation_data[:15]]
        weights = [feat["weight"] for feat in explanation_data[:15]]

        # Create colors based on weights
        colors = ["red" if w < 0 else "green" for w in weights]

        # Create bar chart
        fig = go.Figure(
            data=[
                go.Bar(
                    x=features,
                    y=weights,
                    marker={"color": colors},
                    text=[f"{w:.3f}" for w in weights],
                    textposition="outside",
                )
            ]
        )

        fig.update_layout(
            title="Word-level Contribution Analysis",
            xaxis_title="Words/Features",
            yaxis_title="Contribution Weight",
            height=500,
            xaxis_tickangle=-45,
        )

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating contribution chart: {e}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig


def create_explanation_confidence_chart(df: pd.DataFrame) -> go.Figure:
    """Create explanation confidence distribution chart"""

    if df is None or df.empty or "lime_confidence" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="No confidence data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    try:
        # Create histogram of confidence scores
        fig = go.Figure(
            data=[
                go.Histogram(
                    x=df["lime_confidence"],
                    nbinsx=20,
                    marker={"color": "rgba(55, 128, 191, 0.7)"},
                )
            ]
        )

        fig.update_layout(
            title="Explanation Confidence Distribution",
            xaxis_title="Confidence Score",
            yaxis_title="Number of Explanations",
            height=400,
        )

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating confidence chart: {e}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig


def create_explanation_time_chart(df: pd.DataFrame) -> go.Figure:
    """Create explanation time distribution chart"""

    if df is None or df.empty or "lime_explanation_time" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="No timing data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    try:
        # Create histogram of explanation times
        fig = go.Figure(
            data=[
                go.Histogram(
                    x=df["lime_explanation_time"],
                    nbinsx=20,
                    marker={"color": "rgba(255, 193, 7, 0.7)"},
                )
            ]
        )

        fig.update_layout(
            title="Explanation Time Distribution",
            xaxis_title="Explanation Time (seconds)",
            yaxis_title="Number of Explanations",
            height=400,
        )

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating timing chart: {e}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig


def create_top_features_chart(df: pd.DataFrame) -> go.Figure:
    """Create top features chart"""

    if df is None or df.empty or "lime_top_features" not in df.columns:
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

    try:
        # Collect all features
        all_features = []
        for features in df["lime_top_features"]:
            if isinstance(features, list):
                all_features.extend(features)

        # Count feature frequency
        feature_counts = pd.Series(all_features).value_counts().head(20)

        # Create bar chart
        fig = go.Figure(
            data=[
                go.Bar(
                    x=feature_counts.values,
                    y=feature_counts.index,
                    orientation="h",
                    marker={"color": "rgba(50, 171, 90, 0.6)"},
                )
            ]
        )

        fig.update_layout(
            title="Most Common Explanatory Features",
            xaxis_title="Frequency",
            yaxis_title="Feature",
            height=500,
        )

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating features chart: {e}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig


def create_lime_analysis_tab(df: pd.DataFrame) -> None:
    """Create LIME analysis tab content"""

    st.header("🔍 LIME Explainability Analysis")

    # Explainer status
    if not create_lime_explainer_status():
        return

    # Test interface
    create_lime_test_interface()

    # Analysis results
    if df is not None and not df.empty and "lime_explanation" in df.columns:
        st.subheader("📊 Analysis Results")

        # Explanation distributions
        col1, col2 = st.columns(2)

        with col1:
            confidence_fig = create_explanation_confidence_chart(df)
            st.plotly_chart(confidence_fig, use_container_width=True)

        with col2:
            time_fig = create_explanation_time_chart(df)
            st.plotly_chart(time_fig, use_container_width=True)

        # Top features
        features_fig = create_top_features_chart(df)
        st.plotly_chart(features_fig, use_container_width=True)

        # Summary statistics
        st.subheader("📈 Summary Statistics")

        explainer = st.session_state.lime_explainer
        summary = explainer.get_explanation_summary(df)

        if summary:
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Explanations", summary["total_explanations"])

            with col2:
                st.metric("Success Rate", f"{summary['success_rate']:.1%}")

            with col3:
                st.metric("Avg Confidence", f"{summary['avg_confidence']:.3f}")

            with col4:
                st.metric(
                    "Avg Explanation Time", f"{summary['avg_explanation_time']:.3f}s"
                )

        # Sample explanations
        st.subheader("📝 Sample Explanations")

        sample_df = df[
            ["text", "lime_confidence", "lime_explanation_time", "lime_top_features"]
        ].head(10)
        st.dataframe(sample_df)

    else:
        st.info("No LIME explanation data available. Please run LIME analysis first.")


def create_interactive_explanation_tab(df: pd.DataFrame) -> None:
    """Create interactive explanation tab"""

    st.header("🎯 Interactive Explanations")

    if df is None or df.empty or "lime_explanation" not in df.columns:
        st.info("No explanation data available for interactive analysis.")
        return

    # Select a tweet for explanation
    st.subheader("Select Tweet for Interactive Explanation")

    tweet_options = df[["text", "lime_confidence", "lime_explanation_time"]].head(20)
    tweet_options["display_text"] = tweet_options["text"].apply(
        lambda x: x[:100] + "..." if len(x) > 100 else x
    )

    selected_idx = st.selectbox(
        "Choose a tweet:",
        range(len(tweet_options)),
        format_func=lambda x: f"Confidence: {tweet_options.iloc[x]['lime_confidence']:.3f} - {tweet_options.iloc[x]['display_text']}",
    )

    if selected_idx is not None:
        selected_tweet = tweet_options.iloc[selected_idx]
        explanation_data = df.iloc[selected_idx]["lime_explanation"]

        # Display tweet details
        st.subheader("Tweet Details")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Confidence", f"{selected_tweet['lime_confidence']:.3f}")

        with col2:
            st.metric(
                "Explanation Time", f"{selected_tweet['lime_explanation_time']:.3f}s"
            )

        with col3:
            st.metric(
                "Features Count", len(explanation_data) if explanation_data else 0
            )

        # Display full text
        st.text_area("Full Text:", selected_tweet["text"], height=100, disabled=True)

        # Interactive explanation
        if explanation_data:
            st.subheader("🔍 Interactive Explanation")

            # Word-level contribution chart
            contribution_fig = create_word_level_contribution_chart(explanation_data)
            st.plotly_chart(contribution_fig, use_container_width=True)

            # Feature details
            st.subheader("📊 Feature Details")

            # Create expandable sections for different feature types
            positive_features = [
                feat for feat in explanation_data if feat["weight"] > 0
            ]
            negative_features = [
                feat for feat in explanation_data if feat["weight"] < 0
            ]

            if positive_features:
                with st.expander(f"✅ Positive Features ({len(positive_features)})"):
                    for i, feat in enumerate(positive_features[:10]):
                        st.markdown(
                            f"**{i+1}.** {feat['feature']} - Weight: {feat['weight']:.3f}"
                        )

            if negative_features:
                with st.expander(f"❌ Negative Features ({len(negative_features)})"):
                    for i, feat in enumerate(negative_features[:10]):
                        st.markdown(
                            f"**{i+1}.** {feat['feature']} - Weight: {feat['weight']:.3f}"
                        )

            # Explanation summary
            st.subheader("📋 Explanation Summary")

            total_positive = sum(
                feat["weight"] for feat in explanation_data if feat["weight"] > 0
            )
            total_negative = sum(
                feat["weight"] for feat in explanation_data if feat["weight"] < 0
            )
            net_contribution = total_positive + total_negative

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Positive Contribution", f"{total_positive:.3f}")

            with col2:
                st.metric("Negative Contribution", f"{total_negative:.3f}")

            with col3:
                st.metric("Net Contribution", f"{net_contribution:.3f}")

            # Interpretation
            st.subheader("💡 Interpretation")

            if net_contribution > 0.1:
                st.success(
                    "The text is predicted as **positive** based on the feature contributions."
                )
            elif net_contribution < -0.1:
                st.error(
                    "The text is predicted as **negative** based on the feature contributions."
                )
            else:
                st.info(
                    "The text is predicted as **neutral** based on the feature contributions."
                )

            # Feature importance ranking
            st.subheader("🏆 Feature Importance Ranking")

            sorted_features = sorted(
                explanation_data, key=lambda x: abs(x["weight"]), reverse=True
            )

            for i, feat in enumerate(sorted_features[:10]):
                weight = feat["weight"]
                importance = abs(weight)

                st.markdown(
                    f"**{i+1}.** {feat['feature']} - Weight: {weight:.3f} (Importance: {importance:.3f})"
                )

        else:
            st.warning("No explanation data available for this tweet.")


def create_lime_comparison_tab():
    """Create LIME comparison tab"""

    st.header("⚖️ LIME vs Other Explainability Methods")

    st.subheader("LIME vs SHAP vs Integrated Gradients")

    # Comparison metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### LIME (Local)")
        st.markdown(
            """
        **Advantages:**
        - ✅ Model-agnostic
        - ✅ Local explanations
        - ✅ Fast inference
        - ✅ Easy to understand
        - ✅ Works with any model

        **Limitations:**
        - ❌ Local approximations
        - ❌ May miss global patterns
        - ❌ Sensitive to perturbations
        - ❌ Limited to text features

        **Performance:**
        - Speed: Fast (~1-5s)
        - Accuracy: Good
        - Interpretability: High
        """
        )

    with col2:
        st.markdown("### SHAP (Global)")
        st.markdown(
            """
        **Advantages:**
        - ✅ Global explanations
        - ✅ Consistent with game theory
        - ✅ Handles feature interactions
        - ✅ Provides feature importance

        **Limitations:**
        - ❌ Computationally expensive
        - ❌ Requires model-specific implementation
        - ❌ May be complex to interpret
        - ❌ Slower than LIME

        **Performance:**
        - Speed: Slow (~10-30s)
        - Accuracy: Excellent
        - Interpretability: Medium
        """
        )

    with col3:
        st.markdown("### Integrated Gradients")
        st.markdown(
            """
        **Advantages:**
        - ✅ Gradient-based
        - ✅ Satisfies axioms
        - ✅ Works well with neural networks
        - ✅ Provides attribution scores

        **Limitations:**
        - ❌ Model-specific (neural networks)
        - ❌ Requires gradients
        - ❌ May be sensitive to baselines
        - ❌ Limited to differentiable models

        **Performance:**
        - Speed: Medium (~5-15s)
        - Accuracy: Good
        - Interpretability: Medium
        """
        )

    # Performance comparison chart
    st.subheader("📊 Performance Comparison")

    methods = ["LIME", "SHAP", "Integrated Gradients"]
    speed = [3, 20, 10]  # seconds
    accuracy = [0.8, 0.95, 0.85]
    interpretability = [0.9, 0.7, 0.7]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Speed (s)",
            x=methods,
            y=speed,
            yaxis="y",
            offsetgroup=1,
            marker_color=["#28a745", "#dc3545", "#ffc107"],
        )
    )

    fig.add_trace(
        go.Bar(
            name="Accuracy",
            x=methods,
            y=accuracy,
            yaxis="y2",
            offsetgroup=2,
            marker_color=["#28a745", "#dc3545", "#ffc107"],
        )
    )

    fig.add_trace(
        go.Bar(
            name="Interpretability",
            x=methods,
            y=interpretability,
            yaxis="y3",
            offsetgroup=3,
            marker_color=["#28a745", "#dc3545", "#ffc107"],
        )
    )

    fig.update_layout(
        title="Explainability Methods Performance Comparison",
        xaxis_title="Method",
        yaxis={"title": "Speed (s)", "side": "left"},
        yaxis2={"title": "Accuracy", "side": "right", "overlaying": "y"},
        yaxis3={"title": "Interpretability", "side": "right", "overlaying": "y"},
        height=400,
    )

    st.plotly_chart(fig, use_container_width=True)

    # Recommendation
    st.subheader("🎯 Recommendation")

    st.success(
        """
    **LIME is recommended for real-time explanations** due to:

    1. **Speed**: Fast enough for interactive use
    2. **Simplicity**: Easy to understand and implement
    3. **Model-agnostic**: Works with any model
    4. **Local Focus**: Provides explanations for specific predictions
    5. **Transparency**: Clear feature importance scores

    **Best Use Cases:**
    - Real-time explanation requests
    - Interactive dashboards
    - Model debugging
    - Feature importance analysis
    - User-facing explanations

    **When to Use Alternatives:**
    - **SHAP**: For global model understanding
    - **Integrated Gradients**: For neural network-specific analysis
    """
    )
