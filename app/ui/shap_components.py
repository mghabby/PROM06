"""
SHAP explainability components for the Streamlit dashboard
"""

import sys
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from app.explainability import SHAPExplainer


def create_shap_explainer_status():
    """Create SHAP explainer status display"""

    st.subheader("📊 SHAP Explainer Status")

    # Initialize explainer if not in session state
    if "shap_explainer" not in st.session_state:
        with st.spinner("Loading SHAP explainer..."):
            try:
                st.session_state.shap_explainer = SHAPExplainer("sentiment")
                st.success("✅ SHAP explainer loaded successfully!")
            except Exception as e:
                st.error(f"❌ Error loading SHAP explainer: {e}")
                return False

    explainer = st.session_state.shap_explainer

    # Display explainer information
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Explainer", "SHAP")
        st.metric("Model Type", explainer.model_type)

    with col2:
        st.metric("SHAP Samples", explainer.shap_samples)
        st.metric("Cache Size", len(explainer.cache))

    with col3:
        st.metric(
            "Cache Hit Rate",
            (
                f"{explainer.cache_hits / (explainer.cache_hits + explainer.cache_misses) * 100:.1f}%"
                if (explainer.cache_hits + explainer.cache_misses) > 0
                else "0%"
            ),
        )
        st.metric("Total Explanations", len(explainer.explanation_times))

    # Performance statistics
    stats = explainer.get_performance_stats()

    if stats:
        st.subheader("📊 Performance Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Avg Explanation Time", f"{stats['avg_explanation_time']:.3f}s")
            st.metric("Max Explanation Time", f"{stats['max_explanation_time']:.3f}s")

        with col2:
            st.metric("Min Explanation Time", f"{stats['min_explanation_time']:.3f}s")
            st.metric("Cache Hits", stats["cache_hits"])

        with col3:
            st.metric("Cache Misses", stats["cache_misses"])
            st.metric("SHAP Samples", stats["shap_samples"])

        with col4:
            st.metric("Total Explanations", stats["total_explanations"])
            st.metric("Cache Hit Rate", f"{stats['cache_hit_rate']:.1%}")

    return True


def create_shap_test_interface():
    """Create interface for testing SHAP explainer"""

    st.subheader("🧪 Test SHAP Explainer")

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
            if test_text and "shap_explainer" in st.session_state:
                explainer = st.session_state.shap_explainer

                # Get model from session state
                model = None
                if model_type == "sentiment" and "sentiment_model" in st.session_state:
                    model = st.session_state.sentiment_model
                elif model_type == "emotion" and "emotion_model" in st.session_state:
                    model = st.session_state.emotion_model

                if model:
                    with st.spinner("Generating SHAP explanation..."):
                        start_time = time.time()
                        result = explainer.explain_single(test_text, model, model_type)
                        time.time() - start_time

                    # Display results
                    st.success("SHAP explanation complete!")

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Confidence", f"{result['confidence']:.3f}")
                    with col2:
                        st.metric(
                            "Explanation Time", f"{result['explanation_time']:.3f}s"
                        )
                    with col3:
                        st.metric("Base Value", f"{result['base_value']:.3f}")

                    # Display explanation
                    if result["explanation"]:
                        st.subheader("📊 Token Importance")

                        # Create token importance plot
                        token_fig = explainer.create_token_importance_plot(
                            result["explanation"], "Token Importance Analysis"
                        )
                        st.plotly_chart(token_fig, use_container_width=True)

                        # Create waterfall plot
                        waterfall_fig = explainer.create_waterfall_plot(
                            result["explanation"], result["base_value"]
                        )
                        st.plotly_chart(waterfall_fig, use_container_width=True)

                        # Display feature details
                        st.subheader("📝 Feature Details")
                        for i, feat in enumerate(result["explanation"][:10]):
                            "green" if feat["shap_value"] > 0 else "red"
                            st.markdown(
                                f"**{i+1}.** {feat['feature']} - SHAP Value: {feat['shap_value']:.3f}"
                            )
                    else:
                        st.warning("No explanation generated")
                else:
                    st.error(f"Please load the {model_type} model first")

    with col2:
        if st.button("📊 Performance Test"):
            if "shap_explainer" in st.session_state:
                explainer = st.session_state.shap_explainer

                with st.spinner("Running performance test..."):
                    stats = explainer.test_performance(num_samples=5)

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


def create_shap_batch_analysis_tab(df: pd.DataFrame) -> None:
    """Create SHAP batch analysis tab content"""

    st.header("📊 SHAP Batch Analysis")

    # Explainer status
    if not create_shap_explainer_status():
        return

    # Test interface
    create_shap_test_interface()

    # Analysis results
    if df is not None and not df.empty and "shap_explanation" in df.columns:
        st.subheader("📊 Batch Analysis Results")

        # Summary plot
        st.subheader("📈 SHAP Summary Plot")
        explainer = st.session_state.shap_explainer
        summary_fig = explainer.create_summary_plot(df)
        st.plotly_chart(summary_fig, use_container_width=True)

        # Summary statistics
        st.subheader("📈 Summary Statistics")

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

            # SHAP-specific metrics
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Avg Base Value", f"{summary['avg_base_value']:.3f}")

            with col2:
                st.metric("Successful Explanations", summary["successful_explanations"])

            with col3:
                st.metric("Failed Explanations", summary["failed_explanations"])

        # Top features
        st.subheader("🏆 Top Features")

        if summary and "top_features" in summary:
            top_features_df = pd.DataFrame(
                list(summary["top_features"].items()), columns=["Feature", "Frequency"]
            )
            st.dataframe(top_features_df, use_container_width=True)

        # Sample explanations
        st.subheader("📝 Sample Explanations")

        sample_df = df[
            [
                "text",
                "shap_confidence",
                "shap_explanation_time",
                "shap_base_value",
                "shap_top_features",
            ]
        ].head(10)
        st.dataframe(sample_df, use_container_width=True)

    else:
        st.info("No SHAP explanation data available. Please run SHAP analysis first.")


def create_token_importance_visualization(df: pd.DataFrame) -> None:
    """Create token importance visualization"""

    st.header("🎯 Token Importance Visualization")

    if df is None or df.empty or "shap_explanation" not in df.columns:
        st.info("No SHAP data available for token importance analysis.")
        return

    # Select a tweet for detailed analysis
    st.subheader("Select Tweet for Token Analysis")

    tweet_options = df[
        ["text", "shap_confidence", "shap_explanation_time", "shap_base_value"]
    ].head(20)
    tweet_options["display_text"] = tweet_options["text"].apply(
        lambda x: x[:100] + "..." if len(x) > 100 else x
    )

    selected_idx = st.selectbox(
        "Choose a tweet:",
        range(len(tweet_options)),
        format_func=lambda x: f"Confidence: {tweet_options.iloc[x]['shap_confidence']:.3f} - {tweet_options.iloc[x]['display_text']}",
    )

    if selected_idx is not None:
        selected_tweet = tweet_options.iloc[selected_idx]
        explanation_data = df.iloc[selected_idx]["shap_explanation"]
        base_value = selected_tweet["shap_base_value"]

        # Display tweet details
        st.subheader("Tweet Details")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Confidence", f"{selected_tweet['shap_confidence']:.3f}")

        with col2:
            st.metric(
                "Explanation Time", f"{selected_tweet['shap_explanation_time']:.3f}s"
            )

        with col3:
            st.metric("Base Value", f"{base_value:.3f}")

        # Display full text
        st.text_area("Full Text:", selected_tweet["text"], height=100, disabled=True)

        # Token importance analysis
        if explanation_data:
            st.subheader("🔍 Token Importance Analysis")

            # Create token importance plot
            explainer = st.session_state.shap_explainer
            token_fig = explainer.create_token_importance_plot(
                explanation_data, "Token Importance Analysis"
            )
            st.plotly_chart(token_fig, use_container_width=True)

            # Create waterfall plot
            waterfall_fig = explainer.create_waterfall_plot(
                explanation_data, base_value
            )
            st.plotly_chart(waterfall_fig, use_container_width=True)

            # Feature details
            st.subheader("📊 Feature Details")

            # Create expandable sections for different feature types
            positive_features = [
                feat for feat in explanation_data if feat["shap_value"] > 0
            ]
            negative_features = [
                feat for feat in explanation_data if feat["shap_value"] < 0
            ]

            if positive_features:
                with st.expander(f"✅ Positive Features ({len(positive_features)})"):
                    for i, feat in enumerate(positive_features[:10]):
                        st.markdown(
                            f"**{i+1}.** {feat['feature']} - SHAP Value: {feat['shap_value']:.3f}"
                        )

            if negative_features:
                with st.expander(f"❌ Negative Features ({len(negative_features)})"):
                    for i, feat in enumerate(negative_features[:10]):
                        st.markdown(
                            f"**{i+1}.** {feat['feature']} - SHAP Value: {feat['shap_value']:.3f}"
                        )

            # Explanation summary
            st.subheader("📋 Explanation Summary")

            total_positive = sum(
                feat["shap_value"]
                for feat in explanation_data
                if feat["shap_value"] > 0
            )
            total_negative = sum(
                feat["shap_value"]
                for feat in explanation_data
                if feat["shap_value"] < 0
            )
            net_contribution = total_positive + total_negative
            final_prediction = base_value + net_contribution

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Base Value", f"{base_value:.3f}")

            with col2:
                st.metric("Positive Contribution", f"{total_positive:.3f}")

            with col3:
                st.metric("Negative Contribution", f"{total_negative:.3f}")

            with col4:
                st.metric("Final Prediction", f"{final_prediction:.3f}")

            # Interpretation
            st.subheader("💡 Interpretation")

            if final_prediction > 0.1:
                st.success(
                    "The text is predicted as **positive** based on SHAP values."
                )
            elif final_prediction < -0.1:
                st.error("The text is predicted as **negative** based on SHAP values.")
            else:
                st.info("The text is predicted as **neutral** based on SHAP values.")

            # Feature importance ranking
            st.subheader("🏆 Feature Importance Ranking")

            sorted_features = sorted(
                explanation_data, key=lambda x: abs(x["shap_value"]), reverse=True
            )

            for i, feat in enumerate(sorted_features[:10]):
                shap_value = feat["shap_value"]
                importance = abs(shap_value)

                st.markdown(
                    f"**{i+1}.** {feat['feature']} - SHAP Value: {shap_value:.3f} (Importance: {importance:.3f})"
                )

        else:
            st.warning("No explanation data available for this tweet.")


def create_export_summary_plots_tab(df: pd.DataFrame) -> None:
    """Create export summary plots tab"""

    st.header("📤 Export Summary Plots")

    if df is None or df.empty or "shap_explanation" not in df.columns:
        st.info("No SHAP data available for export.")
        return

    explainer = st.session_state.shap_explainer

    # Export options
    st.subheader("📊 Export Options")

    col1, col2 = st.columns(2)

    with col1:
        st.selectbox(
            "Export Format",
            ["HTML", "PNG", "SVG"],
            help="Choose the format for exported plots",
        )

    with col2:
        st.slider(
            "Number of Sample Plots",
            min_value=1,
            max_value=10,
            value=5,
            help="Number of individual sample plots to include",
        )

    # Export button
    if st.button("📤 Export Plots"):
        with st.spinner("Generating and exporting plots..."):
            try:
                # Create output directory
                output_dir = "shap_plots"

                # Export plots
                exported_files = explainer.export_summary_plots(df, output_dir)

                if exported_files:
                    st.success(f"Successfully exported {len(exported_files)} plots!")

                    # Display exported files
                    st.subheader("📁 Exported Files")

                    for _file_type, file_path in exported_files.items():
                        st.write(f"**{_file_type}:** {file_path}")

                    # Create download links
                    st.subheader("📥 Download Files")

                    for _file_type, file_path in exported_files.items():
                        if Path(file_path).exists():
                            with open(file_path, "rb") as f:
                                file_content = f.read()
                                file_name = Path(file_path).name

                                st.download_button(
                                    label=f"Download {file_name}",
                                    data=file_content,
                                    file_name=file_name,
                                    mime=(
                                        "text/html"
                                        if file_name.endswith(".html")
                                        else "image/png"
                                    ),
                                )
                else:
                    st.error("Failed to export plots")

            except Exception as e:
                st.error(f"Error exporting plots: {e}")

    # Preview plots
    st.subheader("👁️ Preview Plots")

    # Summary plot preview
    st.write("**Summary Plot Preview:**")
    summary_fig = explainer.create_summary_plot(df)
    st.plotly_chart(summary_fig, use_container_width=True)

    # Sample token importance plots
    st.write("**Sample Token Importance Plots:**")

    sample_df = df.head(3)
    for idx, row in sample_df.iterrows():
        if "shap_explanation" in row and row["shap_explanation"]:
            st.write(f"**Text {idx+1}:**")
            token_fig = explainer.create_token_importance_plot(
                row["shap_explanation"], f"Token Importance - Text {idx+1}"
            )
            st.plotly_chart(token_fig, use_container_width=True)

    # Sample waterfall plots
    st.write("**Sample Waterfall Plots:**")

    for idx, row in sample_df.iterrows():
        if "shap_explanation" in row and row["shap_explanation"]:
            st.write(f"**Text {idx+1}:**")
            waterfall_fig = explainer.create_waterfall_plot(
                row["shap_explanation"], row.get("shap_base_value", 0.0)
            )
            st.plotly_chart(waterfall_fig, use_container_width=True)


def create_shap_comparison_tab():
    """Create SHAP comparison tab"""

    st.header("⚖️ SHAP vs Other Explainability Methods")

    st.subheader("SHAP vs LIME vs Integrated Gradients")

    # Comparison metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### SHAP (Global)")
        st.markdown(
            """
        **Advantages:**
        - ✅ Global explanations
        - ✅ Consistent with game theory
        - ✅ Handles feature interactions
        - ✅ Provides feature importance
        - ✅ Satisfies Shapley axioms
        - ✅ Batch analysis support

        **Limitations:**
        - ❌ Computationally expensive
        - ❌ Requires model-specific implementation
        - ❌ May be complex to interpret
        - ❌ Slower than LIME

        **Performance:**
        - Speed: Slow (~10-30s)
        - Accuracy: Excellent
        - Interpretability: Medium
        - Batch Analysis: Supported
        """
        )

    with col2:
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
        - Batch Analysis: Limited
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
        - Batch Analysis: Supported
        """
        )

    # Performance comparison chart
    st.subheader("📊 Performance Comparison")

    methods = ["SHAP", "LIME", "Integrated Gradients"]
    speed = [20, 3, 10]  # seconds
    accuracy = [0.95, 0.8, 0.85]
    interpretability = [0.7, 0.9, 0.7]
    batch_support = [1, 0.5, 1]  # 1 = full support, 0.5 = limited

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Speed (s)",
            x=methods,
            y=speed,
            yaxis="y",
            offsetgroup=1,
            marker_color=["#dc3545", "#28a745", "#ffc107"],
        )
    )

    fig.add_trace(
        go.Bar(
            name="Accuracy",
            x=methods,
            y=accuracy,
            yaxis="y2",
            offsetgroup=2,
            marker_color=["#dc3545", "#28a745", "#ffc107"],
        )
    )

    fig.add_trace(
        go.Bar(
            name="Interpretability",
            x=methods,
            y=interpretability,
            yaxis="y3",
            offsetgroup=3,
            marker_color=["#dc3545", "#28a745", "#ffc107"],
        )
    )

    fig.add_trace(
        go.Bar(
            name="Batch Support",
            x=methods,
            y=batch_support,
            yaxis="y4",
            offsetgroup=4,
            marker_color=["#dc3545", "#28a745", "#ffc107"],
        )
    )

    fig.update_layout(
        title="Explainability Methods Performance Comparison",
        xaxis_title="Method",
        yaxis={"title": "Speed (s)", "side": "left"},
        yaxis2={"title": "Accuracy", "side": "right", "overlaying": "y"},
        yaxis3={"title": "Interpretability", "side": "right", "overlaying": "y"},
        yaxis4={"title": "Batch Support", "side": "right", "overlaying": "y"},
        height=400,
    )

    st.plotly_chart(fig, use_container_width=True)

    # SHAP-specific features
    st.subheader("🎯 SHAP-Specific Features")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
        **Batch Analysis:**
        - ✅ Process multiple texts simultaneously
        - ✅ Aggregate feature importance across samples
        - ✅ Identify common patterns
        - ✅ Export summary plots

        **Token Importance:**
        - ✅ Word-level SHAP values
        - ✅ Positive/negative contributions
        - ✅ Feature interaction analysis
        - ✅ Waterfall plots
        """
        )

    with col2:
        st.markdown(
            """
        **Export Capabilities:**
        - ✅ HTML interactive plots
        - ✅ PNG/SVG static images
        - ✅ Summary plots
        - ✅ Individual sample plots
        - ✅ Waterfall visualizations

        **Advanced Features:**
        - ✅ Shapley value calculations
        - ✅ Feature interaction detection
        - ✅ Global model understanding
        - ✅ Consistent explanations
        """
        )

    # Recommendation
    st.subheader("🎯 Recommendation")

    st.success(
        """
    **SHAP is recommended for batch analysis and global understanding** due to:

    1. **Global Explanations**: Understands model behavior across all samples
    2. **Batch Analysis**: Efficient processing of multiple texts
    3. **Token Importance**: Detailed word-level contributions
    4. **Export Capabilities**: Professional-quality visualizations
    5. **Consistency**: Satisfies Shapley axioms for fair explanations

    **Best Use Cases:**
    - Batch analysis of multiple texts
    - Global model understanding
    - Feature importance analysis
    - Professional reporting
    - Research and analysis

    **When to Use Alternatives:**
    - **LIME**: For real-time, interactive explanations
    - **Integrated Gradients**: For neural network-specific analysis
    """
    )
