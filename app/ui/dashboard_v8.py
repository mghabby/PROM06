"""
Enhanced Streamlit Dashboard with SHAP Explainability
"""

import pickle
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from app.explainability import LIMEExplainer, SHAPExplainer
from app.ingestion import TwitterAPIClient, TwitterDataProcessor
from app.models import DistilBERTSentimentModel, GoEmotionsModel
from app.preprocessing import RealTimeFilterPipeline
from config.settings import get_config, validate_config

from .components import (
    create_error_message,
    create_footer,
    create_header,
    create_search_controls,
    create_sidebar_header,
    create_success_message,
    create_warning_message,
)
from .emotion_components import (
    create_emotion_analysis_tab,
    create_emotion_comparison_tab,
)
from .filter_components import (
    create_advanced_filters_sidebar,
    create_date_range_visualization,
    create_filter_preview,
    create_filter_statistics_dashboard,
    create_filter_summary,
    create_geographic_visualization,
    create_language_distribution,
)
from .lime_components import (
    create_interactive_explanation_tab,
    create_lime_analysis_tab,
    create_lime_comparison_tab,
)
from .sentiment_components import (
    create_model_comparison_tab,
    create_sentiment_analysis_tab,
)
from .shap_components import (
    create_export_summary_plots_tab,
    create_shap_batch_analysis_tab,
    create_shap_comparison_tab,
    create_token_importance_visualization,
)
from .tabs import (
    about_ethics_tab,
    map_tab,
    overview_tab,
    tweet_feed_tab,
)

# Page configuration
st.set_page_config(
    page_title="Real-Time Social Media Emotion & Sentiment Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load configuration
config = get_config()

# Initialize session state
if "tweets_data" not in st.session_state:
    st.session_state.tweets_data = None
if "sentiment_results" not in st.session_state:
    st.session_state.sentiment_results = None
if "emotion_results" not in st.session_state:
    st.session_state.emotion_results = None
if "lime_results" not in st.session_state:
    st.session_state.lime_results = None
if "shap_results" not in st.session_state:
    st.session_state.shap_results = None
if "search_params" not in st.session_state:
    st.session_state.search_params = {}
if "twitter_client" not in st.session_state:
    st.session_state.twitter_client = None
if "data_processor" not in st.session_state:
    st.session_state.data_processor = None
if "filter_pipeline" not in st.session_state:
    st.session_state.filter_pipeline = None
if "filtered_data" not in st.session_state:
    st.session_state.filtered_data = None
if "sentiment_model" not in st.session_state:
    st.session_state.sentiment_model = None
if "emotion_model" not in st.session_state:
    st.session_state.emotion_model = None
if "lime_explainer" not in st.session_state:
    st.session_state.lime_explainer = None
if "shap_explainer" not in st.session_state:
    st.session_state.shap_explainer = None


def initialize_services():
    """Initialize Twitter API client and data processor"""
    if st.session_state.twitter_client is None:
        st.session_state.twitter_client = TwitterAPIClient()
    if st.session_state.data_processor is None:
        st.session_state.data_processor = TwitterDataProcessor()
    if st.session_state.filter_pipeline is None:
        st.session_state.filter_pipeline = RealTimeFilterPipeline()


def load_legacy_models():
    """Load the existing TF-IDF and K-means models"""
    try:
        stopwords_model = pickle.load(open("stopwords.pkl", "rb"))
        stemmer_model = pickle.load(open("stemmer.pkl", "rb"))
        vectorizer = pickle.load(open("final_vectorizer.pkl", "rb"))
        kmeans = pickle.load(open("final_kmeans.pkl", "rb"))
        return stopwords_model, stemmer_model, vectorizer, kmeans
    except FileNotFoundError as e:
        create_error_message(f"Model files not found: {e}")
        return None, None, None, None


def sentiment_predict_legacy(df, stopwords_model, stemmer_model, vectorizer, kmeans):
    """Predict sentiment using the existing TF-IDF + K-means model"""

    def cleaning(tweet, remove_stopwords=True):
        text = re.sub("[^a-zA-Z]", " ", tweet)
        words = text.lower().split()

        if remove_stopwords:
            stops = set(stopwords_model)
            words = [w for w in words if w not in stops]

        b = []
        stemmer = stemmer_model
        for word in words:
            b.append(stemmer.stem(word))

        return b

    clean_text = []
    for review in df["text"]:
        clean_text.append(" ".join(cleaning(review)))

    transformed_text = vectorizer.transform(clean_text)
    clusters = kmeans.predict(transformed_text)
    unique, frequency = np.unique(clusters, return_counts=True)

    output_dic = {"Positive": 0, "Neutral": 0, "Negative": 0}

    # Map clusters to sentiment labels (this might need adjustment based on your model)
    if len(frequency) >= 3:
        output_dic["Positive"] = frequency[1] if len(frequency) > 1 else 0
        output_dic["Neutral"] = frequency[0] if len(frequency) > 0 else 0
        output_dic["Negative"] = frequency[2] if len(frequency) > 2 else 0

    return output_dic


def apply_filters_to_data(df: pd.DataFrame, filters: Dict[str, Any]) -> pd.DataFrame:
    """Apply filters to the data"""
    if df is None or df.empty:
        return df

    try:
        # Convert dates to datetime objects
        start_date = (
            datetime.combine(filters["start_date"], datetime.min.time())
            if filters["start_date"]
            else None
        )
        end_date = (
            datetime.combine(filters["end_date"], datetime.max.time())
            if filters["end_date"]
            else None
        )

        # Apply filters using the pipeline
        filtered_df = st.session_state.filter_pipeline.apply_filters(
            df,
            region=filters["region"],
            start_date=start_date,
            end_date=end_date,
            preset_date=filters["preset_date"],
            languages=filters["languages"],
            min_engagement=filters["min_engagement"],
            min_length=filters["min_length"],
            max_length=filters["max_length"],
        )

        return filtered_df

    except Exception as e:
        create_error_message(f"Error applying filters: {e}")
        return df


def main():
    """Main dashboard function"""

    # Initialize services
    initialize_services()

    # Header
    create_header(
        "Real-Time Social Media Emotion & Sentiment Dashboard",
        "Analysing emotions and sentiment in social media posts with LIME and SHAP explainability",
    )

    # Sidebar for controls
    create_sidebar_header()

    # API Status Check
    with st.sidebar.expander("🔧 API Status"):
        if st.button("Test Twitter API Connection"):
            with st.spinner("Testing connection..."):
                if st.session_state.twitter_client.test_connection():
                    create_success_message("Twitter API connection successful!")
                else:
                    create_error_message(
                        "Twitter API connection failed. Check your credentials."
                    )

    # Model Status
    with st.sidebar.expander("🧠 Model Status"):
        if st.button("Load DistilBERT Model"):
            with st.spinner("Loading DistilBERT model..."):
                try:
                    model_name = config["model"]["sentiment_model"]
                    st.session_state.sentiment_model = DistilBERTSentimentModel(
                        model_name
                    )
                    create_success_message("DistilBERT model loaded successfully!")
                except Exception as e:
                    create_error_message(f"Error loading DistilBERT model: {e}")

        if st.button("Load GoEmotions Model"):
            with st.spinner("Loading GoEmotions model..."):
                try:
                    model_name = config["model"]["emotion_model"]
                    st.session_state.emotion_model = GoEmotionsModel(model_name)
                    create_success_message("GoEmotions model loaded successfully!")
                except Exception as e:
                    create_error_message(f"Error loading GoEmotions model: {e}")

        if st.button("Load LIME Explainer"):
            with st.spinner("Loading LIME explainer..."):
                try:
                    st.session_state.lime_explainer = LIMEExplainer("sentiment")
                    create_success_message("LIME explainer loaded successfully!")
                except Exception as e:
                    create_error_message(f"Error loading LIME explainer: {e}")

        if st.button("Load SHAP Explainer"):
            with st.spinner("Loading SHAP explainer..."):
                try:
                    st.session_state.shap_explainer = SHAPExplainer("sentiment")
                    create_success_message("SHAP explainer loaded successfully!")
                except Exception as e:
                    create_error_message(f"Error loading SHAP explainer: {e}")

        # Display model status
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            if st.session_state.sentiment_model:
                st.success("✅ Sentiment")
            else:
                st.warning("⚠️ Sentiment")

        with col2:
            if st.session_state.emotion_model:
                st.success("✅ Emotion")
            else:
                st.warning("⚠️ Emotion")

        with col3:
            if st.session_state.lime_explainer:
                st.success("✅ LIME")
            else:
                st.warning("⚠️ LIME")

        with col4:
            if st.session_state.shap_explainer:
                st.success("✅ SHAP")
            else:
                st.warning("⚠️ SHAP")

    # Basic search controls
    search_type, search_query, tweet_limit = create_search_controls()

    # Advanced filters
    filters = create_advanced_filters_sidebar()

    # Analysis type selection
    st.sidebar.markdown("### 🧠 Analysis Type")
    analysis_type = st.sidebar.radio(
        "Choose analysis type:",
        ["Sentiment Only", "Emotion Only", "Both Sentiment & Emotion"],
        help="Select what type of analysis to perform",
    )

    # Explainability options
    st.sidebar.markdown("### 🔍 Explainability")
    enable_lime = st.sidebar.checkbox(
        "Enable LIME Explanations",
        value=False,
        help="Generate LIME explanations for predictions",
    )

    enable_shap = st.sidebar.checkbox(
        "Enable SHAP Explanations",
        value=False,
        help="Generate SHAP explanations for batch analysis",
    )

    # Model selection
    st.sidebar.markdown("### 🔧 Model Selection")
    sentiment_model_type = st.sidebar.radio(
        "Sentiment model:",
        ["DistilBERT (Recommended)", "Legacy TF-IDF/K-means"],
        help="DistilBERT provides better accuracy but requires more resources",
    )

    # Search button
    if st.sidebar.button("🔍 Build Dashboard", type="primary"):
        if search_query:
            with st.spinner("Fetching tweets and analysing..."):
                # Convert dates to datetime objects
                start_date = (
                    datetime.combine(filters["start_date"], datetime.min.time())
                    if filters["start_date"]
                    else None
                )
                end_date = (
                    datetime.combine(filters["end_date"], datetime.max.time())
                    if filters["end_date"]
                    else None
                )

                # Fetch tweets using Twitter API v2
                tweets_data = None
                if search_type == "Username":
                    tweets_data = st.session_state.twitter_client.get_user_tweets(
                        username=search_query,
                        max_tweets=tweet_limit,
                        start_time=start_date,
                        end_time=end_date,
                    )
                else:
                    # Check if it's a hashtag or keyword
                    if search_query.startswith("#"):
                        tweets_data = (
                            st.session_state.twitter_client.search_tweets_by_hashtag(
                                hashtag=search_query,
                                max_tweets=tweet_limit,
                                start_time=start_date,
                                end_time=end_date,
                            )
                        )
                    else:
                        tweets_data = (
                            st.session_state.twitter_client.search_tweets_by_keyword(
                                keyword=search_query,
                                max_tweets=tweet_limit,
                                start_time=start_date,
                                end_time=end_date,
                            )
                        )

                if tweets_data is not None and not tweets_data.empty:
                    # Process the data
                    processed_data = (
                        st.session_state.data_processor.process_tweets_dataframe(
                            tweets_data
                        )
                    )

                    if processed_data is not None and not processed_data.empty:
                        # Apply advanced filters
                        filtered_data = apply_filters_to_data(processed_data, filters)

                        if filtered_data is not None and not filtered_data.empty:
                            # Perform analysis based on selected type
                            sentiment_results = None
                            emotion_results = None
                            lime_results = None
                            shap_results = None
                            final_data = filtered_data

                            # Sentiment analysis
                            if analysis_type in [
                                "Sentiment Only",
                                "Both Sentiment & Emotion",
                            ]:
                                if sentiment_model_type == "DistilBERT (Recommended)":
                                    if st.session_state.sentiment_model:
                                        # Use DistilBERT for sentiment analysis
                                        sentiment_df = st.session_state.sentiment_model.predict_dataframe(
                                            filtered_data
                                        )
                                        sentiment_results = st.session_state.sentiment_model.get_sentiment_distribution(
                                            sentiment_df
                                        )
                                        final_data = sentiment_df
                                    else:
                                        create_warning_message(
                                            "DistilBERT model not loaded. Please load it first."
                                        )
                                        return
                                else:
                                    # Use legacy TF-IDF/K-means model
                                    (
                                        stopwords_model,
                                        stemmer_model,
                                        vectorizer,
                                        kmeans,
                                    ) = load_legacy_models()

                                    if all(
                                        model is not None
                                        for model in [
                                            stopwords_model,
                                            stemmer_model,
                                            vectorizer,
                                            kmeans,
                                        ]
                                    ):
                                        sentiment_results = sentiment_predict_legacy(
                                            filtered_data,
                                            stopwords_model,
                                            stemmer_model,
                                            vectorizer,
                                            kmeans,
                                        )
                                    else:
                                        create_error_message(
                                            "Failed to load legacy sentiment analysis models"
                                        )
                                        return

                            # Emotion analysis
                            if analysis_type in [
                                "Emotion Only",
                                "Both Sentiment & Emotion",
                            ]:
                                if st.session_state.emotion_model:
                                    # Use GoEmotions for emotion analysis
                                    emotion_df = st.session_state.emotion_model.predict_dataframe(
                                        final_data
                                    )
                                    emotion_results = st.session_state.emotion_model.get_emotion_distribution(
                                        emotion_df
                                    )
                                    final_data = emotion_df
                                else:
                                    create_warning_message(
                                        "GoEmotions model not loaded. Please load it first."
                                    )
                                    return

                            # LIME explanations
                            if enable_lime and st.session_state.lime_explainer:
                                with st.spinner("Generating LIME explanations..."):
                                    try:
                                        # Determine which model to explain
                                        model_to_explain = None
                                        model_type = "sentiment"

                                        if (
                                            analysis_type
                                            in [
                                                "Sentiment Only",
                                                "Both Sentiment & Emotion",
                                            ]
                                            and st.session_state.sentiment_model
                                        ):
                                            model_to_explain = (
                                                st.session_state.sentiment_model
                                            )
                                            model_type = "sentiment"
                                        elif (
                                            analysis_type == "Emotion Only"
                                            and st.session_state.emotion_model
                                        ):
                                            model_to_explain = (
                                                st.session_state.emotion_model
                                            )
                                            model_type = "emotion"

                                        if model_to_explain:
                                            lime_df = st.session_state.lime_explainer.explain_dataframe(
                                                final_data,
                                                model_to_explain,
                                                "text",
                                                model_type,
                                            )
                                            lime_results = st.session_state.lime_explainer.get_explanation_summary(
                                                lime_df
                                            )
                                            final_data = lime_df
                                        else:
                                            create_warning_message(
                                                "No suitable model found for LIME explanations"
                                            )
                                    except Exception as e:
                                        create_error_message(
                                            f"Error generating LIME explanations: {e}"
                                        )
                                        lime_results = None

                            # SHAP explanations
                            if enable_shap and st.session_state.shap_explainer:
                                with st.spinner("Generating SHAP explanations..."):
                                    try:
                                        # Determine which model to explain
                                        model_to_explain = None
                                        model_type = "sentiment"

                                        if (
                                            analysis_type
                                            in [
                                                "Sentiment Only",
                                                "Both Sentiment & Emotion",
                                            ]
                                            and st.session_state.sentiment_model
                                        ):
                                            model_to_explain = (
                                                st.session_state.sentiment_model
                                            )
                                            model_type = "sentiment"
                                        elif (
                                            analysis_type == "Emotion Only"
                                            and st.session_state.emotion_model
                                        ):
                                            model_to_explain = (
                                                st.session_state.emotion_model
                                            )
                                            model_type = "emotion"

                                        if model_to_explain:
                                            shap_df = st.session_state.shap_explainer.explain_dataframe(
                                                final_data,
                                                model_to_explain,
                                                "text",
                                                model_type,
                                            )
                                            shap_results = st.session_state.shap_explainer.get_explanation_summary(
                                                shap_df
                                            )
                                            final_data = shap_df
                                        else:
                                            create_warning_message(
                                                "No suitable model found for SHAP explanations"
                                            )
                                    except Exception as e:
                                        create_error_message(
                                            f"Error generating SHAP explanations: {e}"
                                        )
                                        shap_results = None

                            # Store results
                            st.session_state.tweets_data = processed_data
                            st.session_state.filtered_data = final_data
                            st.session_state.sentiment_results = sentiment_results
                            st.session_state.emotion_results = emotion_results
                            st.session_state.lime_results = lime_results
                            st.session_state.shap_results = shap_results
                            st.session_state.search_params = {
                                "type": search_type,
                                "query": search_query,
                                "limit": tweet_limit,
                                "filters": filters,
                                "analysis_type": analysis_type,
                                "sentiment_model_type": sentiment_model_type,
                                "enable_lime": enable_lime,
                                "enable_shap": enable_shap,
                            }

                            explainability_msg = ""
                            if enable_lime and enable_shap:
                                explainability_msg = " with LIME and SHAP explanations"
                            elif enable_lime:
                                explainability_msg = " with LIME explanations"
                            elif enable_shap:
                                explainability_msg = " with SHAP explanations"

                            create_success_message(
                                f"Successfully analysed {len(final_data)} tweets using {analysis_type}{explainability_msg}!"
                            )
                        else:
                            create_warning_message(
                                "No tweets match the current filter criteria"
                            )
                    else:
                        create_warning_message("No tweets found after processing")
                else:
                    create_warning_message(
                        "No tweets found for the given search criteria"
                    )
        else:
            create_warning_message("Please enter a search query")

    # Display results if data is available
    if st.session_state.tweets_data is not None and (
        st.session_state.sentiment_results is not None
        or st.session_state.emotion_results is not None
    ):
        tweets_data = st.session_state.tweets_data
        filtered_data = st.session_state.filtered_data
        sentiment_results = st.session_state.sentiment_results
        emotion_results = st.session_state.emotion_results
        lime_results = st.session_state.lime_results
        shap_results = st.session_state.shap_results
        search_params = st.session_state.search_params

        # Show search parameters and filters
        with st.expander("🔍 Search Parameters & Filters"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.write(f"**Search Type:** {search_params['type']}")
                st.write(f"**Query:** {search_params['query']}")
                st.write(f"**Tweet Limit:** {search_params['limit']}")
            with col2:
                st.write(f"**Original Tweets:** {len(tweets_data)}")
                st.write(f"**Filtered Tweets:** {len(filtered_data)}")
                reduction = (
                    ((len(tweets_data) - len(filtered_data)) / len(tweets_data) * 100)
                    if len(tweets_data) > 0
                    else 0
                )
                st.write(f"**Reduction:** {reduction:.1f}%")
            with col3:
                st.write(f"**Analysis Type:** {search_params['analysis_type']}")
                st.write(
                    f"**Sentiment Model:** {search_params['sentiment_model_type']}"
                )
                st.write(f"**LIME Enabled:** {search_params['enable_lime']}")
                st.write(f"**SHAP Enabled:** {search_params['enable_shap']}")

        # Filter summary
        create_filter_summary(filters)

        # Create tab navigation based on analysis type and explainability availability
        tabs = ["📊 Overview", "🗺️ Map", "📱 Tweet Feed"]

        if search_params["analysis_type"] in [
            "Sentiment Only",
            "Both Sentiment & Emotion",
        ]:
            tabs.append("🧠 Sentiment Analysis")

        if search_params["analysis_type"] in [
            "Emotion Only",
            "Both Sentiment & Emotion",
        ]:
            tabs.append("😊 Emotion Analysis")

        if search_params["enable_lime"] and lime_results is not None:
            tabs.append("🔍 LIME Explanations")
            tabs.append("🎯 Interactive LIME")

        if search_params["enable_shap"] and shap_results is not None:
            tabs.append("📊 SHAP Batch Analysis")
            tabs.append("🎯 Token Importance")
            tabs.append("📤 Export Plots")

        tabs.extend(["📈 Filter Analytics", "ℹ️ About & Ethics"])

        # Create tabs
        tab_objects = st.tabs(tabs)
        tab_idx = 0

        # Overview tab
        with tab_objects[tab_idx]:
            overview_tab(filtered_data, sentiment_results)
        tab_idx += 1

        # Map tab
        with tab_objects[tab_idx]:
            map_tab(filtered_data)
        tab_idx += 1

        # Tweet Feed tab
        with tab_objects[tab_idx]:
            tweet_feed_tab(filtered_data)
        tab_idx += 1

        # Sentiment Analysis tab
        if search_params["analysis_type"] in [
            "Sentiment Only",
            "Both Sentiment & Emotion",
        ]:
            with tab_objects[tab_idx]:
                create_sentiment_analysis_tab(filtered_data)
            tab_idx += 1

        # Emotion Analysis tab
        if search_params["analysis_type"] in [
            "Emotion Only",
            "Both Sentiment & Emotion",
        ]:
            with tab_objects[tab_idx]:
                create_emotion_analysis_tab(filtered_data)
            tab_idx += 1

        # LIME Explanations tab
        if search_params["enable_lime"] and lime_results is not None:
            with tab_objects[tab_idx]:
                create_lime_analysis_tab(filtered_data)
            tab_idx += 1

            # Interactive LIME tab
            with tab_objects[tab_idx]:
                create_interactive_explanation_tab(filtered_data)
            tab_idx += 1

        # SHAP Batch Analysis tab
        if search_params["enable_shap"] and shap_results is not None:
            with tab_objects[tab_idx]:
                create_shap_batch_analysis_tab(filtered_data)
            tab_idx += 1

            # Token Importance tab
            with tab_objects[tab_idx]:
                create_token_importance_visualization(filtered_data)
            tab_idx += 1

            # Export Plots tab
            with tab_objects[tab_idx]:
                create_export_summary_plots_tab(filtered_data)
            tab_idx += 1

        # Filter Analytics tab
        with tab_objects[tab_idx]:
            st.header("📈 Filter Analytics")

            # Geographic visualization
            st.subheader("🌍 Geographic Distribution")
            geo_fig = create_geographic_visualization(filtered_data, filters["region"])
            st.plotly_chart(geo_fig, use_container_width=True)

            # Date range visualization
            st.subheader("📅 Temporal Distribution")
            date_fig = create_date_range_visualization(filtered_data)
            st.plotly_chart(date_fig, use_container_width=True)

            # Language distribution
            st.subheader("🗣️ Language Distribution")
            lang_fig = create_language_distribution(filtered_data)
            st.plotly_chart(lang_fig, use_container_width=True)

            # Filter statistics
            create_filter_statistics_dashboard()

        # About & Ethics tab
        with tab_objects[tab_idx]:
            about_ethics_tab()

    else:
        # Welcome message when no data is loaded
        st.markdown("---")
        st.markdown("### 🚀 Welcome to the Emotion-Aware NLP Dashboard")
        st.markdown(
            """
        This dashboard allows you to analyse emotions and sentiment in social media posts using advanced NLP models with LIME and SHAP explainability.

        **To get started:**
        1. Choose your search type (Username or Keyword/Hashtag)
        2. Enter your search query
        3. Select the number of tweets to analyse
        4. Choose your analysis type (Sentiment, Emotion, or Both)
        5. Load the required models and explainers
        6. Configure advanced filters
        7. Enable LIME and/or SHAP explanations
        8. Click "Build Dashboard" to begin analysis

        **Analysis Types:**
        - **Sentiment Only**: Basic sentiment analysis (positive/negative/neutral)
        - **Emotion Only**: Fine-grained emotion classification (28 emotions)
        - **Both**: Complete analysis with sentiment and emotions

        **Models:**
        - **DistilBERT**: Transformer-based sentiment analysis (~87% accuracy)
        - **GoEmotions**: Fine-grained emotion classification (28 categories)
        - **LIME**: Local interpretable model-agnostic explanations
        - **SHAP**: SHapley Additive exPlanations for global understanding
        - **Legacy TF-IDF/K-means**: Traditional sentiment analysis (~72% accuracy)

        **Advanced Features:**
        - Real-time geographic filtering (9 regions)
        - Flexible date range filtering (presets + custom)
        - Multi-language support (12 languages)
        - Content filtering (engagement, length)
        - Multi-label emotion detection
        - Real-time filtering pipeline
        - LIME explainability for real-time explanations
        - SHAP explainability for batch analysis
        - Token importance visualizations
        - Export summary plots
        """
        )

        # API Configuration Status
        with st.expander("⚙️ API Configuration Status"):
            if validate_config():
                create_success_message("Configuration is valid")
            else:
                create_warning_message(
                    "Configuration issues detected. Please check your .env file."
                )

            # Show configuration status
            st.write("**Required Environment Variables:**")
            required_vars = ["TWITTER_BEARER_TOKEN"]
            for var in required_vars:
                if config["twitter_api"].get(var.lower()):
                    st.write(f"✅ {var}: Configured")
                else:
                    st.write(f"❌ {var}: Missing")

        # Model comparison
        with st.expander("⚖️ Model Comparison"):
            create_model_comparison_tab()

        # Emotion model comparison
        with st.expander("🎭 Emotion Model Comparison"):
            create_emotion_comparison_tab()

        # LIME comparison
        with st.expander("🔍 LIME Explainability"):
            create_lime_comparison_tab()

        # SHAP comparison
        with st.expander("📊 SHAP Explainability"):
            create_shap_comparison_tab()

        # Filter preview (if data available)
        if st.session_state.tweets_data is not None:
            st.markdown("### 👁️ Filter Preview")
            create_filter_preview(st.session_state.tweets_data, filters)

        # Sample data preview
        with st.expander("📊 Sample Analysis Preview"):
            st.markdown(
                """
            **Sample Sentiment Distribution (DistilBERT):**
            - Positive: 45%
            - Neutral: 35%
            - Negative: 20%

            **Sample Emotion Distribution (GoEmotions):**
            - Joy: 25%
            - Excitement: 15%
            - Gratitude: 10%
            - Love: 8%
            - Surprise: 7%
            - Others: 35%

            **Sample LIME Explanations:**
            - Avg Explanation Time: 2.5s
            - Avg Confidence: 0.85
            - Top Features: "amazing", "love", "great", "terrible", "hate"
            - Feature Importance: Word-level contributions

            **Sample SHAP Explanations:**
            - Avg Explanation Time: 15s
            - Avg Confidence: 0.92
            - Batch Analysis: Supported
            - Token Importance: Word-level SHAP values
            - Export Plots: HTML, PNG, SVG formats

            **Sample Engagement Metrics:**
            - Average Likes: 150
            - Average Retweets: 25
            - Average Replies: 10
            - Average Engagement: 35

            **Performance Metrics:**
            - Sentiment Inference Time: < 400ms per tweet
            - Emotion Inference Time: < 400ms per tweet
            - LIME Explanation Time: < 5s per tweet
            - SHAP Explanation Time: < 30s per tweet
            - Sentiment Accuracy: ~87%
            - Emotion Accuracy: ~85%
            - Multi-label Detection: Supported
            - Explainability: LIME + SHAP
            """
            )

    # Footer
    create_footer()


if __name__ == "__main__":
    main()
