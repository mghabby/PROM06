"""
Reusable Streamlit components for the dashboard
"""

from typing import Dict, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def create_header(title: str, subtitle: str = None) -> None:
    """Create a styled header"""
    st.title(f"🧠 {title}")
    if subtitle:
        st.markdown(f"**{subtitle}**")


def create_sidebar_header() -> None:
    """Create sidebar header with controls"""
    st.sidebar.header("🔧 Search Controls")


def create_search_controls() -> Tuple[str, str, int]:
    """Create search controls in sidebar"""
    # Search type selection
    search_type = st.sidebar.selectbox(
        "Select Search Type",
        ["Username", "Keyword"],
        index=1,
        help="Choose whether to search by username or keyword/hashtag",
    )

    # Search input
    if search_type == "Username":
        search_query = st.sidebar.text_input(
            "Enter Username",
            placeholder="e.g., elonmusk",
            help="Enter Twitter username without @ symbol",
        )
    else:
        search_query = st.sidebar.text_input(
            "Enter Keyword/Hashtag",
            placeholder="e.g., #AI, climate change",
            help="Enter keyword or hashtag to search",
        )

    # Tweet limit
    tweet_limit = st.sidebar.slider(
        "Number of Tweets",
        min_value=100,
        max_value=1000,
        value=500,
        step=100,
        help="Maximum number of tweets to fetch",
    )

    return search_type, search_query, tweet_limit


def create_summary_metrics(df: pd.DataFrame) -> None:
    """Create summary metrics row"""
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Total Tweets", len(df))

    with col2:
        avg_likes = df["nlikes"].mean()
        st.metric("Avg Likes", f"{avg_likes:,.0f}")

    with col3:
        avg_retweets = df["nretweets"].mean()
        st.metric("Avg Retweets", f"{avg_retweets:,.0f}")

    with col4:
        avg_replies = df["nreplies"].mean()
        st.metric("Avg Replies", f"{avg_replies:,.0f}")

    with col5:
        avg_engagement = df["engagement"].mean()
        st.metric("Avg Engagement", f"{avg_engagement:,.0f}")


def create_content_analysis_metrics(df: pd.DataFrame) -> None:
    """Create content analysis metrics"""
    col1, col2, col3 = st.columns(3)

    with col1:
        tweets_with_hash = df[df["hashtags"].apply(lambda x: len(x) > 0)].shape[0]
        hash_percentage = round(tweets_with_hash / len(df) * 100, 1)
        st.metric("Tweets with Hashtags", f"{hash_percentage}%")

    with col2:
        tweets_with_images = df[df["photos"].apply(lambda x: len(x) > 0)].shape[0]
        image_percentage = round(tweets_with_images / len(df) * 100, 1)
        st.metric("Tweets with Images", f"{image_percentage}%")

    with col3:
        tweets_with_videos = df[df["video"] == 1].shape[0]
        video_percentage = round(tweets_with_videos / len(df) * 100, 1)
        st.metric("Tweets with Videos", f"{video_percentage}%")


def create_sentiment_pie_chart(sentiment_dict: Dict[str, int]) -> go.Figure:
    """Create sentiment pie chart"""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=list(sentiment_dict.keys()),
                values=list(sentiment_dict.values()),
                hole=0.3,
                textinfo="label+percent",
                marker_colors=["#2E8B57", "#FFD700", "#DC143C"],  # Green, Gold, Red
            )
        ]
    )
    fig.update_layout(
        title_text="Sentiments of Tweets",
        title_x=0.5,
        title_y=0.1,
        font={"size": 16},
        showlegend=True,
    )
    return fig


def create_tweets_timeline_chart(df: pd.DataFrame) -> go.Figure:
    """Create tweets timeline chart"""
    timeline_data = df.groupby(by="date").count()

    fig = go.Figure(
        data=[
            go.Scatter(
                x=timeline_data.index,
                y=timeline_data["datetime"],
                mode="lines+markers",
                line={"color": "#1f77b4", "width": 3},
                marker={"size": 8},
            )
        ]
    )

    fig.update_layout(
        title={
            "text": "Tweets vs Days",
            "y": 0.9,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
        },
        yaxis={"title": "Number of Tweets"},
        xaxis={"title": "Date"},
        font={"size": 16},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return fig


def create_language_chart(df: pd.DataFrame) -> go.Figure:
    """Create language distribution chart"""
    try:
        # Load language mapping
        twtr_lang_df = pd.read_csv("twitter_languages.csv")
        twtr_lang_df = twtr_lang_df[["code", "name"]]

        tweets_lang_count = df.groupby(by="language").count()

        if "und" in tweets_lang_count.index:
            tweets_lang_count.drop("und", axis=0, inplace=True)

        tweets_lang_count = tweets_lang_count.sort_values(
            by="datetime", ascending=False
        )["datetime"]

        # Get top languages
        n_lang_to_include = min(6, tweets_lang_count.shape[0])
        tweets_lang_count_dic = tweets_lang_count[:n_lang_to_include].to_dict()

        if len(tweets_lang_count) > n_lang_to_include:
            tweets_lang_count_dic["Others"] = tweets_lang_count[
                n_lang_to_include:
            ].sum()

        def get_lang(lang_code):
            try:
                return list(twtr_lang_df.query("code==@lang_code")["name"])[0]
            except (KeyError, IndexError):
                return lang_code

        tweets_lang_count_dic = {
            get_lang(k): v for k, v in tweets_lang_count_dic.items()
        }

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=list(tweets_lang_count_dic.keys()),
                    values=list(tweets_lang_count_dic.values()),
                    hole=0.3,
                    textinfo="label+percent",
                )
            ]
        )

        fig.update_layout(
            title_text="Language Distribution of Tweets",
            title_x=0.5,
            title_y=0.1,
            font={"size": 16},
            showlegend=True,
        )

        return fig

    except Exception as e:
        st.error(f"Error creating language chart: {e}")
        return go.Figure()


def create_weekday_chart(df: pd.DataFrame) -> go.Figure:
    """Create weekday distribution chart"""
    weekday_tweets = df.groupby("day").count()["datetime"]
    weekday_tweets_dict = dict(
        zip(
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ],
            list(weekday_tweets),
        )
    )

    fig = go.Figure(
        data=[
            go.Bar(
                x=list(weekday_tweets_dict.values())[::-1],
                y=list(weekday_tweets_dict.keys())[::-1],
                width=0.6,
                orientation="h",
                text=list(weekday_tweets_dict.values())[::-1],
                textposition="inside",
                marker={
                    "color": "rgba(50, 171, 90, 0.6)",
                    "line": {"color": "rgba(50, 171, 90, 1.0)", "width": 1},
                },
            )
        ]
    )

    fig.update_layout(
        title_text="Distribution of Tweets - Weekdays",
        title_x=0.5,
        yaxis={"showgrid": False, "showline": False, "showticklabels": True},
        xaxis={
            "zeroline": False,
            "showline": False,
            "showticklabels": True,
            "showgrid": True,
        },
        font={"size": 16, "color": "#7f7f7f"},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return fig


def create_hourly_chart(df: pd.DataFrame) -> go.Figure:
    """Create hourly distribution chart"""
    hour_tweets_dict = dict(zip(range(24), df.groupby("hour").count()["datetime"]))

    fig = go.Figure(
        data=[
            go.Scatter(
                x=list(hour_tweets_dict.keys()),
                y=list(hour_tweets_dict.values()),
                mode="lines+markers",
                line={"color": "#ff7f0e", "width": 3},
                marker={"size": 8},
            )
        ]
    )

    fig.update_layout(
        title={
            "text": "Tweets VS Hours",
            "y": 0.9,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
        },
        yaxis={"title": "Number of Tweets"},
        xaxis={
            "title": "Hours (12 am - 11 pm)",
            "dtick": True,
            "tickvals": list(range(24)),
        },
        font={"size": 16},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return fig


def create_hashtag_chart(df: pd.DataFrame) -> go.Figure:
    """Create hashtag frequency chart"""
    try:
        df_hashtags = df.explode("hashtags").reset_index()
        df_hashtags = df_hashtags.replace({"hashtags": {"nan": pd.NA}}).dropna(
            subset=["hashtags"]
        )
        hashtags_freq = (
            df_hashtags.groupby("hashtags")
            .count()
            .sort_values("datetime")
            .tail(10)["datetime"]
        )

        fig = go.Figure(
            data=[
                go.Bar(
                    x=hashtags_freq,
                    y=hashtags_freq.index,
                    width=0.6,
                    orientation="h",
                    text=hashtags_freq,
                    textposition="outside",
                    textangle=0,
                    marker={
                        "color": "rgba(31, 119, 180, 0.6)",
                        "line": {"color": "rgba(31, 119, 180, 1.0)", "width": 1},
                    },
                )
            ]
        )

        fig.update_layout(
            title_text="Frequency of Hashtags Used",
            title_x=0.5,
            yaxis={"showgrid": False, "showline": False, "showticklabels": True},
            xaxis={
                "zeroline": False,
                "showline": False,
                "showticklabels": True,
                "showgrid": True,
            },
            font={"size": 16},
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )

        return fig

    except Exception as e:
        st.error(f"Error creating hashtag chart: {e}")
        return go.Figure()


def create_engagement_chart(df: pd.DataFrame) -> go.Figure:
    """Create engagement analysis chart"""
    try:
        # Calculate engagement metrics
        engagement_data = (
            df.groupby("date")
            .agg(
                {
                    "nlikes": "mean",
                    "nretweets": "mean",
                    "nreplies": "mean",
                    "engagement": "mean",
                }
            )
            .reset_index()
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=engagement_data["date"],
                y=engagement_data["nlikes"],
                mode="lines+markers",
                name="Likes",
                line={"color": "#1f77b4"},
            )
        )

        fig.add_trace(
            go.Scatter(
                x=engagement_data["date"],
                y=engagement_data["nretweets"],
                mode="lines+markers",
                name="Retweets",
                line={"color": "#ff7f0e"},
            )
        )

        fig.add_trace(
            go.Scatter(
                x=engagement_data["date"],
                y=engagement_data["nreplies"],
                mode="lines+markers",
                name="Replies",
                line={"color": "#2ca02c"},
            )
        )

        fig.update_layout(
            title="Average Engagement Over Time",
            xaxis_title="Date",
            yaxis_title="Average Count",
            font={"size": 16},
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )

        return fig

    except Exception as e:
        st.error(f"Error creating engagement chart: {e}")
        return go.Figure()


def create_tweet_feed(df: pd.DataFrame, max_tweets: int = 20) -> None:
    """Create a tweet feed display"""
    st.subheader("📱 Recent Tweets")

    # Sort by date and get most recent tweets
    recent_tweets = df.sort_values("datetime", ascending=False).head(max_tweets)

    for idx, row in recent_tweets.iterrows():
        with st.container():
            st.markdown(f"**Tweet {idx + 1}**")
            st.markdown(f"📅 {row['datetime'].strftime('%Y-%m-%d %H:%M')}")
            st.markdown(f"💬 {row['tweet']}")

            # Engagement metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("👍", row["nlikes"])
            with col2:
                st.metric("🔄", row["nretweets"])
            with col3:
                st.metric("💬", row["nreplies"])
            with col4:
                st.metric("📊", row["engagement"])

            st.markdown("---")


def create_footer() -> None:
    """Create footer"""
    st.markdown("---")
    st.markdown(
        "**Real-Time Social Media Emotion & Sentiment Dashboard** | "
        "MSc Research Project by Mina R.R. Ghabrial | "
        "[GitHub Repository](https://github.com/mina-ghabrial/emotion-aware-nlp-dashboard)"
    )


def create_error_message(message: str) -> None:
    """Create styled error message"""
    st.error(f"❌ {message}")


def create_success_message(message: str) -> None:
    """Create styled success message"""
    st.success(f"✅ {message}")


def create_warning_message(message: str) -> None:
    """Create styled warning message"""
    st.warning(f"⚠️ {message}")


def create_info_message(message: str) -> None:
    """Create styled info message"""
    st.info(f"ℹ️ {message}")
