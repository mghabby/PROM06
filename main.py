"""
Main entry point for Social Media Analysis Dashboard
Completely self-contained, minimal implementation
"""

import streamlit as st
import pandas as pd
import tweepy
import os
from datetime import datetime, date, timezone
from typing import Optional, List, Dict, Any, Tuple
from collections import Counter

# Page configuration
st.set_page_config(
    page_title="Social Media Analysis",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Clean white styling
st.markdown("""
<style>
    /* Clean white background */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 800px;
    }
    
    /* Clean typography */
    h1 {
        color: #0b0c0c;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    
    h2 {
        color: #0b0c0c;
        font-weight: 600;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    
    /* Clean inputs */
    .stTextInput > div > div > input {
        border: 2px solid #0b0c0c;
        border-radius: 4px;
        padding: 8px 12px;
        font-size: 16px;
    }
    
    .stDateInput > div > div > input {
        border: 2px solid #0b0c0c;
        border-radius: 4px;
        padding: 8px 12px;
        font-size: 16px;
    }
    
    /* Clean button */
    .stButton > button {
        background-color: #1d70b8;
        color: white;
        border: none;
        border-radius: 4px;
        padding: 12px 24px;
        font-size: 16px;
        font-weight: 600;
        width: 100%;
    }
    
    .stButton > button:hover {
        background-color: #0b0c0c;
    }
    
    /* Clean tweet cards */
    .tweet-card {
        background-color: #ffffff;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 16px;
        margin: 16px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .tweet-text {
        font-size: 16px;
        line-height: 1.5;
        margin-bottom: 12px;
        color: #0b0c0c;
    }
    
    .tweet-meta {
        font-size: 14px;
        color: #666;
        margin-bottom: 8px;
    }
    
    .tweet-stats {
        font-size: 14px;
        color: #666;
        display: flex;
        gap: 16px;
    }
    
    /* Sentiment badges */
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 8px;
    }
    .badge-pos {
        background: #e9f7ef;
        color: #1e7d35;
        border: 1px solid #bfe3cb;
    }
    .badge-neu {
        background: #f4f5f7;
        color: #444;
        border: 1px solid #e1e3e7;
    }
    .badge-neg {
        background: #fdecea;
        color: #a22020;
        border: 1px solid #f5c2c0;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Minimal transformer sentiment (always on, batch of 10) ----------
@st.cache_resource(show_spinner=False)
def _load_sentiment_pipe():
    """
    Lazy-load a lightweight, Twitter-tuned sentiment pipeline.
    Returns None if transformers/torch aren't available (keeps app working).
    """
    try:
        from transformers import pipeline
        # This model outputs negative/neutral/positive for tweets
        model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        return pipeline("sentiment-analysis", model=model_name, device=-1)
    except Exception:
        return None  # graceful: app continues without analysis

def predict_sentiments(texts: List[str]) -> Tuple[List[str], List[float]]:
    """
    Batch-predict sentiments for a list of texts.
    Returns two lists: labels in {'positive','neutral','negative'} and confidences.
    Falls back to 'neutral' if the model isn't available.
    """
    pipe = _load_sentiment_pipe()
    if pipe is None:
        n = len(texts)
        return (["neutral"] * n, [0.0] * n)

    outputs = pipe(texts, truncation=True)
    labels, scores = [], []
    for o in outputs:
        lab = o.get("label", "").lower()
        # Normalise any older LABEL_0/1/2 formats if ever encountered
        mapping = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}
        lab = mapping.get(lab, lab)
        if lab not in {"positive", "neutral", "negative"}:
            lab = "neutral"
        labels.append(lab)
        scores.append(float(o.get("score", 0.0)))
    return labels, scores

def get_twitter_client() -> Optional[tweepy.Client]:
    """Initialize Twitter client with bearer token"""
    bearer_token = os.environ.get("TWITTER_BEARER_TOKEN", "").strip()
    if not bearer_token:
        return None
    
    try:
        client = tweepy.Client(
            bearer_token=bearer_token,
            wait_on_rate_limit=False
        )
        return client
    except Exception:
        return None

def search_tweets(client: tweepy.Client, keyword: str, search_date: date) -> List[Dict[str, Any]]:
    """Search for tweets on a specific date"""
    try:
        # Convert date to UTC timezone
        start_time = datetime.combine(search_date, datetime.min.time()).replace(tzinfo=timezone.utc)
        end_time = datetime.combine(search_date, datetime.max.time()).replace(tzinfo=timezone.utc)
        
        # Build query - English tweets only, no retweets
        query = f'({keyword}) lang:en -is:retweet'
        
        # Search tweets
        response = client.search_recent_tweets(
            query=query,
            start_time=start_time,
            end_time=end_time,
            max_results=10,
            tweet_fields=['created_at', 'lang', 'public_metrics']
        )
        
        if not response.data:
            return []
        
        # Process tweets
        tweets = []
        for tweet in response.data:
            metrics = tweet.public_metrics or {}
            tweets.append({
                'id': tweet.id,
                'text': tweet.text,
                'created_at': tweet.created_at,
                'lang': tweet.lang,
                'likes': metrics.get('like_count', 0),
                'retweets': metrics.get('retweet_count', 0),
                'replies': metrics.get('reply_count', 0),
                'engagement': metrics.get('like_count', 0) + metrics.get('retweet_count', 0) + metrics.get('reply_count', 0)
            })
        
        # Filter for English only (defensive)
        tweets = [t for t in tweets if t['lang'].lower() == 'en']
        
        return tweets[:10]  # Limit to 10
        
    except tweepy.TooManyRequests as e:
        # Extract retry-after time if available
        retry_after = 900  # Default 15 minutes
        if hasattr(e, 'response') and e.response and 'retry-after' in e.response.headers:
            retry_after = int(e.response.headers['retry-after'])
        
        minutes = retry_after // 60
        seconds = retry_after % 60
        
        if minutes > 0:
            raise Exception(f"Rate limited by Twitter API. Please try again in {minutes} minutes and {seconds} seconds.")
        else:
            raise Exception(f"Rate limited by Twitter API. Please try again in {seconds} seconds.")
    except Exception as e:
        raise Exception(f"Error searching tweets: {str(e)}")

def get_demo_tweets() -> List[Dict[str, Any]]:
    """Get sample demo tweets for when API is rate limited"""
    return [
        {
            'id': 'demo_1',
            'text': 'Just had an amazing experience with Tesla\'s new autopilot feature! The technology is incredible and makes driving so much safer. #Tesla #Autopilot',
            'created_at': datetime.now().replace(hour=14, minute=30),
            'lang': 'en',
            'likes': 45,
            'retweets': 12,
            'replies': 8,
            'engagement': 65
        },
        {
            'id': 'demo_2', 
            'text': 'Climate change is real and we need to act now. Every small action counts - from recycling to using public transport. #ClimateChange #Environment',
            'created_at': datetime.now().replace(hour=11, minute=15),
            'lang': 'en',
            'likes': 89,
            'retweets': 23,
            'replies': 15,
            'engagement': 127
        },
        {
            'id': 'demo_3',
            'text': 'Football match was incredible today! The team played with such passion and determination. Can\'t wait for the next game! #Football #Sports',
            'created_at': datetime.now().replace(hour=16, minute=45),
            'lang': 'en',
            'likes': 67,
            'retweets': 18,
            'replies': 11,
            'engagement': 96
        },
        {
            'id': 'demo_4',
            'text': 'Working from home has its challenges but also great benefits. Productivity is up and I get to spend more time with family. #WorkFromHome #Productivity',
            'created_at': datetime.now().replace(hour=9, minute=20),
            'lang': 'en',
            'likes': 34,
            'retweets': 7,
            'replies': 5,
            'engagement': 46
        },
        {
            'id': 'demo_5',
            'text': 'Technology is advancing so rapidly! AI and machine learning are transforming industries at an unprecedented pace. Exciting times ahead! #AI #Technology',
            'created_at': datetime.now().replace(hour=13, minute=10),
            'lang': 'en',
            'likes': 78,
            'retweets': 19,
            'replies': 12,
            'engagement': 109
        }
    ]

def display_tweet_card(tweet: Dict[str, Any]) -> None:
    """Display a single tweet in a clean card format"""
    # Format timestamp
    timestamp = tweet['created_at'].strftime('%H:%M on %B %d, %Y')
    
    # Get sentiment badge if available
    sentiment_badge = ""
    if 'sentiment' in tweet and 'sentiment_conf' in tweet:
        label = (tweet.get("sentiment") or "neutral").lower()
        score = float(tweet.get("sentiment_conf", 0.0))
        klass = "badge-neu"
        if label == "positive": klass = "badge-pos"
        elif label == "negative": klass = "badge-neg"
        sentiment_badge = f'<span class="badge {klass}">{label.capitalize()} · {score:.2f}</span>'
    
    # Create tweet card
    st.markdown(f"""
    <div class="tweet-card">
        <div class="tweet-meta">{timestamp}</div>
        {sentiment_badge}
        <div class="tweet-text">{tweet['text']}</div>
        <div class="tweet-stats">
            <span>❤️ {tweet['likes']}</span>
            <span>🔄 {tweet['retweets']}</span>
            <span>💬 {tweet['replies']}</span>
            <span>📊 {tweet['engagement']} total</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Main application
def main():
    """Main application"""
    
    # Header
    st.title("📊 Social Media Analysis")
    st.markdown("**Simple, clean analysis of social media posts**")
    
    # Input section
    st.markdown("### Search Parameters")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        keyword = st.text_input(
            "Keyword or hashtag",
            placeholder="e.g. tesla, #rugbypass, climate change",
            help="Enter any keyword or hashtag to search for"
        )
    
    with col2:
        search_date = st.date_input(
            "Date",
            value=date.today(),
            help="Select the date to search tweets from"
        )
    
    # Search button
    col1, col2 = st.columns([1, 1])
    with col1:
        search_button = st.button("🔍 Search Tweets", type="primary")
    with col2:
        demo_button = st.button("📊 Try Demo Data", help="See sample data when API is rate limited")
    
    # Main logic
    if demo_button:
        # Show demo data
        st.info("📊 **Demo Mode** - Showing sample data")
        tweets = get_demo_tweets()
        
        # Convert to DataFrame for sentiment analysis
        df = pd.DataFrame(tweets)
        
        # ----- Simple sentiment analysis (Distil/BERT via pipeline) -----
        if not df.empty and "text" in df.columns:
            with st.spinner("Analyzing sentiment..."):
                labs, confs = predict_sentiments(df["text"].astype(str).tolist())
                df["sentiment"] = labs
                df["sentiment_conf"] = confs

            # Counts for summary + chart
            counts = Counter(labs)
            pos, neu, neg = counts.get("positive", 0), counts.get("neutral", 0), counts.get("negative", 0)

            # Display summary metrics
            st.markdown("### 📈 Summary")
            
            col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
            with col1:
                st.metric("Tweets", len(df))
            with col2:
                st.metric("Likes", int(df.get("likes", 0).sum() if "likes" in df else 0))
            with col3:
                st.metric("Retweets", int(df.get("retweets", 0).sum() if "retweets" in df else 0))
            with col4:
                st.metric("Replies", int(df.get("replies", 0).sum() if "replies" in df else 0))
            with col5:
                st.metric("Positive", pos)
            with col6:
                st.metric("Neutral", neu)
            with col7:
                st.metric("Negative", neg)

            # Simple bar chart of sentiment distribution
            st.caption("Sentiment distribution")
            chart_df = pd.DataFrame(
                {"sentiment": ["positive","neutral","negative"], "count": [pos, neu, neg]}
            ).set_index("sentiment")
            st.bar_chart(chart_df)
        else:
            # Fallback to original metrics if sentiment fails
            total_tweets = len(tweets)
            total_likes = sum(t['likes'] for t in tweets)
            total_retweets = sum(t['retweets'] for t in tweets)
            total_replies = sum(t['replies'] for t in tweets)
            total_engagement = sum(t['engagement'] for t in tweets)
            
            st.markdown("### 📈 Summary")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Tweets", total_tweets)
            with col2:
                st.metric("Likes", total_likes)
            with col3:
                st.metric("Retweets", total_retweets)
            with col4:
                st.metric("Replies", total_replies)
            with col5:
                st.metric("Total Engagement", total_engagement)
        
        # Display tweets
        st.markdown("### 📝 Sample Tweets")
        if not df.empty and "sentiment" in df.columns:
            # Use DataFrame with sentiment data
            for _, row in df.iterrows():
                tweet_dict = row.to_dict()
                display_tweet_card(tweet_dict)
        else:
            # Fallback to original tweets
            for tweet in tweets:
                display_tweet_card(tweet)
    
    elif search_button:
        if not keyword.strip():
            st.warning("Please enter a keyword or hashtag to search for.")
        else:
            # Check Twitter client
            client = get_twitter_client()
            if not client:
                st.error("Twitter API credentials not configured. Please set TWITTER_BEARER_TOKEN.")
                return
            
            # Search tweets
            with st.spinner("Searching for tweets..."):
                try:
                    tweets = search_tweets(client, keyword.strip(), search_date)
                    
                    if not tweets:
                        st.info(f"No English tweets found for '{keyword}' on {search_date.strftime('%B %d, %Y')}.")
                        st.markdown("**Try:**")
                        st.markdown("- A different keyword")
                        st.markdown("- A different date")
                        st.markdown("- A more popular topic")
                    else:
                        # Convert to DataFrame for sentiment analysis
                        df = pd.DataFrame(tweets)
                        
                        # ----- Simple sentiment analysis (Distil/BERT via pipeline) -----
                        if not df.empty and "text" in df.columns:
                            with st.spinner("Analyzing sentiment..."):
                                labs, confs = predict_sentiments(df["text"].astype(str).tolist())
                                df["sentiment"] = labs
                                df["sentiment_conf"] = confs

                            # Counts for summary + chart
                            counts = Counter(labs)
                            pos, neu, neg = counts.get("positive", 0), counts.get("neutral", 0), counts.get("negative", 0)

                            # Display summary metrics
                            st.markdown("### 📈 Summary")
                            
                            col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
                            with col1:
                                st.metric("Tweets", len(df))
                            with col2:
                                st.metric("Likes", int(df.get("likes", 0).sum() if "likes" in df else 0))
                            with col3:
                                st.metric("Retweets", int(df.get("retweets", 0).sum() if "retweets" in df else 0))
                            with col4:
                                st.metric("Replies", int(df.get("replies", 0).sum() if "replies" in df else 0))
                            with col5:
                                st.metric("Positive", pos)
                            with col6:
                                st.metric("Neutral", neu)
                            with col7:
                                st.metric("Negative", neg)

                            # Simple bar chart of sentiment distribution
                            st.caption("Sentiment distribution")
                            chart_df = pd.DataFrame(
                                {"sentiment": ["positive","neutral","negative"], "count": [pos, neu, neg]}
                            ).set_index("sentiment")
                            st.bar_chart(chart_df)
                        else:
                            # Fallback to original metrics if sentiment fails
                            total_tweets = len(tweets)
                            total_likes = sum(t['likes'] for t in tweets)
                            total_retweets = sum(t['retweets'] for t in tweets)
                            total_replies = sum(t['replies'] for t in tweets)
                            total_engagement = sum(t['engagement'] for t in tweets)
                            
                            st.markdown("### 📈 Summary")
                            
                            col1, col2, col3, col4, col5 = st.columns(5)
                            with col1:
                                st.metric("Tweets", total_tweets)
                            with col2:
                                st.metric("Likes", total_likes)
                            with col3:
                                st.metric("Retweets", total_retweets)
                            with col4:
                                st.metric("Replies", total_replies)
                            with col5:
                                st.metric("Total Engagement", total_engagement)
                        
                        # Display tweets
                        st.markdown("### 📝 Tweets")
                        if not df.empty and "sentiment" in df.columns:
                            # Use DataFrame with sentiment data
                            for _, row in df.iterrows():
                                tweet_dict = row.to_dict()
                                display_tweet_card(tweet_dict)
                        else:
                            # Fallback to original tweets
                            for tweet in tweets:
                                display_tweet_card(tweet)
                            
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    
                    # Show helpful tips for rate limiting
                    if "Rate limited" in str(e):
                        st.info("**💡 Tips for avoiding rate limits:**")
                        st.markdown("- Try searching for more popular topics (e.g., 'tesla', 'climate', 'football')")
                        st.markdown("- Use broader date ranges (try yesterday or today)")
                        st.markdown("- Wait a few minutes between searches")
                        st.markdown("- Rate limits reset every 15 minutes")
    
    # Footer
    st.markdown("---")
    st.markdown("**Simple, clean, reliable.** No complex features, just keyword + date → tweets.")

if __name__ == "__main__":
    main()