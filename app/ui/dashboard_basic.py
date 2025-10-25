"""
Minimal Social Media Analysis Dashboard
Clean, simple, reliable - just keyword + date → tweets
"""

import streamlit as st
import pandas as pd
import tweepy
import os
from datetime import datetime, date, timezone
from typing import Optional, List, Dict, Any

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
    
    /* Clean metrics */
    .metric-container {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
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
</style>
""", unsafe_allow_html=True)

def get_twitter_client() -> Optional[tweepy.Client]:
    """Initialize Twitter client with bearer token"""
    bearer_token = os.environ.get("TWITTER_BEARER_TOKEN")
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
        
    except tweepy.TooManyRequests:
        raise Exception("Rate limited by Twitter API. Please try again later.")
    except Exception as e:
        raise Exception(f"Error searching tweets: {str(e)}")

def display_tweet_card(tweet: Dict[str, Any]) -> None:
    """Display a single tweet in a clean card format"""
    # Format timestamp
    timestamp = tweet['created_at'].strftime('%H:%M on %B %d, %Y')
    
    # Create tweet card
    st.markdown(f"""
    <div class="tweet-card">
        <div class="tweet-meta">{timestamp}</div>
        <div class="tweet-text">{tweet['text']}</div>
        <div class="tweet-stats">
            <span>❤️ {tweet['likes']}</span>
            <span>🔄 {tweet['retweets']}</span>
            <span>💬 {tweet['replies']}</span>
            <span>📊 {tweet['engagement']} total</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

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
    search_button = st.button("🔍 Search Tweets", type="primary")
    
    # Main logic
    if search_button:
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
                        # Display summary metrics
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
                        for tweet in tweets:
                            display_tweet_card(tweet)
                            
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Footer
    st.markdown("---")
    st.markdown("**Simple, clean, reliable.** No complex features, just keyword + date → tweets.")

if __name__ == "__main__":
    main()