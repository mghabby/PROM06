"""
Basic Emotion Insights Dashboard
Clean, minimal MVP - just keyword + date → 10 English tweets
"""

import datetime as dt
from zoneinfo import ZoneInfo
import pandas as pd
import streamlit as st
import os
import tweepy
from typing import Optional

# Clean white page config
st.set_page_config(
    page_title="Emotion Insights - Basic",
    page_icon="🧠",
    layout="centered"
)

# GOV.UK-style clean white styling
st.markdown("""
<style>
/* Clean white background, generous spacing */
html, body, .block-container { 
    background: #ffffff !important; 
    font-family: "GDS Transport", Arial, sans-serif;
}
.block-container { 
    padding-top: 2rem; 
    padding-bottom: 4rem; 
    max-width: 800px; 
}
h1 { 
    font-weight: 700; 
    color: #0b0c0c;
    margin-bottom: 1rem;
}
h2 { 
    font-weight: 600; 
    color: #0b0c0c;
    margin-top: 2rem;
    margin-bottom: 1rem;
}
.stTextInput > div > div > input {
    border: 2px solid #0b0c0c;
    border-radius: 0;
    padding: 8px 12px;
    font-size: 16px;
}
.stDateInput > div > div > input {
    border: 2px solid #0b0c0c;
    border-radius: 0;
    padding: 8px 12px;
    font-size: 16px;
}
.stButton > button {
    background-color: #1d70b8;
    color: white;
    border: none;
    border-radius: 0;
    padding: 12px 24px;
    font-size: 16px;
    font-weight: 600;
}
.stButton > button:hover {
    background-color: #0b0c0c;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 Emotion Insights - Basic")
st.markdown("**Clean, simple emotion analysis of social media posts**")

# Input section
st.markdown("### Search Parameters")
keyword = st.text_input(
    "Keyword or hashtag", 
    placeholder="e.g. tesla, #rugbypass, climate change",
    help="Enter any keyword or hashtag to search for"
)

chosen_date = st.date_input(
    "Date", 
    value=dt.date.today(),
    help="Select the date to search tweets from"
)

search_button = st.button("🔍 Search Tweets", type="primary")

# Helper function to get day bounds in Europe/London timezone
def get_day_bounds(date: dt.date):
    """Convert date to start/end of day in Europe/London timezone"""
    tz = ZoneInfo("Europe/London")
    start = dt.datetime(date.year, date.month, date.day, 0, 0, 0, tzinfo=tz)
    end = dt.datetime(date.year, date.month, date.day, 23, 59, 59, tzinfo=tz)
    return start, end

# Simple Twitter client
def fetch_tweets(keyword: str, date: dt.date) -> pd.DataFrame:
    """Fetch up to 10 English tweets for the given keyword and date"""
    
    # Get Twitter API credentials
    bearer_token = os.environ.get("TWITTER_BEARER_TOKEN")
    if not bearer_token:
        st.error("Twitter API credentials not configured")
        return pd.DataFrame()
    
    try:
        # Initialize Twitter client
        client = tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=False)
        
        # Get day bounds
        start_time, end_time = get_day_bounds(date)
        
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
            return pd.DataFrame()
        
        # Convert to DataFrame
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
        
        df = pd.DataFrame(tweets)
        
        # Double-check English filter (defensive)
        if 'lang' in df.columns:
            df = df[df['lang'].str.lower() == 'en']
        
        # Limit to 10 tweets
        return df.head(10)
        
    except tweepy.TooManyRequests:
        st.error("Rate limited by Twitter API. Please try again later.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error fetching tweets: {str(e)}")
        return pd.DataFrame()

# Main execution
if search_button:
    if not keyword.strip():
        st.warning("Please enter a keyword or hashtag to search for.")
    else:
        with st.spinner("Fetching tweets..."):
            df = fetch_tweets(keyword.strip(), chosen_date)
        
        if df.empty:
            st.info(f"No English tweets found for '{keyword}' on {chosen_date.strftime('%B %d, %Y')}.")
            st.markdown("**Try:**")
            st.markdown("- A different keyword")
            st.markdown("- A different date")
            st.markdown("- A more popular topic")
        else:
            # Summary metrics
            total_tweets = len(df)
            total_likes = df['likes'].sum()
            total_retweets = df['retweets'].sum()
            total_replies = df['replies'].sum()
            total_engagement = df['engagement'].sum()
            
            st.markdown("### 📊 Summary")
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
            for i, row in df.iterrows():
                # Format timestamp
                timestamp = row['created_at'].strftime('%H:%M on %B %d, %Y')
                
                # Create tweet card
                st.markdown(f"""
                <div style="
                    border: 1px solid #ddd;
                    border-radius: 8px;
                    padding: 16px;
                    margin-bottom: 16px;
                    background-color: #f8f9fa;
                ">
                    <div style="font-size: 14px; color: #666; margin-bottom: 8px;">
                        {timestamp}
                    </div>
                    <div style="font-size: 16px; line-height: 1.5; margin-bottom: 12px;">
                        {row['text']}
                    </div>
                    <div style="font-size: 14px; color: #666;">
                        ❤️ {row['likes']} • 🔄 {row['retweets']} • 💬 {row['replies']} • 📊 {row['engagement']} total
                    </div>
                </div>
                """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("**Simple, clean, reliable.** No complex features, just keyword + date → tweets.")

def main():
    """Main function for the basic dashboard"""
    pass  # All the code above runs when the module is imported
