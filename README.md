---
title: Emotion Insights AI
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: docker
pinned: false
license: mit
---

# 🧠 Emotion-Aware NLP Dashboard

A clean, minimal Streamlit dashboard for real-time emotion and sentiment analysis of social media posts using Twitter/X API v2.

## ✨ Features

- **Real-time Twitter data** via API v2 with rate limit handling
- **Sentiment analysis** using `cardiffnlp/twitter-roberta-base-sentiment-latest`
- **Emotion detection** using `SamLowe/roberta-base-go_emotions` (28 emotions)
- **Smart caching** with 15-minute results cache and live data fallback
- **Geographic analysis** with country-level emotion mapping
- **CRAWL design** with dark theme and emotion-aware color palette

## 🚀 Quick Start

1. **Set up Twitter API credentials**:
   - Get a Bearer Token from [Twitter Developer Portal](https://developer.twitter.com/)
   - Add `TWITTER_BEARER_TOKEN` to your environment variables

2. **Run locally**:
   ```bash
   pip install -r requirements.txt
   streamlit run main.py
   ```

3. **Deploy to Hugging Face Spaces**:
   - Fork this repository
   - Create a new Space with Docker
   - Add your `TWITTER_BEARER_TOKEN` in Space settings
   - Deploy!

## 🏗️ Architecture

```
app/
├── ui/
│   ├── app.py          # Main Streamlit application
│   └── theme.py        # CRAWL theme & color palette
├── services/
│   ├── twitter.py      # Twitter API v2 service
│   └── cache.py        # Caching & rate limit handling
├── nlp/
│   ├── sentiment.py    # Sentiment analysis pipeline
│   └── emotion.py      # Emotion analysis pipeline
└── data/
    ├── normalize.py    # Data normalization
    └── schemas.py      # Type definitions
```

## 🎯 Usage

1. **Enter a keyword or hashtag** (e.g., "#AI", "climate change")
2. **Set filters**: date range, language, country, tweet count
3. **Click "Build Dashboard"** to fetch and analyze tweets
4. **View results** across three tabs:
   - **Overview**: KPIs, sentiment/emotion distributions, trends
   - **Map**: Geographic emotion mapping
   - **Tweets**: Detailed tweet list with analysis

## 🔧 Configuration

- **Free Tier Limits**: 500 tweets/month, 25 tweets/request, 300 requests/15min
- **Caching**: 15-minute results cache + live data fallback
- **Rate Limits**: Automatic handling with retry-after headers
- **Force Refresh**: Bypass cache when needed

## 📊 Data Flow

1. **Twitter API** → Raw tweet data with metadata
2. **Normalization** → Standardized DataFrame format
3. **NLP Analysis** → Sentiment + emotion predictions
4. **Caching** → Store results for 15 minutes
5. **Visualization** → Charts, maps, and tables

## 🎨 Design

- **CRAWL Theme**: Dark mode with emotion-aware colors
- **Responsive**: Works on desktop and mobile
- **Accessible**: High contrast, focus indicators
- **Fast**: Cached results, incremental fetching

## 🛠️ Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
streamlit run main.py

# Test with sample data
python -m pytest tests/
```

## 📝 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

---

**Built with ❤️ using Streamlit, Transformers, and Twitter API v2**