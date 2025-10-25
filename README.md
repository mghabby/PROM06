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

**This is the active application** - a clean, minimal Streamlit dashboard for real-time emotion and sentiment analysis of social media posts using Twitter/X API v2.

## 🚀 Live Demo

**Live Application**: [https://huggingface.co/spaces/mghabs/emotion-insights-ai](https://huggingface.co/spaces/mghabs/emotion-insights-ai)

## ✨ Features

- **Real-time Analysis**: Live Twitter data with sentiment and emotion detection
- **CRAWL Design System**: Professional dark theme with emotion-aware colors
- **Intelligent Caching**: 15-minute results cache + live cache + since_id tracking
- **Rate Limit Resilience**: Graceful fallbacks with cached results
- **Geographic Filtering**: Soft filtering by country (non-destructive)
- **Demo Mode**: Fallback data for testing and demonstrations

## 🏗️ Architecture

```
app/
├── services/          # Twitter API + caching
├── nlp/             # Sentiment + emotion pipelines  
├── data/            # Data normalization
└── ui/              # CRAWL design system
```

## 🔧 Quick Start

1. **Live Demo**: Visit the Hugging Face Space above
2. **Local Development**:
   ```bash
   pip install -r requirements.txt
   streamlit run main.py
   ```
3. **Set Environment**: `TWITTER_BEARER_TOKEN` for live data

## 📊 Models

- **Sentiment**: `cardiffnlp/twitter-roberta-base-sentiment-latest`
- **Emotion**: `SamLowe/roberta-base-go_emotions`
- **Optimization**: CPU-only, batch processing, safetensors

## 🔒 Privacy & Compliance

- **No PII Storage**: Only aggregated, anonymized data
- **GDPR Compliant**: Transparent data handling  
- **7-Day Window**: Recent search only (Twitter API limits)
- **Model Attribution**: Clear model cards and licenses

## 🎯 Technical Highlights

- **Clean Architecture**: Modular, maintainable codebase
- **Production ML**: Real-world NLP model deployment
- **Ethical AI**: Privacy-first design with transparency
- **Modern DevOps**: Containerized deployment with CI/CD