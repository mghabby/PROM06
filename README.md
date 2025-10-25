---
title: Emotion Insights AI - Basic
emoji: 🧠
colorFrom: gray
colorTo: gray
sdk: docker
pinned: false
license: mit
---

# 🧠 Emotion Insights AI - Basic

A clean, minimal Streamlit dashboard for analyzing social media posts. Simple, reliable, and focused.

## 🚀 Live Demo
[https://huggingface.co/spaces/mghabs/emotion-insights-ai](https://huggingface.co/spaces/mghabs/emotion-insights-ai)

## ✨ Features
- **Clean Design**: GOV.UK-style white background with clear typography
- **Simple Input**: Just keyword + date → results
- **English Tweets Only**: Automatically filtered for English content
- **10 Tweets Max**: Clean, focused results
- **Real-time Data**: Connects to Twitter/X API v2
- **No Complexity**: No sidebars, no advanced controls, no caching issues

## 🏗️ How It Works
1. Enter a keyword or hashtag
2. Select a date
3. Click "Search Tweets"
4. Get up to 10 English tweets with engagement metrics

## ⚙️ Setup & Local Development
1. **Clone the repository:**
   ```bash
   git clone https://github.com/mghabs/emotion-insights-ai.git
   cd emotion-insights-ai
   ```

2. **Set up environment variables:**
   - Copy `.env.example` to `.env`
   - Set your `TWITTER_BEARER_TOKEN` in the `.env` file
   - **Never commit `.env` files to version control**
   ```
   TWITTER_BEARER_TOKEN="YOUR_BEARER_TOKEN_HERE"
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   streamlit run main.py
   ```

## 🐳 Docker Deployment (Hugging Face Spaces)
The `Dockerfile` is configured for deployment on Hugging Face Spaces. Ensure your `TWITTER_BEARER_TOKEN` is set as a Space Secret.

## 📜 License
This project is licensed under the MIT License.

---

**Note**: This is the basic, minimal version focused on reliability and simplicity. No complex features, just clean functionality that works.