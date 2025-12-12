---
title: Emotion Insights AI
emoji: 🧠
colorFrom: gray
colorTo: gray
sdk: docker
pinned: false
license: mit
---

# Social Media Sentiment Analysis Dashboard

**Author:** Mina Ghabrial  
**Module:** PROM06 – MSc Computer Science Research Project  
**Period:** October–December 2025  

---

## Overview

This repository contains a lightweight, ethically grounded sentiment analysis dashboard for short-form social media posts. The application was developed as the primary artefact for an MSc research project and demonstrates how a transformer-based sentiment model can be integrated into a usable and transparent analytical interface under realistic technical and ethical constraints.

The system prioritises simplicity, reproducibility, responsible handling of user-generated content, and clarity of outputs over feature breadth.

---

## Live Deployment

A fully working version of the artefact is deployed on Hugging Face Spaces:

https://huggingface.co/spaces/mghabs/emotion-insights-ai

The live deployment includes a demo mode that allows full interaction with the dashboard even when API access is unavailable.

---

## Important Note: Twitter / X API Constraints

This project uses the free tier of Twitter (X) API v2, which provides very limited request volume. While sufficient for academic testing and demonstration, it is not suitable for large-scale or commercial monitoring.

To address this constraint:
- All queries are intentionally limited to a maximum of 10 tweets
- The application includes a “Try Demo Data” mode
- No claims of generalisable accuracy are made

These design decisions are deliberate and are discussed in the accompanying dissertation.

---

## Key Features

- Keyword- and date-based tweet retrieval  
- English-language filtering only (`lang:en`)  
- Transformer-based sentiment classification using `cardiffnlp/twitter-roberta-base-sentiment-latest`  
- Tweet-level sentiment labels with confidence scores  
- Aggregate sentiment visualisation using a bar chart  
- Graceful handling of rate limits and API failure  
- No persistent storage of social media content  
- Clean, minimal interface inspired by GOV.UK design principles  

---

## Technical Design

### Architecture

- Single-file application (`main.py`)  
- Minimal dependency set to maximise reliability  
- In-memory processing only  
- No background jobs, caching layers, or databases  

This structure was chosen to support ease of academic review, reproducibility, and ethical data handling.

### Sentiment Analysis

- Model: `cardiffnlp/twitter-roberta-base-sentiment-latest`  
- Framework: Hugging Face Transformers (PyTorch backend)  
- Output: Positive, neutral, or negative labels with confidence scores  
- Fallback behaviour: Neutral labels if the model is unavailable  

---

## Repository Structure
emotion-insights-ai/
├── main.py # Complete, self-contained Streamlit application
├── README.md # Documentation (this file)
├── requirements.txt # Python dependencies
├── Dockerfile # Container configuration for deployment
├── .env.example # Environment variable template
└── .gitignore # Secret and environment hygiene


This repository mirrors exactly what is deployed on Hugging Face.

---

## Local Execution (Optional)

### Requirements

- Python 3.11+
- Twitter / X API v2 Bearer Token

### Install dependencies

```bash
pip install -r requirements.txt

Configure environment variables
cp .env.example .env
Add the following value to .env:
TWITTER_BEARER_TOKEN=your_bearer_token_here
Run locally
streamlit run main.py

Ethics, Privacy, and Security

No tweets are stored persistently

All processing occurs in memory

API credentials are handled exclusively via environment variables

No personal profiling or user tracking is performed

The system operates only on publicly available content

These measures align with UK GDPR principles and platform terms of service.

Academic Context

This artefact supports research into:

transformer-based NLP systems,

sentiment analysis in social media contexts,

responsible and transparent AI design,

applied evaluation of NLP dashboards.

The system is intended as a research prototype rather than a production analytics platform.

Citation

If referencing this artefact in academic work, please cite:
Ghabrial, M. (2025). Social Media Sentiment Analysis Dashboard.
PROM06 MSc Computing Research Project.

Summary

This project demonstrates that transformer-based sentiment analysis can be operationalised responsibly within a compact and interpretable dashboard when scope, ethics, and technical constraints are explicitly acknowledged.