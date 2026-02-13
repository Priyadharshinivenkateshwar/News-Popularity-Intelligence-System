# News Popularity Intelligence System

This project predicts the popularity potential of news articles using Transformer-based deep learning.  
Since popularity labels (clicks, shares) are unavailable at publishing time, popularity is treated as a latent variable and inferred directly from text.

## Approach
- Transformer model: DistilBERT
- Transfer learning with frozen pretrained weights
- Proxy-based weak supervision using:
  - Emotion intensity
  - Urgency indicators
  - Lexical diversity
  - Readability
- Explainable popularity scoring without explicit labels

## Streamlit Application
An interactive Streamlit dashboard is built as an editorial decision-support system.
- Input: News title and description
- Output: Popularity score, priority level, and explanations
- Sidebar control for editorial sensitivity

## Run the App

cd app
streamlit run app.py
