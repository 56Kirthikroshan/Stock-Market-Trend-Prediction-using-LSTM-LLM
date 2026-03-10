import streamlit as st
import pandas as pd
import numpy as np
from data_preprocessing import load_stock_data, scale_data, create_sequences
from lstm_model import build_lstm_model, train_model, predict_future
from llm_sentiment import analyze_sentiment

st.title("Stock Market Trend Prediction LSTM + LLM")

uploaded_file = st.file_uploader("Upload CSV stock data", type=['csv'])
if uploaded_file:
    df = load_stock_data(uploaded_file)
    st.write(df.tail())

    scaled_data, scaler = scale_data(df)
    X, y = create_sequences(scaled_data)

    model = build_lstm_model(X.shape[1:])
    st.write("Training LSTM model...")
    model = train_model(model, X, y, epochs=10)

    st.write("Prediction on last sequence:")
    pred = predict_future(model, X[-1:].reshape(1, X.shape[1], X.shape[2]))
    st.write("Predicted Close Price:", scaler.inverse_transform(
        np.concatenate([np.zeros((1,4)), pred.reshape(-1,1)], axis=1))[0,3])

    news = st.text_area("Enter news headlines separated by line")
    if news:
        news_list = news.split('\n')
        sentiment_score = analyze_sentiment(news_list)
        st.write(f"Overall sentiment score: {sentiment_score}")
        trend = "Bullish" if sentiment_score > 0 else "Bearish" if sentiment_score < 0 else "Neutral"
        st.write(f"Market sentiment trend: {trend}")