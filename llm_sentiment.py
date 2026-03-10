import random
import numpy as np

# Simulated sentiment analysis
def analyze_sentiment(news_list):
    """
    Returns sentiment score for news headlines: 
    Positive (+1), Neutral (0), Negative (-1)
    """
    sentiment_scores = []
    for news in news_list:
        sentiment_scores.append(random.choice([-1, 0, 1]))
    return np.mean(sentiment_scores)