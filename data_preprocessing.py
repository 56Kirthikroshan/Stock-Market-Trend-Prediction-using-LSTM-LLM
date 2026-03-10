import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_stock_data(file_path):
    df = pd.read_csv(file_path, parse_dates=['Date'])
    df.sort_values('Date', inplace=True)
    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
    df.fillna(method='ffill', inplace=True)
    return df

def scale_data(df):
    scaler = MinMaxScaler(feature_range=(0,1))
    scaled_data = scaler.fit_transform(df[['Open','High','Low','Close','Volume']])
    return scaled_data, scaler

def create_sequences(data, seq_length=60):
    X = []
    y = []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i])
        y.append(data[i,3])  # Predict 'Close' price
    return np.array(X), np.array(y)