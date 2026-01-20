
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

def prepare_lstm_data(df, target_col, lookback=12):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[[target_col]])

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i-lookback:i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    return X, y, scaler

def train_lstm_model(demand_csv):
    df = pd.read_csv(demand_csv, parse_dates=["date"])
    df = df.groupby("date")["demand_units"].sum().reset_index()

    X, y, scaler = prepare_lstm_data(df, "demand_units")

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(X.shape[1], 1)),
        LSTM(32),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")

    early_stop = EarlyStopping(monitor="loss", patience=5)

    model.fit(X, y, epochs=50, batch_size=16, callbacks=[early_stop], verbose=1)

    return model, scaler, df

def forecast_demand(model, scaler, last_sequence, steps=6):
    forecast = []
    seq = last_sequence.copy()

    for _ in range(steps):
        pred = model.predict(seq.reshape(1, seq.shape[0], 1), verbose=0)
        forecast.append(pred[0,0])
        seq = np.append(seq[1:], pred[0,0])

    return scaler.inverse_transform(np.array(forecast).reshape(-1,1))
