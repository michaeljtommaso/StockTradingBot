import yfinance as yf
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import math
from sklearn.preprocessing import MinMaxScaler
import sqlite3

class My_MinMaxScaler:
    def __init__(self):
        self.min = None
        self.max = None

    def fit_transform(self, data):
        self.min = torch.min(data)
        self.max = torch.max(data)
        return (data - self.min) / (self.max - self.min)

    def transform(self, data):
        return (data - self.min) / (self.max - self.min)

    def inverse_transform(self, data):
        return data * (self.max - self.min) + self.min

class My_StandardScaler:
    def __init__(self):
        self.mean = None
        self.standard_deviation = None

    def fit_transform(self, data):
        self.mean = sum(data) / len(data)
        squared_deviations = [(x - self.mean) ** 2 for x in data]
        variance = sum(squared_deviations) / (len(data) - 1)
        self.standard_deviation = math.sqrt(variance)
        return (data - self.mean) / self.standard_deviation

    def transform(self, data):
        return (data - self.mean) / self.standard_deviation

    def inverse_transform(self, data):
        return data * self.standard_deviation + self.mean

def connect_to_db(db_name="trading_bot.db"):
    conn = sqlite3.connect(db_name)
    return conn

def save_to_file(content):
    with open("avgValues.txt", 'a') as f:
        f.write(content + '\n')

def load_data(ticker, start_date, end_date):
    # Download data from yfinance
    data = yf.download(ticker, start=start_date, end=end_date)
    data = data[['Close']]

    if data.empty:
        raise ValueError("No data downloaded. Check the ticker symbol or date range.")

    # Save data to the database
    conn = connect_to_db()
    cursor = conn.cursor()

    # Create the table if it doesn't exist
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS stock_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            date TEXT NOT NULL,
            close_price REAL NOT NULL
        )
    ''')

    # Insert data row by row
    for date, row in data.iterrows():
        try:
            # Ensure the date is a string in 'YYYY-MM-DD' format
            if isinstance(date, pd.Timestamp):
                date_str = date.strftime('%Y-%m-%d')
            elif isinstance(date, str):
                date_str = date
            else:
                raise ValueError(f"Unsupported date type: {type(date)}")

            close_price = float(row['Close'])  # Ensure the close price is a float

            # Debugging print to verify data
            print(f"Inserting: Ticker={ticker}, Date={date_str}, Close Price={close_price}")

            # Insert the row into the database
            cursor.execute('''
                INSERT INTO stock_data (ticker, date, close_price)
                VALUES (?, ?, ?)
            ''', (ticker, date_str, close_price))
        except Exception as e:
            print(f"Error inserting row: Date={date}, Close Price={row['Close']}, Error={e}")

    conn.commit()
    conn.close()

    return data


def preprocess_data(data, look_back=60):
    if isinstance(data, pd.DataFrame):
        data = data['Close'].values
    elif not isinstance(data, np.ndarray):
        raise ValueError("Input `data` must be a pandas DataFrame or numpy array.")

    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:i + look_back])
        y.append(data[i + look_back])

    X = np.array(X)
    y = np.array(y)

    # Scale the data
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X.reshape(-1, 1)).reshape(X.shape)
    y_scaled = scaler.fit_transform(y.reshape(-1, 1))

    # Convert to PyTorch tensors
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

    return X_tensor, y_tensor, scaler

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_layer_size=64, output_size=1, num_layers=1):
        super(LSTMModel, self).__init__()
        self.hidden_layer_size = hidden_layer_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_layer_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_layer_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_layer_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_layer_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.linear(out[:, -1, :])
        return out

def train_model(model, X_train, y_train, epochs=100, learning_rate=0.01):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.5f}')
    return model

def save_predictions_to_db(ticker, date, predicted_price, actual_price, accuracy):
    conn = connect_to_db()
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            date DATE NOT NULL,
            predicted_price REAL NOT NULL,
            actual_price REAL NOT NULL,
            accuracy REAL
        )
    ''')

    cursor.execute('''
        INSERT INTO predictions (ticker, date, predicted_price, actual_price, accuracy)
        VALUES (?, ?, ?, ?, ?)
    ''', (ticker, date, predicted_price, actual_price, accuracy))

    conn.commit()
    conn.close()

def predict_prices(model, data, scaler, look_back):
    # Ensure 'data' has the correct dimensions and extract the last 'look_back' days
    if len(data) < look_back:
        raise ValueError(f"Not enough data to make predictions. Required: {look_back}, Available: {len(data)}")

    # Extract the last 'look_back' elements
    last_days = data[-look_back:]

    # Reshape into the correct shape for LSTM input
    last_days = last_days.reshape(1, look_back, 1)

    # Scale the data if a scaler is provided
    last_days_scaled = scaler.transform(last_days.reshape(-1, 1)).reshape(1, look_back, 1)

    # Make the prediction
    predicted_price = model.predict(last_days_scaled)

    # Inverse transform the prediction to get the actual price
    predicted_price = scaler.inverse_transform(predicted_price)

    return predicted_price

def run_trading_bot(ticker='AAPL', start_date='2012-01-01', end_date='2024-11-15'):
    data = load_data(ticker, start_date, end_date)
    X, y, scaler = preprocess_data(data)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = LSTMModel()
    model = train_model(model, X_train, y_train)

    predictions = predict_prices(model, X_test, scaler, 60)
    print("Predicted Prices:", predictions)

run_trading_bot()
