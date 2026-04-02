import yfinance as yf
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import math
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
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

def save_to_file(avg):
    f = open("../Values/avgValues.txt", 'a')
    f.write(avg)
    f.close()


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
        data = data.to_numpy()
    elif not isinstance(data, np.ndarray):
        raise ValueError("Input data must be a pandas DataFrame or numpy array.")
    
    X, y = [], []
    
    for i in range(len(data) - look_back):
        X.append(data[i:i + look_back])
        y.append(data[i + look_back])

    X = np.array(X)
    y = np.array(y)

    # Reshape and scale the data
    num_samples, look_back, num_features = X.shape
    X_reshaped = X.reshape(-1, num_features)  # Flatten for scaling
    
    scaler = MinMaxScaler()

    X_scaled = scaler.fit_transform(X_reshaped).reshape(num_samples, look_back, num_features)
    y_scaled = scaler.fit_transform(y.reshape(-1, 1))

    # Convert to PyTorch tensors
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

    return X_tensor, y_tensor, scaler


class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_layer_size=64, output_size=1, num_layers=1, dropout_prob=0.1):
        super(LSTMModel, self).__init__()
        self.hidden_layer_size = hidden_layer_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_layer_size, num_layers, batch_first=True)

        #self.dropout = nn.Dropout(dropout_prob)

        self.linear = nn.Linear(hidden_layer_size, output_size)
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_layer_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_layer_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))

        #out = self.dropout(out)

        out = self.linear(out[:, -1, :])
        

        # _, (hn, _) = self.lstm(x)

        #out = self.linear(hn[-1])

        return out

def train_model(model, X_train, y_train, epochs=80, learning_rate=0.01):
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)
    #scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=70, gamma=0.1)

    for epoch in range(epochs):

        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()

        optimizer.step()

        scheduler.step()

        if (epoch + 1) % 2 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.5f}')

    return model


def predict_prices(model, data, scaler, look_back=60):
    model.eval()
    
    last_days = data[-look_back:].values
    last_days_scaled = scaler.transform(last_days.reshape(-1, 1))
    X_train = last_days_scaled.reshape(1, look_back, 1)

    with torch.no_grad():
        prediction = model(torch.tensor(X_train, dtype=torch.float32))
    
    prediction = scaler.inverse_transform(prediction.numpy().reshape(-1, 1))

    print(prediction)
    print(prediction[0,0])

#Be prepared for a lot of comments here Mr. Adu because there is a lot of sloppy tensor and numpy.array conversion
def compare_next_day_prediction(model, test_data, scaler):

    # Extract the last sequence of data (already scaled)
    last_sequence = test_data[-1].numpy()  # Shape: (look_back, 1)

    last_sequence_scaled = last_sequence.reshape(1, -1, 1)  # Shape: (1, look_back, 1)

    with torch.no_grad():
        predicted_next_day_scaled = model(torch.tensor(last_sequence_scaled, dtype=torch.float32)).item()

    # Inverse transform the scaled prediction
    predicted_next_day = scaler.inverse_transform([[predicted_next_day_scaled]])[0, 0]

    # Extract the last value from the original, unscaled test data
    actual_next_day_scaled = test_data[-1, -1, 0].item()
    actual_next_day = scaler.inverse_transform([[actual_next_day_scaled]])[0, 0]

    print(f"Predicted Next Day Price: {predicted_next_day:.2f}")
    print(f"Actual Next Day Price: {actual_next_day:.2f}")

    accuracy = 100 - (abs(actual_next_day - predicted_next_day) / actual_next_day * 100)
    print(f"Accuracy: {accuracy:.2f}%")
    
    save_to_file(f"\nAccuracy: {accuracy:.2f}%")

    return predicted_next_day, actual_next_day


def plot_predictions_with_next_day(actual, predicted, next_day_pred, next_day_actual, ticker, test_start_date, test_end_date):
    
    plt.figure(figsize=(12, 6))
    plt.plot(actual, color='blue', label='Actual Prices')
    plt.plot(predicted, color='orange', label='Predicted Prices')

    next_day_index = len(actual)
    plt.scatter(next_day_index, next_day_pred, color="green", label="Predicted Next Day Price", zorder=5)
    plt.scatter(next_day_index, next_day_actual, color="red", label="Actual Next Day Price", zorder=5)

    plt.annotate(f"{next_day_pred:.2f}", (next_day_index, next_day_pred), textcoords="offset points", xytext=(0, 10), ha='center', color="green")
    plt.annotate(f"{next_day_actual:.2f}", (next_day_index, next_day_actual), textcoords="offset points", xytext=(0, 15), ha='center', color="red")

    plt.title(f'{ticker} Stock Price Prediction\n'
          f'Test Data from {test_start_date.date()} to {test_end_date.date()}')
    
    plt.xlabel("Days")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.show()


def run_trading_bot(ticker='NKE', start_date='2012-01-01', end_date='2024-11-15'):

    data = load_data(ticker, start_date, end_date)
    X, y, scaler = preprocess_data(data)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    test_start_date = data.index[split] 
    test_end_date = data.index[-1] 

    model = LSTMModel()
    model = train_model(model, X_train, y_train)

    model.eval()

    with torch.no_grad():
        predictions = model(X_test).detach().numpy()

    predictions = scaler.inverse_transform(predictions)
    y_test_actual = scaler.inverse_transform(y_test.numpy())

    predicted_next_day, actual_next_day = compare_next_day_prediction(model, X_test, scaler)
    plot_predictions_with_next_day(y_test_actual, predictions, predicted_next_day, actual_next_day, ticker, test_start_date, test_end_date)

run_trading_bot()