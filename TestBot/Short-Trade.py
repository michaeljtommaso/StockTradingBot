import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Custom Min-Max Scaler using PyTorch
class MinMaxScaler:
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

# Load stock data from Yahoo Finance
def load_data(ticker, start_date, end_date):
    data = yf.download(ticker, start=start_date, end=end_date)
    data = data[['Close']]
    return data

# Preprocess the data
def preprocess_data(data, look_back=60):
    data_tensor = torch.tensor(data.values, dtype=torch.float32)
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data_tensor)
    
    X, y = [], []

    for i in range(look_back, len(data_scaled)):
        X.append(data_scaled[i-look_back:i, 0])
        y.append(data_scaled[i, 0])

    X, y = torch.stack(X), torch.stack(y).reshape(-1, 1)

    return X.reshape(-1, look_back, 1), y, scaler

# Define the LSTM model using PyTorch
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

        out = self.linear(out[:,-1, :])


        # _, (hn, _) = self.lstm(x)

        #out = self.dropout(out)

        #out = self.linear(hn[-1])

        return out

# Train the model
def train_model(model, X_train, y_train, epochs=100, learning_rate=0.01):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        
        # if epoch <= 100:
        #     optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        # else:
        #     optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 2 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

    return model

# Predict future prices
def predict_prices(model, data, scaler, look_back=60):
    model.eval()
    last_30_days = data[-look_back:].values
    last_30_scaled = scaler.transform(torch.tensor(last_30_days, dtype=torch.float32))
    X_test = last_30_scaled.reshape(1, look_back, 1)

    with torch.no_grad():
        prediction = model(X_test)

    prediction = scaler.inverse_transform(prediction)

    return prediction.item()

# Main function to run the trading bot
def run_trading_bot(ticker='AAPL', start_date='2023-01-01', end_date='2024-01-01'):

    # Load and preprocess data
    data = load_data(ticker, start_date, end_date)
    X, y, scaler = preprocess_data(data)

    # Split data into training and testing sets
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Create and train the model
    model = LSTMModel()
    model = train_model(model, X_train, y_train)

    # Test the model and assess accuracy
    model.eval()

    with torch.no_grad():
        predictions = model(X_test).numpy()

    predictions = scaler.inverse_transform(torch.tensor(predictions))
    y_test_actual = scaler.inverse_transform(y_test)

    #NEED TO FIX FOLLOWING FUNCTIONS
    
    # Calculate accuracy
    accuracy = (torch.abs((y_test_actual - predictions) / y_test_actual) < 0.2).float().mean().item() * 100
    print(f"Accuracy: {accuracy:.2f}%")

    # Plot predictions vs actual prices
    plt.plot(y_test_actual.numpy(), color='blue', label='Actual Price')
    plt.plot(predictions.numpy(), color='red', label='Predicted Price')
    # plt.plot([3600,200], color='red', label='Predicted Price')
    plt.title(f'{ticker} Stock Price Prediction')
    plt.xlabel('Days')
    plt.ylabel('Price')
    plt.legend()
    plt.show()

    # Predict future price
    future_price = predict_prices(model, data, scaler)
    print(f"Predicted price for next day: ${future_price:.2f}")

# Run the bot
run_trading_bot()
