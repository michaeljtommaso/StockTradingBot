import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Load stock data from Yahoo Finance
def load_data(ticker, start_date, end_date):
    data = yf.download(ticker, start=start_date, end=end_date)
    data = data[['Close']]
    return data

def preprocess_data(data, look_back=60):
    scaler = MinMaxScaler(feature_range=(0, 1))

    data_scaled = scaler.fit_transform(data)
    X, y = [], []
    for i in range(look_back, len(data_scaled)):
        X.append(data_scaled[i-look_back:i, 0])
        y.append(data_scaled[i, 0])
    X, y = np.array(X), np.array(y)
    X = torch.tensor(X, dtype=torch.float32).reshape(-1, look_back, 1)
    y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
    return X, y, scaler


class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_layer_size=50, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_layer_size = hidden_layer_size
        self.lstm = nn.LSTM(input_size, hidden_layer_size, batch_first=True)
        self.linear = nn.Linear(hidden_layer_size, output_size)
    
    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        out = self.linear(hn[-1])
        return out


def train_model(model, X_train, y_train, epochs=50, learning_rate=0.001):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 2 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
    return model


def predict_prices(model, data, scaler, look_back=60):
    model.eval()
    last_60_days = data[-look_back:].values
    last_60_scaled = scaler.transform(last_60_days)
    X_test = torch.tensor(last_60_scaled, dtype=torch.float32).reshape(1, look_back, 1)
    with torch.no_grad():
        prediction = model(X_test)
    prediction = scaler.inverse_transform(prediction.numpy())
    return prediction[0][0]


def run_trading_bot(ticker='AAPL', start_date='2020-01-01', end_date='2023-01-01'):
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
    predictions = scaler.inverse_transform(predictions)
    y_test_actual = scaler.inverse_transform(y_test.numpy().reshape(-1, 1))

    # Calculate accuracy
    accuracy = np.mean(np.abs((y_test_actual - predictions) / y_test_actual) < 0.2) * 100
    print(f"Accuracy: {accuracy:.2f}%")

    # Plot predictions vs actual prices
    plt.plot(y_test_actual, color='blue', label='Actual Price')
    plt.plot(predictions, color='red', label='Predicted Price')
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