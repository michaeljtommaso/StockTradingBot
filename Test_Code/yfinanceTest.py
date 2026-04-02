import yfinance as yf
import torch
import torch.nn as nn
import math

class StandardScaler:
    def __init__(self):
        self.mean = None
        self.standard_deviation = None

    def fit_transform(self, data):
        self.mean = sum(data) / len(data)

        squared_deviations = [(x - self.mean) ** 2 for x in data]
        variance = sum(squared_deviations) / (len(data) - 1)
    
        self.standard_deviation = math.sqrt(variance)

        print(f"Mean: {self.mean}")
        print(f"Standard Deviation: {self.standard_deviation}")

        return (data - self.mean) / self.standard_deviation
    
    def transform(self, data):
        return (data - self.mean) / self.standard_deviation

    def inverse_transform(self, data):
        return data * self.standard_deviation + self.mean


look_back = 60

data = yf.download("AAPL", start="2023-11-10", end="2024-11-15")
data= data[["Close"]]

print(data)

data_tensor = torch.tensor(data.values, dtype=torch.float32)

scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_tensor)

X, y = [], []

for i in range(look_back, len(data_scaled)):
    X.append(data_scaled[i-look_back:i, 0])
    y.append(data_scaled[i, 0])

X, y = torch.stack(X), torch.stack(y).reshape(-1, 1)

print(X, y)
