import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings

warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Hyperparameters
SEQ_LENGTH = 60
FORECAST_HORIZON = 7

def fetch_data(ticker="CL=F", period="max"):
    """Fetch historical daily crude oil prices using yfinance."""
    print(f"Fetching data for {ticker} over {period} period...")
    data = yf.download(ticker, period=period, interval="1d")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
    data.reset_index(inplace=True)
    return data

def preprocess_data(df):
    """Normalize the data."""
    print("Preprocessing data...")
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    data = df.filter(['Close']).values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    return scaled_data, scaler, df.index

def create_multistep_sequences(dataset, seq_length=60, forecast_horizon=7):
    """
    Creates sequences where X is `seq_length` days, 
    and y is an array of the next `forecast_horizon` days.
    """
    X, y = [], []
    for i in range(seq_length, len(dataset) - forecast_horizon + 1):
        X.append(dataset[i-seq_length:i, 0])
        y.append(dataset[i:i+forecast_horizon, 0])
    return np.array(X), np.array(y)

def build_multistep_lstm(input_shape, forecast_horizon):
    """
    Build LSTM that directly outputs multiple future steps.
    """
    print(f"Building Multi-Step LSTM model (Horizon = {forecast_horizon})...")
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=25, activation='relu'))
    # Crucial change: The output layer has 'forecast_horizon' units!
    model.add(Dense(units=forecast_horizon))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def train_model(model, X_train, y_train):
    """Train the multi-step model using EarlyStopping."""
    print("Training multi-step model...")
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    history = model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=100,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )
    return model

def predict_future(model, last_sequence, scaler, forecast_horizon=7):
    """
    Directly predicts the next `forecast_horizon` days in a single pass.
    """
    print(f"\nPredicting next {forecast_horizon} days of future prices...")
    
    # Predict directly
    pred_scaled = model.predict(last_sequence, verbose=0)
    
    # Inverse transform
    future_predictions_actual = scaler.inverse_transform(pred_scaled).flatten()
    
    # Print clean table format
    print("\n" + "="*40)
    print(f"{'Day into Future':<20} | {'Predicted Price (USD)':<20}")
    print("="*40)
    for i, price in enumerate(future_predictions_actual):
        print(f"Day {i+1:<14} | ${price:.2f}")
    print("="*40 + "\n")
    
    return future_predictions_actual

def plot_multistep_forecast(dates, actual_prices, test_dates, test_predictions_first_step, future_predictions, forecast_horizon=7):
    """
    Plots historical data, test predictions, and the entirely unseen future forecast.
    """
    plt.figure(figsize=(16, 7))
    
    # Plot last 300 days for good visual context
    plot_limit = -300
    
    # 1. Historical Actual Data
    plt.plot(dates[plot_limit:], actual_prices[plot_limit:], color='#1f77b4', label='Actual Historical Price', linewidth=2)
    
    # 2. Test Set Predictions 
    # For a multi-step model, predicting on the test set yields an array for each day.
    # To plot a continuous line against history, we plot the '1-day ahead' prediction from each test sample.
    plt.plot(test_dates, test_predictions_first_step, color='#ff7f0e', linestyle='--', label='Model Test Predictions (1-day ahead)', alpha=0.8)
    
    # 3. Future Forecast
    # Generate future dummy dates for plotting
    last_date = dates[-1]
    future_dates = [last_date + pd.Timedelta(days=i) for i in range(1, forecast_horizon + 1)]
    
    plt.plot(future_dates, future_predictions, color='#2ca02c', marker='o', markersize=6, label=f'Future Forecast ({forecast_horizon} Days)', linewidth=3)
    
    plt.title('Advanced Multi-Step LSTM Forecast', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Price (USD)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('multistep_forecast.png', dpi=300)
    plt.close()
    print("Saved high-res forecast plot as multistep_forecast.png")

def main():
    # 1. Data Collection & Preprocessing
    df = fetch_data("CL=F", period="max")
    scaled_data, scaler, dates = preprocess_data(df)
    
    # 2. Sequence Generation (Multi-Step)
    X, y = create_multistep_sequences(scaled_data, SEQ_LENGTH, FORECAST_HORIZON)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    # 3. Train-Test Split (80/20)
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # Align test dates. The test set starts at index `SEQ_LENGTH + train_size`
    test_dates = dates[SEQ_LENGTH + train_size : SEQ_LENGTH + train_size + len(X_test)]
    
    # 4. Model Architecture & Training
    input_shape = (X_train.shape[1], 1)
    model = build_multistep_lstm(input_shape, FORECAST_HORIZON)
    model = train_model(model, X_train, y_train)
    
    # 5. Test Evaluation
    print("Evaluating model on test data...")
    test_predictions_scaled = model.predict(X_test)
    
    # For evaluation metrics, we calculate the error across all predicted horizons
    test_predictions_actual = scaler.inverse_transform(test_predictions_scaled)
    y_test_actual = scaler.inverse_transform(y_test)
    
    rmse = np.sqrt(mean_squared_error(y_test_actual, test_predictions_actual))
    mae = mean_absolute_error(y_test_actual, test_predictions_actual)
    print(f"\n--- Multi-Step Test Evaluation Metrics ---")
    print(f"Overall RMSE (across all {FORECAST_HORIZON} steps): {rmse:.4f}")
    print(f"Overall MAE (across all {FORECAST_HORIZON} steps):  {mae:.4f}")
    
    # Extract the 1-day ahead predictions for continuous plotting alongside history
    test_predictions_first_step = test_predictions_actual[:, 0]
    
    # 6. Future Prediction Inference
    # Get the very last available 60 days of data
    last_sequence = scaled_data[-SEQ_LENGTH:]
    last_sequence = np.reshape(last_sequence, (1, SEQ_LENGTH, 1))
    
    future_predictions = predict_future(model, last_sequence, scaler, FORECAST_HORIZON)
    
    # 7. Plotting
    actual_prices = scaler.inverse_transform(scaled_data).flatten()
    plot_multistep_forecast(dates, actual_prices, test_dates, test_predictions_first_step, future_predictions, FORECAST_HORIZON)
    
    # Save Model
    model.save('multistep_lstm_model.keras')
    print("\nSaved Multi-Step LSTM model as multistep_lstm_model.keras")

if __name__ == "__main__":
    main()
