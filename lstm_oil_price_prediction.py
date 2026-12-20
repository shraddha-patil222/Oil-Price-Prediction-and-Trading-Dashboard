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

# Force TensorFlow to use CPU if GPU is not properly configured for simplicity
# (Remove this if you have a configured CUDA GPU)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

def fetch_data(ticker="CL=F", period="max"):
    """
    Fetch historical daily crude oil prices using yfinance.
    We use 'max' to ensure we get well over 2000 data points.
    """
    print(f"Fetching data for {ticker} over {period} period...")
    data = yf.download(ticker, period=period, interval="1d")
    
    # Handle multi-index columns if present (from yfinance latest updates)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
        
    data.reset_index(inplace=True)
    return data

def preprocess_data(df):
    """
    Selects the 'Close' price, handles missing values, and normalizes the data.
    """
    print("Preprocessing data...")
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    
    # Fill missing values
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    # We will only use the 'Close' price for the univariate LSTM
    data = df.filter(['Close']).values
    
    # Normalize data using MinMaxScaler between 0 and 1
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    return scaled_data, data, scaler, df.index

def create_sequences(dataset, seq_length=60, days=7):
    """
    Convert the time series into a supervised learning format using a sliding window.
    X is a sequence of `seq_length` days, y is an array of the next `days` days.
    """
    X, y = [], []
    for i in range(seq_length, len(dataset) - days + 1):
        X.append(dataset[i-seq_length:i, 0])
        y.append(dataset[i:i+days, 0])
        
    return np.array(X), np.array(y)

def build_lstm_model(input_shape, days=7):
    """
    Build the LSTM network architecture.
    
    Architecture Details:
    - 2 LSTM layers to capture long-term temporal dependencies.
    - Dropout layers to prevent overfitting by randomly setting fraction of input units to 0.
    - Dense layers to aggregate features and output a single continuous value (price).
    """
    print(f"Building LSTM model for {days}-step forecasting...")
    model = Sequential()
    
    # First LSTM layer with Dropout
    # return_sequences=True is required because we are stacking another LSTM layer next
    model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    
    # Second LSTM layer
    # return_sequences=False because we only need the final hidden state to pass to the Dense layer
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    
    # Dense output layers
    model.add(Dense(units=25, activation='relu'))
    model.add(Dense(units=days)) # Final prediction layer outputs 'days' steps
    
    # Compile the model
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def train_model(model, X_train, y_train):
    """
    Train the model using a validation split and Early Stopping.
    """
    print("Training model...")
    # EarlyStopping monitors the validation loss and stops training if it doesn't improve
    # for 'patience' epochs, restoring the best model weights.
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=100,
        validation_split=0.1, # 10% of training data used for validation
        callbacks=[early_stop],
        verbose=1
    )
    
    # Plot training vs validation loss
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss (MSE) vs Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.savefig('lstm_loss_curve.png')
    plt.close()
    print("Saved training loss curve as lstm_loss_curve.png")
    
    return model

def predict_future(model, last_sequence, scaler, days=7):
    """
    Predict future crude oil prices for the next `days` using the model.
    Since the model outputs `days` steps directly, we do this in one pass.
    """
    print(f"\nPredicting next {days} days of future prices...")
    
    pred_scaled = model.predict(last_sequence, verbose=0)
    future_predictions_actual = scaler.inverse_transform(pred_scaled).flatten()
    
    print("\n" + "="*40)
    print(f"{'Day into Future':<20} | {'Predicted Price (USD)':<20}")
    print("="*40)
    for i, price in enumerate(future_predictions_actual):
        print(f"Day {i+1:<14} | ${price:.2f}")
    print("="*40 + "\n")
    
    return future_predictions_actual

def main():
    # 1. Data Collection
    df = fetch_data("CL=F", period="max")
    
    # Ensure we have 2000+ data points
    print(f"Total data points retrieved: {len(df)}")
    if len(df) < 2000:
        print("Warning: Retrieved less than 2000 data points!")
        
    # 2. Preprocessing
    scaled_data, raw_data, scaler, dates = preprocess_data(df)
    
    FORECAST_DAYS = 7 # Optionally change to 30 days
    
    # Create sliding window sequences (seq_length = 60)
    seq_length = 60
    X, y = create_sequences(scaled_data, seq_length, days=FORECAST_DAYS)
    
    # Reshape X to be 3-dimensional [samples, time steps, features] for LSTM
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    # Train-Test Split (80% Train, 20% Test)
    # We do NOT use random split because time order matters
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # Keep track of dates for plotting test set
    test_dates = dates[seq_length + train_size : seq_length + train_size + len(X_test)]
    
    # 3. Model Architecture
    input_shape = (X_train.shape[1], 1)
    model = build_lstm_model(input_shape, days=FORECAST_DAYS)
    
    # 4. Training
    model = train_model(model, X_train, y_train)
    
    # 5. Evaluation
    print("Evaluating model on test data...")
    predictions_scaled = model.predict(X_test)
    
    # Inverse transform to get actual price values
    predictions = scaler.inverse_transform(predictions_scaled)
    y_test_actual = scaler.inverse_transform(y_test)
    
    # Calculate RMSE and MAE across all predicted steps
    rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
    mae = mean_absolute_error(y_test_actual, predictions)
    print(f"\n--- Test Evaluation Metrics ---")
    print(f"Overall RMSE (across all {FORECAST_DAYS} steps): {rmse:.4f}")
    print(f"Overall MAE (across all {FORECAST_DAYS} steps):  {mae:.4f}")
    
    # 6. Visualization
    print("Plotting actual vs predicted prices...")
    plt.figure(figsize=(14, 6))
    
    # We plot the last 200 days to see the prediction clearly
    plot_limit = -200
    
    # For a multi-step model, predicting on the test set yields an array for each day.
    # To plot a continuous line against history, we plot the '1-day ahead' prediction from each test sample.
    test_preds_first_step = predictions[:, 0]
    actuals_first_step = y_test_actual[:, 0]
    
    plt.plot(test_dates[plot_limit:], actuals_first_step[plot_limit:], color='blue', label='Actual WTI Price')
    plt.plot(test_dates[plot_limit:], test_preds_first_step[plot_limit:], color='orange', label='LSTM Predicted Price (1-day ahead)', alpha=0.8)
    
    # 7. Bonus: Future Predictions
    # Get the very last sequence from the dataset
    last_sequence = scaled_data[-seq_length:]
    last_sequence = np.reshape(last_sequence, (1, seq_length, 1))
    
    future_forecast = predict_future(model, last_sequence, scaler, days=FORECAST_DAYS)
    
    # Plot future forecast
    last_date = test_dates[-1]
    future_dates = [last_date + pd.Timedelta(days=i) for i in range(1, FORECAST_DAYS + 1)]
    plt.plot(future_dates, future_forecast, color='green', marker='o', label=f'Future Forecast ({FORECAST_DAYS} Days)', linewidth=2)
    
    plt.title('LSTM Model: Actual vs Predicted vs Future Forecast')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True)
             
    plt.savefig('lstm_actual_vs_predicted.png')
    plt.close()
    print("Saved evaluation plot as lstm_actual_vs_predicted.png")
        
    # Save model
    model.save('lstm_model.keras')
    print("\nSaved LSTM model as lstm_model.keras")
    print("Project completed successfully!")

if __name__ == "__main__":
    main()
