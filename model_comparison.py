import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
import warnings

warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Force CPU for stability

def fetch_data(ticker="CL=F", period="max"):
    """Fetch historical daily crude oil prices."""
    print(f"Fetching data for {ticker}...")
    data = yf.download(ticker, period=period, interval="1d")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
    data.reset_index(inplace=True)
    return data

def prepare_ml_features(df):
    """Create features for classical ML models (Lags and Rolling stats)."""
    df_feat = df.copy()
    # Engineered features
    for lag in [1, 3, 7, 14]:
        df_feat[f'Lag_{lag}'] = df_feat['Close'].shift(lag)
    df_feat['Rolling_Mean_7'] = df_feat['Close'].shift(1).rolling(window=7).mean()
    df_feat['Rolling_Std_7'] = df_feat['Close'].shift(1).rolling(window=7).std()
    
    # Time-based features
    df_feat['Month'] = df_feat['Date'].dt.month
    df_feat['Year'] = df_feat['Date'].dt.year
    df_feat['DayOfWeek'] = df_feat['Date'].dt.dayofweek
    
    df_feat.dropna(inplace=True)
    return df_feat

def create_sequences(dataset, seq_length=60):
    """Create sequences for LSTM."""
    X, y = [], []
    for i in range(seq_length, len(dataset)):
        X.append(dataset[i-seq_length:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

def build_lstm_model(input_shape):
    """Build a standard LSTM model."""
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def main():
    # 1. Fetch Data
    df_raw = fetch_data()
    df_raw['Date'] = pd.to_datetime(df_raw['Date'])
    
    # 2. Preparation for Classical ML
    print("Preparing Classical ML features...")
    df_ml = prepare_ml_features(df_raw)
    features_ml = ['Lag_1', 'Lag_3', 'Lag_7', 'Lag_14', 'Rolling_Mean_7', 'Rolling_Std_7', 'Month', 'Year', 'DayOfWeek']
    
    X_ml = df_ml[features_ml]
    y_ml = df_ml['Close']
    
    # 3. Preparation for LSTM
    print("Preparing LSTM sequences...")
    scaler_lstm = MinMaxScaler()
    scaled_prices = scaler_lstm.fit_transform(df_raw[['Close']])
    SEQ_LENGTH = 60
    X_lstm, y_lstm = create_sequences(scaled_prices, SEQ_LENGTH)
    # The dates for LSTM start after SEQ_LENGTH
    lstm_dates = df_raw['Date'].iloc[SEQ_LENGTH:].values
    
    # 4. Alignment
    # We want to compare models on the same test set (last 20%)
    split_idx_ml = int(len(df_ml) * 0.8)
    test_dates = df_ml['Date'].iloc[split_idx_ml:]
    
    # Find common test dates
    common_test_dates = sorted(list(set(test_dates).intersection(set(lstm_dates))))
    print(f"Comparing models on {len(common_test_dates)} overlapping test days.")
    
    # Filter ML test set
    df_ml_test = df_ml[df_ml['Date'].isin(common_test_dates)]
    X_ml_test = df_ml_test[features_ml]
    y_ml_test = df_ml_test['Close']
    
    # ML Train set (everything before the test dates)
    df_ml_train = df_ml[df_ml['Date'] < common_test_dates[0]]
    X_ml_train = df_ml_train[features_ml]
    y_ml_train = df_ml_train['Close']
    
    # Scale ML features
    scaler_X_ml = MinMaxScaler()
    X_ml_train_scaled = scaler_X_ml.fit_transform(X_ml_train)
    X_ml_test_scaled = scaler_X_ml.transform(X_ml_test)
    
    # 5. LSTM Training
    # LSTM Train/Test alignment
    # Get indices in scaled_prices for common_test_dates
    test_start_date = common_test_dates[0]
    # In df_raw, where is this?
    test_start_idx = df_raw[df_raw['Date'] == test_start_date].index[0]
    
    # LSTM Test set
    # The X_lstm[i] corresponds to df_raw[i+SEQ_LENGTH]
    # So we need i where i+SEQ_LENGTH >= test_start_idx
    lstm_test_idx_start = test_start_idx - SEQ_LENGTH
    X_lstm_test = X_lstm[lstm_test_idx_start:]
    y_lstm_test = y_lstm[lstm_test_idx_start:]
    X_lstm_train = X_lstm[:lstm_test_idx_start]
    y_lstm_train = y_lstm[:lstm_test_idx_start]
    
    X_lstm_train = np.reshape(X_lstm_train, (X_lstm_train.shape[0], X_lstm_train.shape[1], 1))
    X_lstm_test = np.reshape(X_lstm_test, (X_lstm_test.shape[0], X_lstm_test.shape[1], 1))
    
    # 6. Model Training & Prediction
    results = {}
    predictions_map = {}
    
    # Models to train
    ml_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=100, random_state=42)
    }
    
    for name, model in ml_models.items():
        print(f"Training {name}...")
        model.fit(X_ml_train_scaled, y_ml_train)
        preds = model.predict(X_ml_test_scaled)
        predictions_map[name] = preds
        results[name] = {
            "RMSE": np.sqrt(mean_squared_error(y_ml_test, preds)),
            "MAE": mean_absolute_error(y_ml_test, preds),
            "R2": r2_score(y_ml_test, preds)
        }
        
    # LSTM
    print("Training LSTM (this may take a minute)...")
    lstm = build_lstm_model((X_lstm_train.shape[1], 1))
    lstm.fit(X_lstm_train, y_lstm_train, epochs=10, batch_size=64, verbose=0)
    lstm_preds_scaled = lstm.predict(X_lstm_test, verbose=0)
    lstm_preds = scaler_lstm.inverse_transform(lstm_preds_scaled).flatten()
    
    # Align LSTM predictions if lengths differ (shouldn't if logic is correct)
    if len(lstm_preds) > len(y_ml_test):
        lstm_preds = lstm_preds[:len(y_ml_test)]
        
    predictions_map["LSTM"] = lstm_preds
    results["LSTM"] = {
        "RMSE": np.sqrt(mean_squared_error(y_ml_test, lstm_preds)),
        "MAE": mean_absolute_error(y_ml_test, lstm_preds),
        "R2": r2_score(y_ml_test, lstm_preds)
    }
    
    # 7. Comparison Table
    df_results = pd.DataFrame(results).T
    df_results.sort_values(by="RMSE", inplace=True)
    
    print("\n" + "="*50)
    print("MODEL COMPARISON RESULTS")
    print("="*50)
    print(df_results)
    best_model = df_results.index[0]
    print(f"\nBEST MODEL: {best_model}")
    print("="*50)
    
    # 8. Visualization
    print("\nGenerating visualizations...")
    
    # Bar Chart for Metrics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    df_results[['RMSE', 'MAE']].plot(kind='bar', ax=ax1, color=['#1f77b4', '#ff7f0e'])
    ax1.set_title("Model Error Comparison (Lower is Better)")
    ax1.set_ylabel("Error Value")
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    df_results['R2'].plot(kind='bar', ax=ax2, color='#2ca02c')
    ax2.set_title("R2 Score Comparison (Higher is Better)")
    ax2.set_ylabel("Score")
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig("model_comparison_metrics.png")
    
    # Actual vs Predicted Subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    # Plot only last 100 days for clarity
    plot_limit = 100
    plot_dates = common_test_dates[-plot_limit:]
    plot_actual = y_ml_test.values[-plot_limit:]
    
    for i, (name, preds) in enumerate(predictions_map.items()):
        ax = axes[i]
        plot_preds = preds[-plot_limit:]
        ax.plot(plot_dates, plot_actual, label="Actual", color='blue', linewidth=2)
        ax.plot(plot_dates, plot_preds, label="Predicted", color='orange', linestyle='--', linewidth=2)
        ax.set_title(f"{name}: Actual vs Predicted")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.setp(ax.get_xticklabels(), rotation=45)
        
    plt.tight_layout()
    plt.savefig("model_comparison_predictions.png")
    plt.show()
    
    print("\nComparison complete. Check 'model_comparison_metrics.png' and 'model_comparison_predictions.png' for visuals.")

if __name__ == "__main__":
    main()
