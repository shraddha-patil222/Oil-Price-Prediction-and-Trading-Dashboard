import os
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings

warnings.filterwarnings("ignore")

def fetch_data(ticker="CL=F", period="10y"):
    """
    Fetch historical daily stock/commodity prices using yfinance.
    WTI Crude Oil ticker is 'CL=F'.
    """
    print(f"Fetching data for {ticker} over the last {period}...")
    data = yf.download(ticker, period=period, interval="1d")
    
    # Check if data is a multi-index DataFrame and flatten it if necessary
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
        
    data.reset_index(inplace=True)
    return data

def preprocess_data(df):
    """
    Preprocess the data: set datetime index, handle missing values, and normalize.
    """
    print("Preprocessing data...")
    # Convert Date column to datetime and set as index
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    
    # Handle missing values using forward fill, then backward fill just in case
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    return df

def exploratory_data_analysis(df):
    """
    Perform Exploratory Data Analysis (EDA).
    """
    print("Performing EDA...")
    
    # Plot time series graph for Close price
    plt.figure(figsize=(14, 6))
    plt.plot(df.index, df['Close'], label='Close Price', color='blue')
    plt.title('Historical Crude Oil Prices (WTI)')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True)
    plt.savefig("eda_time_series.png")
    plt.close()
    print("Saved EDA plot as eda_time_series.png")

def create_features(df):
    """
    Engineer time-series features: lags, rolling stats, and time-based features.
    """
    print("Creating features...")
    df_feat = df.copy()
    
    # Target variable will be the 'Close' price of the NEXT day
    # But for a standard regression task on features, we predict the 'Close' price of TODAY
    # using lags from previous days. We will set it up to predict today's Close based on past info.
    
    # Create lag features (previous 1, 3, 7, 14 days)
    for lag in [1, 3, 7, 14]:
        df_feat[f'Lag_{lag}'] = df_feat['Close'].shift(lag)
        
    # Add rolling mean and rolling standard deviation (e.g., 7-day and 14-day window)
    df_feat['Rolling_Mean_7'] = df_feat['Close'].shift(1).rolling(window=7).mean()
    df_feat['Rolling_Std_7'] = df_feat['Close'].shift(1).rolling(window=7).std()
    
    # Extract time-based features
    df_feat['Month'] = df_feat.index.month
    df_feat['Year'] = df_feat.index.year
    df_feat['DayOfWeek'] = df_feat.index.dayofweek
    
    # Drop rows with NaN values created by shifting/rolling
    df_feat.dropna(inplace=True)
    
    return df_feat

def train_and_evaluate_models(X_train, y_train, X_test, y_test):
    """
    Train multiple models, perform hyperparameter tuning, and evaluate.
    """
    print("Training and evaluating models...")
    
    results = {}
    best_model = None
    best_score = float("inf") # We use RMSE to find the best model
    best_model_name = ""
    
    # 1. Linear Regression (Base model)
    print("Training Linear Regression...")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    results['Linear Regression'] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, lr_preds)),
        'MAE': mean_absolute_error(y_test, lr_preds),
        'R2': r2_score(y_test, lr_preds),
        'Predictions': lr_preds,
        'Model': lr
    }
    
    # 2. Random Forest Regressor with GridSearchCV
    print("Training Random Forest...")
    rf = RandomForestRegressor(random_state=42)
    rf_params = {
        'n_estimators': [50, 100],
        'max_depth': [10, 20, None]
    }
    rf_grid = GridSearchCV(rf, rf_params, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    rf_best = rf_grid.best_estimator_
    rf_preds = rf_best.predict(X_test)
    results['Random Forest'] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, rf_preds)),
        'MAE': mean_absolute_error(y_test, rf_preds),
        'R2': r2_score(y_test, rf_preds),
        'Predictions': rf_preds,
        'Model': rf_best
    }
    
    # 3. XGBoost Regressor with GridSearchCV
    print("Training XGBoost...")
    xgb = XGBRegressor(random_state=42, objective='reg:squarederror')
    xgb_params = {
        'n_estimators': [50, 100],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5]
    }
    xgb_grid = GridSearchCV(xgb, xgb_params, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
    xgb_grid.fit(X_train, y_train)
    xgb_best = xgb_grid.best_estimator_
    xgb_preds = xgb_best.predict(X_test)
    results['XGBoost'] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, xgb_preds)),
        'MAE': mean_absolute_error(y_test, xgb_preds),
        'R2': r2_score(y_test, xgb_preds),
        'Predictions': xgb_preds,
        'Model': xgb_best
    }
    
    # Compare and select best model
    print("\n--- Model Performance Comparison ---")
    print(f"{'Model':<20} | {'RMSE':<10} | {'MAE':<10} | {'R2 Score':<10}")
    print("-" * 55)
    for name, metrics in results.items():
        print(f"{name:<20} | {metrics['RMSE']:<10.4f} | {metrics['MAE']:<10.4f} | {metrics['R2']:<10.4f}")
        
        if metrics['RMSE'] < best_score:
            best_score = metrics['RMSE']
            best_model = metrics['Model']
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} with RMSE: {best_score:.4f}")
    
    return results, best_model, best_model_name

def predict_future(model, last_14_prices, last_date, scaler_X, scaler_y, features_to_use, days=7):
    """
    Recursively predict future prices using the model and last known data.
    """
    print(f"\nPredicting next {days} days of future prices using recursive forecasting...")
    future_dates = [last_date + pd.Timedelta(days=i) for i in range(1, days + 1)]
    future_predictions_actual = []
    future_predictions_scaled = []
    
    current_prices = list(last_14_prices)
    
    for date in future_dates:
        lag_1 = current_prices[-1]
        lag_3 = current_prices[-3]
        lag_7 = current_prices[-7]
        lag_14 = current_prices[-14]
        
        last_7_prices = current_prices[-7:]
        rolling_mean_7 = np.mean(last_7_prices)
        rolling_std_7 = np.std(last_7_prices, ddof=1) if len(last_7_prices) > 1 else 0
        
        feat_dict = {
            'Lag_1': lag_1, 'Lag_3': lag_3, 'Lag_7': lag_7, 'Lag_14': lag_14,
            'Rolling_Mean_7': rolling_mean_7, 'Rolling_Std_7': rolling_std_7,
            'Month': date.month, 'Year': date.year, 'DayOfWeek': date.dayofweek
        }
        
        feat_array = np.array([[feat_dict[col] for col in features_to_use]])
        feat_df = pd.DataFrame(feat_array, columns=features_to_use)
        feat_scaled = scaler_X.transform(feat_df)
        
        pred_scaled = model.predict(feat_scaled)
        future_predictions_scaled.append(pred_scaled[0])
        
        pred_actual = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()[0]
        future_predictions_actual.append(pred_actual)
        
        current_prices.append(pred_actual)
        current_prices = current_prices[-14:]
        
    print("\n" + "="*40)
    print(f"{'Day into Future':<20} | {'Predicted Price (USD)':<20}")
    print("="*40)
    for i, (date, price) in enumerate(zip(future_dates, future_predictions_actual)):
        print(f"Day {i+1:<4} ({date.strftime('%Y-%m-%d')}) | ${price:.2f}")
    print("="*40 + "\n")
        
    return future_dates, future_predictions_scaled, future_predictions_actual


def plot_results(y_test, preds, best_model_name, X_test, model, future_dates=None, future_preds_scaled=None):
    """
    Plot actual vs predicted prices, residual errors, and feature importance.
    """
    print("Plotting evaluation results...")
    
    # Plot Actual vs Predicted
    plt.figure(figsize=(14, 6))
    
    # Plot last 300 days to clearly see the prediction
    plot_limit = -300
    y_test_plot = y_test.iloc[plot_limit:] if len(y_test) > abs(plot_limit) else y_test
    preds_plot = preds[plot_limit:] if len(preds) > abs(plot_limit) else preds
    
    plt.plot(y_test_plot.index, y_test_plot.values, label='Actual Price', color='blue')
    plt.plot(y_test_plot.index, preds_plot, label=f'Test Predictions ({best_model_name})', color='orange', alpha=0.7)
    
    if future_dates is not None and future_preds_scaled is not None:
        plt.plot(future_dates, future_preds_scaled, color='#2ca02c', marker='o', label=f'Future Forecast ({len(future_dates)} Days)', linewidth=2)
        
    plt.title(f'Actual vs Predicted Crude Oil Prices - {best_model_name}')
    plt.xlabel('Date')
    plt.ylabel('Scaled Price')
    plt.legend()
    plt.grid(True)
    plt.savefig("actual_vs_predicted.png")
    plt.close()
    
    # Plot Residuals
    residuals = y_test.values - preds
    plt.figure(figsize=(14, 6))
    plt.scatter(y_test.index, residuals, color='red', alpha=0.5)
    plt.axhline(y=0, color='black', linestyle='--')
    plt.title(f'Residual Errors - {best_model_name}')
    plt.xlabel('Date')
    plt.ylabel('Error')
    plt.grid(True)
    plt.savefig("residuals.png")
    plt.close()
    
    # Feature Importance (if tree-based model)
    if best_model_name in ['Random Forest', 'XGBoost']:
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        features = X_test.columns
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importances[indices], y=features[indices], palette="viridis")
        plt.title(f'Feature Importance - {best_model_name}')
        plt.xlabel('Relative Importance')
        plt.ylabel('Feature')
        plt.tight_layout()
        plt.savefig("feature_importance.png")
        plt.close()
        
    print("Saved evaluation plots.")

def main():
    # 1. Data Collection
    ticker = "CL=F" # WTI Crude Oil
    df = fetch_data(ticker=ticker, period="10y")
    
    # 2. Data Preprocessing & EDA
    df = preprocess_data(df)
    exploratory_data_analysis(df)
    
    # 3. Feature Engineering
    df_features = create_features(df)
    
    # Define features (X) and target (y)
    # Target is 'Close' price
    # We will use only the engineered lag/rolling features to prevent data leakage 
    # and to allow recursive forecasting.
    features_to_use = ['Lag_1', 'Lag_3', 'Lag_7', 'Lag_14', 'Rolling_Mean_7', 'Rolling_Std_7', 'Month', 'Year', 'DayOfWeek']
    
    # For predicting Next day's price, we can shift target. 
    # But predicting today's Close based on lags is standard time series autoregression.
    X = df_features[features_to_use]
    y = df_features['Close']
    
    # Scale features and target using MinMaxScaler
    print("Normalizing data using MinMaxScaler...")
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_scaled = pd.DataFrame(scaler_X.fit_transform(X), columns=X.columns, index=X.index)
    y_scaled = pd.Series(scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten(), index=y.index)
    
    # Train/Test Split (80/20) - Sequential split for time series!
    print("Splitting data into train/test (80/20)...")
    split_idx = int(len(X_scaled) * 0.8)
    X_train, X_test = X_scaled.iloc[:split_idx], X_scaled.iloc[split_idx:]
    y_train, y_test = y_scaled.iloc[:split_idx], y_scaled.iloc[split_idx:]
    
    # 4. Model Building & Evaluation
    results, best_model, best_model_name = train_and_evaluate_models(X_train, y_train, X_test, y_test)
    
    # Recursive Future Forecasting
    FORECAST_DAYS = 7 # Can be set to 30 as well
    last_14_prices = y.values[-14:]
    last_date = y.index[-1]
    
    future_dates, future_preds_scaled, future_preds_actual = predict_future(
        best_model, last_14_prices, last_date, scaler_X, scaler_y, features_to_use, days=FORECAST_DAYS
    )
    
    # 5. Visualization
    best_preds = results[best_model_name]['Predictions']
    plot_results(y_test, best_preds, best_model_name, X_test, best_model, future_dates, future_preds_scaled)
    
    # Inverse transform predictions for business understanding
    actual_preds = scaler_y.inverse_transform(best_preds.reshape(-1, 1)).flatten()
    actual_y_test = scaler_y.inverse_transform(y_test.values.reshape(-1, 1)).flatten()
    
    # 6. Output & Saving Models
    print(f"Saving best model: {best_model_name}...")
    joblib.dump(best_model, 'best_model.pkl')
    
    print("Saving predictions to CSV...")
    output_df = pd.DataFrame({
        'Date': y_test.index,
        'Actual_Scaled': y_test.values,
        'Predicted_Scaled': best_preds,
        'Actual_Price': scaler_y.inverse_transform(y_test.values.reshape(-1, 1)).flatten(),
        'Predicted_Price': scaler_y.inverse_transform(best_preds.reshape(-1, 1)).flatten()
    })
    output_df.to_csv('predictions.csv', index=False)
    
    print("\nProject completed successfully!")

if __name__ == "__main__":
    main()
