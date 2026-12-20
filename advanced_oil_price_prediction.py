import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings("ignore")

def fetch_multivariate_data(period="10y"):
    """
    Fetch multiple economic indicators to form a hybrid dataset.
    Tickers:
      - CL=F: WTI Crude Oil
      - GC=F: Gold
      - DX-Y.NYB: US Dollar Index
      - ^GSPC: S&P 500 Index
    """
    tickers = {
        "Oil": "CL=F",
        "Gold": "GC=F",
        "USD_Index": "DX-Y.NYB",
        "SP500": "^GSPC"
    }
    
    print("Fetching advanced multivariate datasets...")
    df_merged = pd.DataFrame()
    
    for name, ticker in tickers.items():
        print(f"Downloading {name} ({ticker})...")
        data = yf.download(ticker, period=period, interval="1d")
        
        # yfinance sometimes returns a MultiIndex column DataFrame depending on the version
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)
            
        # We only need the 'Close' price for our features
        close_data = data[['Close']].copy()
        close_data.rename(columns={'Close': name}, inplace=True)
        
        if df_merged.empty:
            df_merged = close_data
        else:
            # Outer join to align by Date index
            df_merged = df_merged.join(close_data, how='outer')
            
    return df_merged

def preprocess_and_engineer_features(df):
    """
    Handle missing values, create lag/rolling features, and remove collinearity.
    """
    print("\nPreprocessing data...")
    # 1. Handle Missing Values
    # Different markets have different holidays. Forward fill then backward fill.
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    # Target variable: 'Oil' price of TODAY
    # To predict TODAY's Oil price without data leakage, we can ONLY use
    # yesterday's (Lag 1) or older features of all indicators.
    
    df_feat = df.copy()
    
    print("Engineering features...")
    # 2. Lag Features
    lag_days = [1, 3, 7]
    for col in df.columns:
        for lag in lag_days:
            df_feat[f'{col}_Lag_{lag}'] = df_feat[col].shift(lag)
            
    # 3. Rolling Averages for Oil
    df_feat['Oil_Rolling_Mean_7'] = df_feat['Oil'].shift(1).rolling(window=7).mean()
    df_feat['Oil_Rolling_Std_7'] = df_feat['Oil'].shift(1).rolling(window=7).std()
    
    # 4. Extract time-based features
    df_feat['Month'] = df_feat.index.month
    df_feat['DayOfWeek'] = df_feat.index.dayofweek
    
    # Drop rows with NaN values created by shifting/rolling
    df_feat.dropna(inplace=True)
    
    # Target is Today's Oil
    y = df_feat['Oil']
    
    # Features must NOT include today's prices of Oil, Gold, USD, SP500 
    # to avoid data leakage (since they are concurrent).
    # We only use the engineered Lag and Rolling features.
    cols_to_drop = ['Oil', 'Gold', 'USD_Index', 'SP500']
    X = df_feat.drop(columns=cols_to_drop)
    
    # 5. Correlation Analysis and Feature Selection
    print("Performing correlation analysis...")
    corr_matrix = X.corr().abs()
    
    # Plot Correlation Matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, cmap='coolwarm', annot=False)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig('correlation_matrix.png')
    plt.close()
    
    # Identify highly correlated features to remove (> 0.90)
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > 0.90)]
    
    print(f"Dropping {len(to_drop)} highly correlated features to prevent multicollinearity.")
    X = X.drop(columns=to_drop)
    
    print(f"Final feature count: {X.shape[1]}")
    
    # 6. Normalization
    print("Normalizing features...")
    scaler_X = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler_X.fit_transform(X), columns=X.columns, index=X.index)
    
    # Target scale
    scaler_y = MinMaxScaler()
    y_scaled = pd.Series(scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten(), index=y.index)
    
    return X_scaled, y_scaled, X.columns, scaler_y, y

def train_and_compare_models(X_train, y_train, X_test, y_test):
    """
    Trains Random Forest and XGBoost, returning performance metrics.
    """
    print("\nTraining models...")
    results = {}
    models = {}
    
    # 1. Random Forest
    rf = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    
    results['Random Forest'] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, rf_preds)),
        'MAE': mean_absolute_error(y_test, rf_preds),
        'R2': r2_score(y_test, rf_preds),
        'Predictions': rf_preds
    }
    models['Random Forest'] = rf
    
    # 2. XGBoost
    xgb = XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42, objective='reg:squarederror')
    xgb.fit(X_train, y_train)
    xgb_preds = xgb.predict(X_test)
    
    results['XGBoost'] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, xgb_preds)),
        'MAE': mean_absolute_error(y_test, xgb_preds),
        'R2': r2_score(y_test, xgb_preds),
        'Predictions': xgb_preds
    }
    models['XGBoost'] = xgb
    
    print("\n--- Model Performance Comparison ---")
    print(f"{'Model':<15} | {'RMSE':<10} | {'MAE':<10} | {'R2 Score':<10}")
    print("-" * 52)
    for name, metrics in results.items():
        print(f"{name:<15} | {metrics['RMSE']:<10.4f} | {metrics['MAE']:<10.4f} | {metrics['R2']:<10.4f}")
        
    return results, models

def analyze_feature_importance(model, feature_names):
    """
    Extracts and visualizes Feature Importance from the XGBoost model.
    """
    print("\nAnalyzing feature importance...")
    importances = model.feature_importances_
    
    # Create DataFrame for easier sorting
    feat_imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False).head(15)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='viridis')
    plt.title('Top 15 Most Important Features driving Oil Prices (XGBoost)')
    plt.xlabel('Relative Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('multivariate_feature_importance.png')
    plt.close()
    
    print("Saved feature importance plot as multivariate_feature_importance.png")
    
    print("\n--- Feature Analysis Insights ---")
    print("The model indicates that the following top 3 factors have the highest predictive power for next-day oil prices:")
    for i, row in feat_imp_df.head(3).iterrows():
        print(f"- {row['Feature']} (Importance: {row['Importance']:.4f})")

def plot_predictions(y_test_actual, predictions, model_name, dates):
    """
    Plots the Actual vs Predicted prices.
    """
    plt.figure(figsize=(14, 6))
    
    # Plotting last 300 days for clarity
    plot_limit = -300
    
    plt.plot(dates[plot_limit:], y_test_actual[plot_limit:], color='blue', label='Actual WTI Price')
    plt.plot(dates[plot_limit:], predictions[plot_limit:], color='orange', label=f'Predicted Price ({model_name})', alpha=0.8)
    
    plt.title(f'Advanced Multivariate Prediction: Actual vs Predicted ({model_name})')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True)
    
    plt.savefig('multivariate_predictions.png')
    plt.close()
    print("Saved prediction plot as multivariate_predictions.png")

def main():
    # 1. Fetch Hybrid Data
    df_merged = fetch_multivariate_data(period="10y")
    
    # 2. Preprocessing & Feature Engineering
    X_scaled, y_scaled, feature_names, scaler_y, y_actual = preprocess_and_engineer_features(df_merged)
    
    # 3. Train-Test Split (Time Series Sequential Split: 80/20)
    split_idx = int(len(X_scaled) * 0.8)
    X_train, X_test = X_scaled.iloc[:split_idx], X_scaled.iloc[split_idx:]
    y_train, y_test = y_scaled.iloc[:split_idx], y_scaled.iloc[split_idx:]
    
    test_dates = y_scaled.index[split_idx:]
    y_test_actual = scaler_y.inverse_transform(y_test.values.reshape(-1, 1)).flatten()
    
    # 4. Model Training and Comparison
    results, models = train_and_compare_models(X_train, y_train, X_test, y_test)
    
    # We will use XGBoost as our primary analytical model here
    best_model_name = "XGBoost"
    best_model = models[best_model_name]
    best_preds_scaled = results[best_model_name]['Predictions']
    
    # Inverse transform predictions
    best_preds_actual = scaler_y.inverse_transform(best_preds_scaled.reshape(-1, 1)).flatten()
    
    # 5. Analysis
    analyze_feature_importance(best_model, feature_names)
    
    # 6. Visualization
    plot_predictions(y_test_actual, best_preds_actual, best_model_name, test_dates)
    
    print("\nAdvanced Pipeline executed successfully! Ready for resume portfolio.")

if __name__ == "__main__":
    main()
