import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
import joblib

def main():
    print("Fetching data to train the simple Web App Model...")
    df = yf.download("CL=F", period="10y", interval="1d")
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
        
    df.reset_index(inplace=True)
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    # We just need Close price
    df_feat = df[['Close']].copy()
    
    # Feature Engineering for the web app: 
    # Just the 3 previous days to make the UX simple.
    df_feat['Price_Yesterday'] = df_feat['Close'].shift(1)
    df_feat['Price_2_Days_Ago'] = df_feat['Close'].shift(2)
    df_feat['Price_3_Days_Ago'] = df_feat['Close'].shift(3)
    
    df_feat.dropna(inplace=True)
    
    # The target is the Close price "today"
    y = df_feat['Close']
    X = df_feat[['Price_Yesterday', 'Price_2_Days_Ago', 'Price_3_Days_Ago']]
    
    # Scale
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1))
    
    # Train Simple Model
    print("Training Simple Linear Regression Model...")
    model = LinearRegression()
    model.fit(X_scaled, y_scaled)
    
    # Save Model and Scalers
    joblib.dump(model, 'web_model.pkl')
    joblib.dump(scaler_X, 'web_scaler_X.pkl')
    joblib.dump(scaler_y, 'web_scaler_y.pkl')
    
    print("Saved web_model.pkl, web_scaler_X.pkl, and web_scaler_y.pkl successfully!")

if __name__ == "__main__":
    main()
