# Oil-Price-Prediction-and-Trading-Dashboard
# Oil Price Prediction and Trading Dashboard

## Overview
An interactive dashboard for crude oil price forecasting and trading analysis using Machine Learning and Time Series Forecasting techniques. It combines LSTM, SARIMA, and Hybrid models to predict future oil prices and provides market insights through interactive visualizations.

## Key Features
- Crude oil price prediction using LSTM and SARIMA models.
- Hybrid forecasting by combining both models.
- Live crude oil price tracking using Yahoo Finance.
- WTI price conversion from USD to INR.
- Interactive dashboard with forecasting horizon selection.
- Trading alerts and backtesting analysis.
- Performance evaluation using RMSE, MAE, and MAPE.
- AI-powered chatbot for oil market-related queries.

## Technologies Used
- Python
- Streamlit
- Pandas, NumPy
- TensorFlow / Keras (LSTM)
- Statsmodels (SARIMA)
- Scikit-learn
- Yahoo Finance API
- Groq API

## Forecasting Models
1. **LSTM:** Learns historical price patterns to forecast future prices.
2. **SARIMA:** Captures trends and seasonal patterns in time-series data.
3. **Hybrid Model:** Combines LSTM and SARIMA predictions for forecasting.

## Model Performance

| Model | RMSE | MAE | MAPE |
|---|---:|---:|---:|
| LSTM | 3.45 | 2.10 | 2.5% |
| SARIMA | 4.20 | 2.80 | 3.2% |
| Hybrid | 3.10 | 1.95 | 2.2% |

## Objective
To develop an interactive oil price forecasting and trading dashboard that combines predictive models, live market data, and analytical tools to support data-driven market insights.
