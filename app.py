from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import os
import matplotlib
matplotlib.use('Agg') # Necessary for drawing plots in Flask without GUI errors

app = Flask(__name__)

# Load the model and scalers at startup
MODEL_PATH = 'web_model.pkl'
SCALER_X_PATH = 'web_scaler_X.pkl'
SCALER_Y_PATH = 'web_scaler_y.pkl'

try:
    model = joblib.load(MODEL_PATH)
    scaler_X = joblib.load(SCALER_X_PATH)
    scaler_y = joblib.load(SCALER_Y_PATH)
    print("Model and scalers loaded successfully.")
except Exception as e:
    print(f"Error loading model/scalers: {e}")
    model = None
    scaler_X = None
    scaler_y = None

def generate_recent_trends_plot():
    """Fetches the last 30 days of WTI crude oil and generates a plot."""
    try:
        data = yf.download("CL=F", period="1mo", interval="1d")
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)
            
        plt.figure(figsize=(10, 5))
        plt.plot(data.index, data['Close'], marker='o', color='#1f77b4', linewidth=2)
        plt.title('Recent Oil Price Trends (Last 30 Days)', fontsize=14)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Price (USD)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # Save to static folder
        if not os.path.exists('static'):
            os.makedirs('static')
            
        plot_path = os.path.join('static', 'recent_trends.png')
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        return True
    except Exception as e:
        print(f"Failed to generate plot: {e}")
        return False

import pandas as pd

@app.route('/')
def home():
    # Attempt to generate the latest trends plot when the homepage is loaded
    generate_recent_trends_plot()
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler_X is None or scaler_y is None:
        return jsonify({'error': 'Server Model Not Loaded Properly.'}), 500
        
    try:
        # Expecting JSON data from frontend: 
        # {"price_today": 80.5, "price_yesterday": 81.2, "price_2_days_ago": 82.0}
        data = request.get_json()
        
        price_today = float(data.get('price_today'))
        price_yesterday = float(data.get('price_yesterday'))
        price_2_days_ago = float(data.get('price_2_days_ago'))
        
        # The model was trained with: [Price_Yesterday, Price_2_Days_Ago, Price_3_Days_Ago]
        # So to predict TOMORROW, our features are: [price_today, price_yesterday, price_2_days_ago]
        features = np.array([[price_today, price_yesterday, price_2_days_ago]])
        
        # Scale input
        features_scaled = scaler_X.transform(features)
        
        # Predict
        prediction_scaled = model.predict(features_scaled)
        
        # Inverse transform
        prediction_actual = scaler_y.inverse_transform(prediction_scaled)[0][0]
        
        # Return success
        return jsonify({
            'success': True,
            'prediction': round(float(prediction_actual), 2)
        })
        
    except ValueError:
        return jsonify({'success': False, 'error': 'Invalid input. Please enter numbers only.'}), 400
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    # Running locally
    app.run(debug=True, port=5000)
