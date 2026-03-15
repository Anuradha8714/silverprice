import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error
from datetime import date, timedelta

st.set_page_config(page_title="Silver Price Predictor", layout="wide")
st.title("📈 Silver Price Prediction (SI=F)")
st.markdown("Extracting the last 5 years of Silver price using Yahoo Finance and predicting for the next 1 year.")

@st.cache_data
def load_data():
    ticker = "SI=F"
    end_date = date.today()
    start_date = end_date - timedelta(days=5*365)
    
    # Download data
    data = yf.download(ticker, start=start_date, end=end_date)
    
    # Check for MultiIndex columns from newer yfinance versions
    if isinstance(data.columns, pd.MultiIndex):
        # We just want the single ticker data
        data.columns = pd.Index([e[0] for e in data.columns.tolist()])
        
    data.reset_index(inplace=True)
    return data

with st.spinner('Fetching historical data from Yahoo Finance...'):
    df_raw = load_data()

st.subheader("Historical Data (Last 5 Years)")
st.dataframe(df_raw.tail())

# Prepare data
df = df_raw[['Date', 'Close']].copy()
# If Close has multiple columns (which shouldn't happen after our fix, but just in case)
if isinstance(df['Close'], pd.DataFrame):
     df['Close'] = df['Close'].iloc[:, 0]
     
df = df.dropna()
df.set_index('Date', inplace=True)

# Resample to monthly frequency (average of the month)
df_monthly = df.resample('ME').mean()

st.subheader("Historical Trend")
fig1, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(df.index, df['Close'], label='Daily Close Price', color='blue', alpha=0.6)
ax1.plot(df_monthly.index, df_monthly['Close'], label='Monthly Average', color='orange', linewidth=2)
ax1.set_xlabel('Date')
ax1.set_ylabel('Silver Price (USD)')
ax1.legend()
ax1.grid(True)
st.pyplot(fig1)

# Fit Exponential Smoothing model
model = ExponentialSmoothing(
    df_monthly['Close'],
    trend='add',
    seasonal='add',
    seasonal_periods=12,
    initialization_method="estimated"
)
try:
    fitted_model = model.fit()
    
    # Get in-sample predictions to calculate RMSE
    insample_predictions = fitted_model.fittedvalues
    rmse = np.sqrt(mean_squared_error(df_monthly['Close'], insample_predictions))
    
    # Forecast for 1 year (12 months)
    forecast_steps = 12
    forecast = fitted_model.forecast(forecast_steps)
    
    # Create forecast index
    last_date = df_monthly.index[-1]
    forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=forecast_steps, freq='ME')
    forecast.index = forecast_index
    
    st.subheader(f"Model Performance")
    st.info(f"Root Mean Squared Error (RMSE) on monthly data: **{rmse:.4f}**")
    
    st.subheader("1-Year Price Forecast")
    fig2, ax2 = plt.subplots(figsize=(12, 5))
    ax2.plot(df_monthly.index, df_monthly['Close'], label='Historical Monthly', color='blue')
    ax2.plot(forecast.index, forecast, label='Forecast (1 Year)', color='green', marker='o')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Silver Price (USD)')
    ax2.legend()
    ax2.grid(True)
    st.pyplot(fig2)
    
except Exception as e:
    st.error(f"Error fitting the model: {e}")

st.markdown("---")
st.markdown("Developed with Streamlit & statsmodels")
