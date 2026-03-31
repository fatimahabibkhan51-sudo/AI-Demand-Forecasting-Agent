import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

def forecast_sales(data, steps=30):
    """
    Fits an ARIMA model and predicts future sales.
    :param data: Series or list of historical sales.
    :param steps: Number of days to forecast.
    :return: Forecasted values.
    """
    # Initialize and fit the ARIMA model
    # Order (5,1,0) assumes autoregression, differencing, and no moving average
    model = ARIMA(data, order=(5, 1, 0))
    model_fit = model.fit()
    
    # Generate the forecast
    forecast = model_fit.forecast(steps=steps)
    return forecast

def calculate_inventory_metrics(forecast, lead_time=7, service_level=1.65):
    """
    Calculates safety stock and reorder point based on the forecast.
    :param forecast: The array/series of forecasted values.
    :param lead_time: Days until a new shipment arrives (default 7).
    :param service_level: Z-score (1.65 represents a 95% service level).
    :return: (safety_stock, reorder_point)
    """
    # Calculate average daily demand and volatility from the forecast
    avg_demand = np.mean(forecast)
    std_demand = np.std(forecast)

    # Safety Stock formula: Z * σ * sqrt(Lead Time)
    safety_stock = service_level * std_demand * np.sqrt(lead_time)
    
    # Reorder Point formula: (Average Demand * Lead Time) + Safety Stock
    reorder_point = (avg_demand * lead_time) + safety_stock

    return safety_stock, reorder_point