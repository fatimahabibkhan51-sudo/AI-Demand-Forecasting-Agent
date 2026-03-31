import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose
from forecast import forecast_sales, calculate_inventory_metrics

# 1. Page Configuration
st.set_page_config(page_title="AI Demand Forecasting Agent Pro", layout="wide")
st.title("🤖 AI Demand Forecasting Agent")

uploaded_file = st.file_uploader("Upload Sales CSV", type=["csv"])

if uploaded_file:
    # Data Loading
    df = pd.read_csv(uploaded_file)
    date_col = 'Date' if 'Date' in df.columns else 'Order Date'
    
    # Ensure necessary columns exist
    if date_col in df.columns and 'Sales' in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col)

        # --- SIDEBAR: CONTROL PANEL ---
        st.sidebar.header("Control Panel")
        lead_time = st.sidebar.slider("Lead Time (days)", 1, 30, 7)
        service_level = st.sidebar.selectbox("Service Level (Confidence)", options=[1.65, 1.96, 2.33], index=1)
        current_stock = st.sidebar.number_input("Current Stock Level", min_value=0, value=100)
        
        # Interactive Growth Simulator Slider
        st.sidebar.divider()
        st.sidebar.subheader("📈 Scenario Planner")
        growth_scenario = st.sidebar.slider("Simulated Growth Rate (%)", -20, 50, 0)

        # --- 1. MARKET TREND & DECOMPOSITION ---
        st.markdown("## 📈 Market Trend & Patterns")
        monthly_sales = df.resample('M', on=date_col)['Sales'].sum()
        
        col_t1, col_t2 = st.columns([2, 1])
        
        with col_t1:
            monthly_sales_ma = monthly_sales.rolling(window=3).mean()
            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(x=monthly_sales.index, y=monthly_sales, mode='lines+markers', name='Actual Sales'))
            fig_trend.add_trace(go.Scatter(x=monthly_sales_ma.index, y=monthly_sales_ma, mode='lines', name='3-Mo Moving Avg'))
            st.plotly_chart(fig_trend, use_container_width=True)
            
        with col_t2:
            st.write("### 📊 Seasonal Decomposition")
            if len(monthly_sales) >= 4:
                result = seasonal_decompose(monthly_sales, model='additive')
                st.write("Trend Component")
                st.line_chart(result.trend)
                st.write("Seasonal Component")
                st.line_chart(result.seasonal)
            else:
                st.warning("Need more monthly data for decomposition.")

        # --- 2. ADVANCED MARKET METRICS ---
        st.divider()
        st.markdown("## 💰 Market Value & Risk Analysis")
        
        total_revenue = df['Sales'].sum()
        avg_order = df['Sales'].mean()
        volatility_index = df['Sales'].std() / df['Sales'].mean()
        
        if 'Quantity' in df.columns:
            df['Price'] = df['Sales'] / df['Quantity']
            correlation = df['Price'].corr(df['Quantity'])
        else:
            correlation = 0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Revenue", f"${total_revenue:,.2f}")
        m2.metric("Avg Order Value", f"${avg_order:,.2f}")
        m3.metric("Demand Volatility", f"{volatility_index:.2f}", help="Higher means less predictable")
        m4.metric("Price-Demand Corr", f"{correlation:.2f}")

        # --- 3. FUTURE FORECAST & GROWTH SCENARIO ---
        st.divider()
        st.subheader("🚀 30-Day Future Forecast & Simulation")
        
        forecast = forecast_sales(df['Sales'], steps=30)
        adjusted_forecast = forecast * (1 + growth_scenario/100)
        
        last_date = df[date_col].max()
        forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30)

        forecast_std = np.std(forecast)
        upper_bound = adjusted_forecast + (1.96 * forecast_std)
        lower_bound = adjusted_forecast - (1.96 * forecast_std)

        fig_forecast = go.Figure()
        fig_forecast.add_trace(go.Scatter(x=forecast_dates, y=adjusted_forecast, mode='lines', name='Adjusted Forecast', line=dict(color='blue', width=4)))
        fig_forecast.add_trace(go.Scatter(x=forecast_dates, y=upper_bound, mode='lines', name='Upper Bound', line=dict(dash='dash', color='rgba(0,200,0,0.5)')))
        fig_forecast.add_trace(go.Scatter(x=forecast_dates, y=lower_bound, mode='lines', name='Lower Bound', fill='tonexty', line=dict(dash='dash', color='rgba(200,0,0,0.5)')))
        st.plotly_chart(fig_forecast, use_container_width=True)

        # --- 4. MONTE CARLO SIMULATION (NEW SECTION) ---
        st.divider()
        st.subheader("🎲 Monte Carlo Risk Simulation")
        st.write("Visualizing 1,000 random demand scenarios based on historical volatility.")
        
        # Simulation Logic
        n_simulations = 1000
        simulation_df = pd.DataFrame()
        
        for i in range(n_simulations):
            # Generate random variations based on forecast mean and standard deviation
            sim_path = np.random.normal(adjusted_forecast, forecast_std)
            # Ensure no negative sales
            sim_path = np.maximum(sim_path, 0)
            simulation_df[f'Sim_{i}'] = sim_path

        # Plotly Simulation Chart
        fig_sim = go.Figure()
        # Plot first 50 paths to keep chart fast
        for i in range(50):
            fig_sim.add_trace(go.Scatter(x=forecast_dates, y=simulation_df.iloc[:, i], 
                                         line=dict(width=0.5, color='rgba(100, 100, 255, 0.1)'),
                                         showlegend=False))
        
        fig_sim.add_trace(go.Scatter(x=forecast_dates, y=adjusted_forecast, 
                                     line=dict(color='red', width=3), name='Expected Mean'))
        
        st.plotly_chart(fig_sim, use_container_width=True)

        # Histogram of Total Sales Probability
        total_simulated_sales = simulation_df.sum()
        fig_hist = go.Figure(data=[go.Histogram(x=total_simulated_sales, nbinsx=30, marker_color='skyblue')])
        fig_hist.update_layout(title="Probability Distribution of Total 30-Day Sales", xaxis_title="Total Units Sold", yaxis_title="Frequency")
        st.plotly_chart(fig_hist, use_container_width=True)

        # --- 5. INVENTORY INTELLIGENCE ---
        st.divider()
        safety_stock, reorder_point = calculate_inventory_metrics(adjusted_forecast, lead_time, service_level)
        
        col_inv1, col_inv2 = st.columns(2)
        with col_inv1:
            st.info(f"### 📦 Reorder Point: {reorder_point:.0f} units")
            st.write(f"Safety Stock needed: *{safety_stock:.2f} units*")
        
        with col_inv2:
            if current_stock < reorder_point:
                st.error("🚨 *STOCK ALERT:* Current stock is too low! Order immediately.")
            else:
                st.success("✅ *STOCK SAFE:* You have enough stock to cover lead time.")

        # --- 6. RAW DATA ---
        if st.checkbox("Show Raw Calculation Data"):
            st.write(pd.DataFrame({'Date': forecast_dates, 'Forecast': adjusted_forecast, 'Lower': lower_bound, 'Upper': upper_bound}))

    else:
        st.error(f"Error: CSV must contain '{date_col}' and 'Sales' columns.")
else:
    st.info("👋 Market analysis ke liye Sales CSV file upload karein.")