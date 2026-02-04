"""
Streamlit Dashboard for Renewable Energy Forecasting

Real-time monitoring and visualization dashboard for solar energy facilities
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import requests
import json
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Page configuration
st.set_page_config(
    page_title="Renewable Energy Forecasting Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API endpoint (default to local)
API_URL = os.getenv("API_URL", "http://localhost:8000")


@st.cache_data(ttl=300)
def fetch_facilities():
    """Fetch list of facilities from API"""
    try:
        response = requests.get(f"{API_URL}/facilities", timeout=5)
        if response.status_code == 200:
            return response.json()["facilities"]
    except:
        pass
    return []


@st.cache_data(ttl=60)
def fetch_health_status():
    """Fetch API health status"""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None


def generate_sample_data(facility_id: str, hours: int = 168):
    """Generate sample data for visualization (if API unavailable)"""
    dates = pd.date_range(end=datetime.now(), periods=hours, freq='H')
    
    # Simulate realistic solar power generation
    hours_of_day = dates.hour
    day_of_year = dates.dayofyear
    
    power = np.maximum(0,
        5 * np.sin(np.pi * (hours_of_day - 6) / 12) *
        (1 + 0.3 * np.sin(2 * np.pi * day_of_year / 365)) +
        np.random.normal(0, 0.5, len(dates))
    )
    
    irradiance = power * 200 + np.random.normal(0, 50, len(dates))
    temperature = 20 + 10 * np.sin(2 * np.pi * day_of_year / 365) + \
                  5 * np.sin(2 * np.pi * hours_of_day / 24) + \
                  np.random.normal(0, 2, len(dates))
    
    return pd.DataFrame({
        'timestamp': dates,
        'power_mw': power,
        'irradiance': irradiance,
        'temperature': temperature,
        'facility_id': facility_id
    })


def make_prediction(facility_id: str, sequence_data: list):
    """Make prediction via API"""
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={
                "facility_id": facility_id,
                "sequence_data": sequence_data,
                "model_type": "tensorflow"
            },
            timeout=10
        )
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"API Error: {e}")
    return None


def get_recommendations(facility_id: str, metrics: dict):
    """Get optimization recommendations"""
    try:
        response = requests.post(
            f"{API_URL}/recommend",
            json={
                "facility_id": facility_id,
                "current_metrics": metrics
            },
            timeout=10
        )
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"API Error: {e}")
    return None


def main():
    """Main dashboard application"""
    
    # Title and header
    st.title("☀️ Renewable Energy Forecasting Dashboard")
    st.markdown("Real-time monitoring and forecasting for solar energy facilities")
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # API status
    health = fetch_health_status()
    if health:
        st.sidebar.success("✅ API Connected")
        st.sidebar.json(health)
    else:
        st.sidebar.warning("⚠️ API Not Available - Using Sample Data")
    
    # Facility selection
    facilities = fetch_facilities()
    if facilities:
        facility_options = [f["id"] for f in facilities]
    else:
        facility_options = [f"FACILITY_{i:02d}" for i in range(1, 13)]
    
    selected_facility = st.sidebar.selectbox(
        "Select Facility",
        facility_options,
        index=0
    )
    
    # Time range selection
    time_range = st.sidebar.selectbox(
        "Time Range",
        ["Last 24 Hours", "Last 7 Days", "Last 30 Days"],
        index=1
    )
    
    hours_map = {"Last 24 Hours": 24, "Last 7 Days": 168, "Last 30 Days": 720}
    hours = hours_map[time_range]
    
    # Load data
    with st.spinner("Loading data..."):
        df = generate_sample_data(selected_facility, hours)
    
    # Main metrics
    st.header("📊 Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        current_power = df['power_mw'].iloc[-1]
        st.metric("Current Power Output", f"{current_power:.2f} MW")
    
    with col2:
        avg_power = df['power_mw'].mean()
        st.metric("Average Power", f"{avg_power:.2f} MW")
    
    with col3:
        max_power = df['power_mw'].max()
        st.metric("Peak Power", f"{max_power:.2f} MW")
    
    with col4:
        total_energy = df['power_mw'].sum() / 1000  # Convert to MWh
        st.metric("Total Energy", f"{total_energy:.2f} MWh")
    
    # Charts
    st.header("📈 Power Generation Trends")
    
    # Power generation over time
    fig_power = go.Figure()
    fig_power.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['power_mw'],
        mode='lines',
        name='Power Output',
        line=dict(color='#FFA500', width=2)
    ))
    fig_power.update_layout(
        title="Power Generation Over Time",
        xaxis_title="Time",
        yaxis_title="Power (MW)",
        hovermode='x unified',
        height=400
    )
    st.plotly_chart(fig_power, use_container_width=True)
    
    # Multi-metric chart
    col1, col2 = st.columns(2)
    
    with col1:
        fig_irradiance = px.line(
            df, x='timestamp', y='irradiance',
            title="Solar Irradiance",
            labels={'irradiance': 'Irradiance (W/m²)', 'timestamp': 'Time'}
        )
        st.plotly_chart(fig_irradiance, use_container_width=True)
    
    with col2:
        fig_temp = px.line(
            df, x='timestamp', y='temperature',
            title="Temperature",
            labels={'temperature': 'Temperature (°C)', 'timestamp': 'Time'},
            color_discrete_sequence=['red']
        )
        st.plotly_chart(fig_temp, use_container_width=True)
    
    # Forecasting section
    st.header("🔮 Energy Forecasting")
    
    if st.button("Generate 24-Hour Forecast"):
        with st.spinner("Generating forecast..."):
            # Prepare sequence data (last 24 hours)
            recent_data = df.tail(24)
            sequence_data = recent_data[['power_mw', 'irradiance', 'temperature']].values.tolist()
            
            prediction = make_prediction(selected_facility, sequence_data)
            
            if prediction:
                st.success("Forecast generated successfully!")
                
                # Display forecast
                forecast_df = pd.DataFrame({
                    'timestamp': pd.to_datetime(prediction['timestamps']),
                    'predicted_power': prediction['predictions']
                })
                
                fig_forecast = go.Figure()
                
                # Historical data
                fig_forecast.add_trace(go.Scatter(
                    x=df['timestamp'].tail(24),
                    y=df['power_mw'].tail(24),
                    mode='lines',
                    name='Historical',
                    line=dict(color='blue', width=2)
                ))
                
                # Forecast
                fig_forecast.add_trace(go.Scatter(
                    x=forecast_df['timestamp'],
                    y=forecast_df['predicted_power'],
                    mode='lines+markers',
                    name='Forecast',
                    line=dict(color='green', width=2, dash='dash')
                ))
                
                fig_forecast.update_layout(
                    title="24-Hour Energy Forecast",
                    xaxis_title="Time",
                    yaxis_title="Power (MW)",
                    hovermode='x unified',
                    height=400
                )
                
                st.plotly_chart(fig_forecast, use_container_width=True)
                
                # Forecast metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Forecast Mean", f"{prediction['metrics']['mean']:.2f} MW")
                with col2:
                    st.metric("Forecast Max", f"{prediction['metrics']['max']:.2f} MW")
                with col3:
                    st.metric("Forecast Min", f"{prediction['metrics']['min']:.2f} MW")
            else:
                st.error("Failed to generate forecast. API may be unavailable.")
    
    # Optimization recommendations
    st.header("💡 Optimization Recommendations")
    
    if st.button("Get Recommendations"):
        with st.spinner("Analyzing facility metrics..."):
            # Calculate current metrics
            current_metrics = {
                'capacity_utilization': df['power_mw'].iloc[-1] / 10.0,  # Assuming 10 MW capacity
                'inverter_health': 0.92 - np.random.rand() * 0.1,
                'panel_health': 0.88 - np.random.rand() * 0.1,
                'temp_delta': df['temperature'].iloc[-1] - 20,
                'ac_power_mw': df['power_mw'].iloc[-1],
                'irradiance_normalized': df['irradiance'].iloc[-1] / 1000
            }
            
            recommendation = get_recommendations(selected_facility, current_metrics)
            
            if recommendation:
                priority_color = {
                    'CRITICAL': '🔴',
                    'HIGH': '🟠',
                    'MEDIUM': '🟡',
                    'LOW': '🟢'
                }
                
                priority = recommendation.get('priority', 'LOW')
                st.markdown(f"### {priority_color.get(priority, '⚪')} Priority: {priority}")
                
                st.markdown("#### Recommendations:")
                st.markdown(recommendation['recommendations'])
                
                with st.expander("View Metrics Analyzed"):
                    st.json(recommendation['metrics_analyzed'])
            else:
                st.warning("Recommendations unavailable. API may be offline.")
    
    # Data table
    with st.expander("View Raw Data"):
        st.dataframe(df.tail(100), use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "Renewable Energy Forecasting System v1.0.0"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
