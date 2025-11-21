"""
Streamlit Dashboard for Clothing Sales Data
This file is generated and customized by the LangGraph Agent
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="Clothing Sales Dashboard",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define color palette
COLORS = {
    'green': '#2ECC71',
    'blue': '#3498DB',
    'red': '#E74C3C',
    'orange': '#F39C12',
    'pink': '#FF69B4'
}

# Custom CSS for styling
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .title-main {
        color: #2c3e50;
        text-align: center;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown(
    '<div class="title-main">👗 Clothing Sales Dashboard</div>',
    unsafe_allow_html=True
)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("Clothing Sales Data.csv")
    df['saleDate'] = pd.to_datetime(df['saleDate'], errors='coerce')
    return df

df = load_data()

# Sidebar filters
st.sidebar.header("🔍 Filters")
date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(df['saleDate'].min().date(), df['saleDate'].max().date()),
    key="date_range"
)

selected_category = st.sidebar.multiselect(
    "Product Category",
    options=df['productCategory'].unique(),
    default=df['productCategory'].unique()
)

selected_status = st.sidebar.multiselect(
    "Sale Status",
    options=df['status'].unique(),
    default=df['status'].unique()
)

selected_channel = st.sidebar.multiselect(
    "Sales Channel",
    options=df['salesChannel'].unique(),
    default=df['salesChannel'].unique()
)

# Apply filters
df_filtered = df[
    (df['saleDate'].dt.date >= date_range[0]) &
    (df['saleDate'].dt.date <= date_range[1]) &
    (df['productCategory'].isin(selected_category)) &
    (df['status'].isin(selected_status)) &
    (df['salesChannel'].isin(selected_channel))
]

# Key Metrics
st.subheader("📊 Key Metrics")
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Total Sales", f"${df_filtered['totalAmount'].sum():,.2f}")
with col2:
    st.metric("Total Profit", f"${(df_filtered['totalAmount'].sum() - df_filtered['totalCost'].sum()):,.2f}")
with col3:
    st.metric("Orders Count", len(df_filtered))
with col4:
    st.metric("Avg Order Value", f"${df_filtered['totalAmount'].mean():,.2f}")
with col5:
    st.metric("Profit Margin", f"{((df_filtered['totalAmount'].sum() - df_filtered['totalCost'].sum()) / df_filtered['totalAmount'].sum() * 100):.1f}%")

st.divider()

# Create tabs for different sections
tab1, tab2, tab3, tab4 = st.tabs(["📈 Sales Analysis", "🎨 Category Analysis", "📍 Location Analysis", "🛍️ Product Analysis"])

# TAB 1: Sales Analysis
with tab1:
    col1, col2 = st.columns(2)
    
    # Bar Chart 1: Sales by Category
    with col1:
        st.subheader("Sales by Product Category")
        sales_by_category = df_filtered.groupby('productCategory')['totalAmount'].sum().sort_values(ascending=False)
        fig1 = px.bar(
            x=sales_by_category.values,
            y=sales_by_category.index,
            orientation='h',
            labels={'x': 'Total Sales ($)', 'y': 'Category'},
            color=sales_by_category.values,
            color_continuous_scale=['#2ECC71', '#3498DB', '#F39C12', '#E74C3C', '#FF69B4']
        )
        fig1.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)
    
    # Bar Chart 2: Units Sold by Category
    with col2:
        st.subheader("Units Sold by Category")
        units_by_category = df_filtered.groupby('productCategory')['quantity'].sum().sort_values(ascending=False)
        fig2 = px.bar(
            x=units_by_category.index,
            y=units_by_category.values,
            labels={'x': 'Category', 'y': 'Units'},
            color=units_by_category.values,
            color_continuous_scale=['#FF69B4', '#E74C3C', '#F39C12', '#3498DB', '#2ECC71']
        )
        fig2.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)
    
    # Line Chart 1: Daily Sales Trend
    st.subheader("Daily Sales Trend")
    daily_sales = df_filtered.groupby(df_filtered['saleDate'].dt.date)['totalAmount'].sum()
    fig3 = px.line(
        x=daily_sales.index,
        y=daily_sales.values,
        labels={'x': 'Date', 'y': 'Total Sales ($)'},
        line_shape='spline'
    )
    fig3.update_traces(line=dict(color=COLORS['blue'], width=3))
    fig3.update_layout(height=400, hovermode='x unified')
    st.plotly_chart(fig3, use_container_width=True)
    
    # Line Chart 2: Cumulative Revenue
    st.subheader("Cumulative Revenue Over Time")
    daily_sales_cumsum = df_filtered.groupby(df_filtered['saleDate'].dt.date)['totalAmount'].sum().cumsum()
    fig4 = px.line(
        x=daily_sales_cumsum.index,
        y=daily_sales_cumsum.values,
        labels={'x': 'Date', 'y': 'Cumulative Revenue ($)'},
        line_shape='spline'
    )
    fig4.update_traces(line=dict(color=COLORS['green'], width=3))
    fig4.update_layout(height=400, hovermode='x unified')
    st.plotly_chart(fig4, use_container_width=True)

# TAB 2: Category Analysis
with tab2:
    col1, col2 = st.columns(2)
    
    # Pie Chart 1: Sales Distribution by Category
    with col1:
        st.subheader("Sales Distribution by Category")
        sales_dist = df_filtered.groupby('productCategory')['totalAmount'].sum()
        fig5 = px.pie(
            names=sales_dist.index,
            values=sales_dist.values,
            color_discrete_sequence=[COLORS['green'], COLORS['blue'], COLORS['red'], COLORS['orange'], COLORS['pink']]
        )
        fig5.update_layout(height=400)
        st.plotly_chart(fig5, use_container_width=True)
    
    # Donut Chart: Order Status Distribution
    with col2:
        st.subheader("Order Status Distribution")
        status_dist = df_filtered['status'].value_counts()
        fig6 = go.Figure(data=[go.Pie(
            labels=status_dist.index,
            values=status_dist.values,
            hole=0.4,
            marker=dict(colors=[COLORS['green'], COLORS['blue'], COLORS['red'], COLORS['orange']])
        )])
        fig6.update_layout(height=400)
        st.plotly_chart(fig6, use_container_width=True)
    
    # Pie Chart 2: Sales by Product Color
    st.subheader("Sales by Product Color")
    color_dist = df_filtered.groupby('productColor')['totalAmount'].sum().sort_values(ascending=False).head(10)
    fig7 = px.pie(
        names=color_dist.index,
        values=color_dist.values,
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig7.update_layout(height=400)
    st.plotly_chart(fig7, use_container_width=True)

# TAB 3: Location Analysis
with tab3:
    col1, col2 = st.columns(2)
    
    # Top Locations
    with col1:
        st.subheader("Top 10 Locations by Sales")
        top_locations = df_filtered.groupby('location')['totalAmount'].sum().sort_values(ascending=False).head(10)
        fig8 = px.bar(
            x=top_locations.values,
            y=top_locations.index,
            orientation='h',
            labels={'x': 'Total Sales ($)', 'y': 'Location'},
            color=top_locations.values,
            color_continuous_scale=[COLORS['orange'], COLORS['red']]
        )
        fig8.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig8, use_container_width=True)
    
    # Sales Channel by Location
    with col2:
        st.subheader("Sales by Channel")
        channel_sales = df_filtered['salesChannel'].value_counts()
        fig9 = px.bar(
            x=channel_sales.index,
            y=channel_sales.values,
            labels={'x': 'Sales Channel', 'y': 'Count'},
            color=channel_sales.index,
            color_discrete_map={
                'online': COLORS['blue'],
                'in-store': COLORS['pink'],
                'mobile_app': COLORS['green']
            }
        )
        fig9.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig9, use_container_width=True)

# TAB 4: Product Analysis
with tab4:
    st.subheader("Top 15 Products by Sales")
    top_products = df_filtered.groupby('productName')['totalAmount'].sum().sort_values(ascending=False).head(15)
    fig10 = px.bar(
        x=top_products.values,
        y=top_products.index,
        orientation='h',
        labels={'x': 'Total Sales ($)', 'y': 'Product'},
        color=top_products.values,
        color_continuous_scale=[COLORS['pink'], COLORS['orange'], COLORS['red']]
    )
    fig10.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig10, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    # Best Selling Sizes
    with col1:
        st.subheader("Sales by Product Size")
        size_sales = df_filtered.groupby('productSize')['quantity'].sum().sort_values(ascending=False)
        fig11 = px.bar(
            x=size_sales.index,
            y=size_sales.values,
            labels={'x': 'Size', 'y': 'Units Sold'},
            color=size_sales.values,
            color_continuous_scale=[COLORS['green'], COLORS['blue']]
        )
        fig11.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig11, use_container_width=True)
    
    # Profit by Product
    with col2:
        st.subheader("Profit by Top Products")
        df_filtered['profit'] = df_filtered['totalAmount'] - df_filtered['totalCost']
        top_profit = df_filtered.groupby('productName')['profit'].sum().sort_values(ascending=False).head(10)
        fig12 = px.bar(
            x=top_profit.index,
            y=top_profit.values,
            labels={'x': 'Product', 'y': 'Profit ($)'},
            color=top_profit.values,
            color_continuous_scale=[COLORS['red'], COLORS['green']]
        )
        fig12.update_layout(height=400, showlegend=False, xaxis_tickangle=-45)
        st.plotly_chart(fig12, use_container_width=True)

# Footer
st.divider()
st.markdown(
    f"<div style='text-align: center; color: #7f8c8d;'>"
    f"Dashboard generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
    f"Data filtered to {len(df_filtered)} records</div>",
    unsafe_allow_html=True
)
