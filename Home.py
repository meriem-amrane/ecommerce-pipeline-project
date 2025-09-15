import pandas as pd
import streamlit as st
import plotly.express as px
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os
from sqlalchemy.exc import SQLAlchemyError
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# Load environment variables
load_dotenv()

# Page config
st.set_page_config(
    page_title="E-commerce Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# Load custom CSS
with open('app/style.css') as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Database connection
@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_data():
    try:
        connection_string = "postgresql://neondb_owner:npg_0rujoZn4byLY@ep-withered-water-a8c7kc7f-pooler.eastus2.azure.neon.tech/neondb?sslmode=require"
        engine = create_engine(
            connection_string,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
            pool_timeout=30
        )
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            conn.commit()
        query = text("SELECT * FROM transformed_data")
        chunks = []
        for chunk in pd.read_sql(query, engine, chunksize=10000):
            chunks.append(chunk)
        if not chunks:
            st.error("No data found in the database.")
            return None
        df = pd.concat(chunks, ignore_index=True)
        timestamp_columns = ['order_purchase_timestamp', 'order_delivered_customer_date']
        for col in timestamp_columns:
            if col in df.columns:
                try:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                    df = df[df[col].notna()]
                except Exception as e:
                    st.warning(f"Warning: Could not convert {col} to datetime: {str(e)}")
        if df.empty:
            st.error("No valid data after processing.")
            return None
        return df
    except SQLAlchemyError as e:
        st.error(f"Database error: {str(e)}")
        return None
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

@st.cache_resource
def load_churn_model():
    return joblib.load("models/churn_logreg.joblib")

@st.cache_resource
def load_delivery_model():
    return joblib.load("models/delivery_predictor.py")

@st.cache_resource
def load_recommender():
    try:
        return joblib.load("models/product_recommender.joblib")
    except Exception as e:
        st.warning(f"Erreur lors du chargement du modèle : {e}")
        return None

@st.cache_data
def load_interactions():
    try:
        return pd.read_csv("data/transformed_data.csv")
    except Exception as e:
        st.warning(f"Erreur lors du chargement des données : {e}")
        return None

def load_recommender_model():
    try:
        return joblib.load("models/product_recommender.joblib")
    except Exception as e:
        st.warning(f"Erreur lors du chargement du modèle de recommandation : {e}")
        return None

df = load_data()

# Ajout navigation par boutons en haut de page
if 'page' not in st.session_state:
    st.session_state['page'] = 'Home'
col_home, col_model = st.columns([1,1])
with col_home:
    if st.button('🏠 Home'):
        st.session_state['page'] = 'Home'
with col_model:
    if st.button('🧠 Modélisation'):
        st.session_state['page'] = 'Modelisation'

if st.session_state['page'] == 'Home':
    if df is not None and not df.empty:
        try:
            min_date = pd.to_datetime(df['order_purchase_timestamp']).dt.date.min()
            max_date = pd.to_datetime(df['order_purchase_timestamp']).dt.date.max()
            st.sidebar.title("Filters")
            st.sidebar.subheader("Date Range")
            date_range = st.sidebar.date_input(
                "Select Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )
            st.sidebar.subheader("Product Category")
            all_categories = ['All'] + sorted(df['product_category_name'].unique().tolist())
            selected_category = st.sidebar.selectbox(
                "Select Category",
                options=all_categories,
                index=0
            )
            st.sidebar.subheader("Payment Method")
            all_payment_methods = ['All'] + sorted(df['payment_type'].unique().tolist())
            selected_payment = st.sidebar.selectbox(
                "Select Payment Method",
                options=all_payment_methods,
                index=0
            )
            st.sidebar.subheader("Order Status")
            all_statuses = ['All'] + sorted(df['order_status'].unique().tolist())
            selected_status = st.sidebar.selectbox(
                "Select Order Status",
                options=all_statuses,
                index=0
            )
            st.sidebar.subheader("Price Range")
            min_price = float(df['price'].min())
            max_price = float(df['price'].max())
            price_range = st.sidebar.slider(
                "Select Price Range ($)",
                min_value=min_price,
                max_value=max_price,
                value=(min_price, max_price)
            )
            filtered_df = df.copy()
            if len(date_range) == 2:
                start_date, end_date = date_range
                filtered_df = filtered_df[
                    (pd.to_datetime(filtered_df['order_purchase_timestamp']).dt.date >= start_date) &
                    (pd.to_datetime(filtered_df['order_purchase_timestamp']).dt.date <= end_date)
                ]
            if selected_category != 'All':
                filtered_df = filtered_df[filtered_df['product_category_name'] == selected_category]
            if selected_payment != 'All':
                filtered_df = filtered_df[filtered_df['payment_type'] == selected_payment]
            if selected_status != 'All':
                filtered_df = filtered_df[filtered_df['order_status'] == selected_status]
            filtered_df = filtered_df[
                (filtered_df['price'] >= price_range[0]) &
                (filtered_df['price'] <= price_range[1])
            ]
            st.sidebar.markdown("---")
            st.sidebar.subheader("Active Filters")
            st.sidebar.markdown(f"**Date Range:** {date_range[0]} to {date_range[1]}")
            st.sidebar.markdown(f"**Category:** {selected_category}")
            st.sidebar.markdown(f"**Payment Method:** {selected_payment}")
            st.sidebar.markdown(f"**Order Status:** {selected_status}")
            st.sidebar.markdown(f"**Price Range:** ${price_range[0]:,.2f} - ${price_range[1]:,.2f}")
            if st.sidebar.button("Clear All Filters"):
                st.rerun()
            st.title("E-commerce Analytics Dashboard")
            tab1, tab2, tab3 = st.tabs(["Business Overview", "Product Analysis", "Customer Insights"])
            with tab1:
                st.header("Business Overview")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    total_sales = filtered_df['price'].sum()
                    st.metric("Total Sales", f"${total_sales:,.2f}")
                    st.markdown('</div>', unsafe_allow_html=True)
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    total_orders = len(filtered_df['order_id'].unique())
                    st.metric("Total Orders", f"{total_orders:,}")
                    st.markdown('</div>', unsafe_allow_html=True)
                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    avg_order_value = total_sales / total_orders if total_orders > 0 else 0
                    st.metric("Average Order Value", f"${avg_order_value:,.2f}")
                    st.markdown('</div>', unsafe_allow_html=True)
                with col4:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    unique_customers = len(filtered_df['customer_id'].unique())
                    st.metric("Unique Customers", f"{unique_customers:,}")
                    st.markdown('</div>', unsafe_allow_html=True)
                st.subheader("Business Insights")
                col1, col2, col3 = st.columns(3)
                with col1:
                    payment_methods = filtered_df.groupby('payment_type')['price'].agg(['count', 'sum']).reset_index()
                    fig_payment = px.pie(payment_methods, values='count', names='payment_type', title="Payment Methods Distribution", color_discrete_sequence=px.colors.qualitative.Set3, height=500, width=360)
                    fig_payment.update_traces(textposition='inside', textinfo='percent+label')
                    st.plotly_chart(fig_payment, use_container_width=False, key="payment_methods_pie")
                with col2:
                    status_timeline = filtered_df.groupby([
                        pd.to_datetime(filtered_df['order_purchase_timestamp']).dt.date,
                        'order_status'])['order_id'].count().reset_index()
                    fig_status = px.line(status_timeline, x='order_purchase_timestamp', y='order_id', color='order_status', title="Order Status Timeline", labels={'order_purchase_timestamp': 'Date', 'order_id': 'Number of Orders', 'order_status': 'Status'}, height=500, width=360)
                    st.plotly_chart(fig_status, use_container_width=False, key="order_status_timeline")
                with col3:
                    customer_freq = filtered_df.groupby('customer_id').agg({'order_id': 'count', 'price': 'sum'}).reset_index()
                    fig_freq = px.scatter(customer_freq, x='order_id', y='price', title="Customer Purchase Frequency vs Total Spent", labels={'order_id': 'Number of Orders', 'price': 'Total Spent ($)'}, color_discrete_sequence=['#9C27B0'], height=500, width=360)
                    st.plotly_chart(fig_freq, use_container_width=False, key="overview_customer_freq")
            with tab2:
                st.header("Product Analysis")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    total_products = len(filtered_df['product_id'].unique())
                    st.metric("Total Products", f"{total_products:,}")
                    st.markdown('</div>', unsafe_allow_html=True)
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    avg_product_price = filtered_df['price'].mean()
                    st.metric("Average Product Price", f"${avg_product_price:,.2f}")
                    st.markdown('</div>', unsafe_allow_html=True)
                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    total_categories = len(filtered_df['product_category_name'].unique())
                    st.metric("Product Categories", f"{total_categories:,}")
                    st.markdown('</div>', unsafe_allow_html=True)
                st.subheader("Product Performance")
                col1, col2 = st.columns(2)
                with col1:
                    top_products = filtered_df.groupby('product_id').agg({'price': 'sum', 'order_id': 'count'}).reset_index()
                    top_products = top_products.sort_values('price', ascending=False).head(10)
                    fig_top_products = px.bar(top_products, x='product_id', y='price', title="Top 10 Products by Sales", labels={'product_id': 'Product ID', 'price': 'Total Sales ($)'}, width=500)
                    st.plotly_chart(fig_top_products, use_container_width=False, key="top_products_bar")
                    category_sales = filtered_df.groupby('product_category_name').agg({'price': 'sum', 'order_id': 'count'}).reset_index()
                    category_sales = category_sales.sort_values('price', ascending=False)
                    fig_category = px.pie(category_sales, values='price', names='product_category_name', title="Sales by Product Category", color_discrete_sequence=px.colors.qualitative.Set3, width=500)
                    fig_category.update_traces(textposition='inside', textinfo='percent+label')
                    st.plotly_chart(fig_category, use_container_width=False, key="category_sales_pie")
                with col2:
                    fig_price_dist = px.histogram(filtered_df, x='price', title="Product Price Distribution", labels={'price': 'Price ($)'}, nbins=50, width=500)
                    st.plotly_chart(fig_price_dist, use_container_width=False, key="price_dist_hist")
                    st.markdown("**Category Performance**")
                    category_stats = category_sales.sort_values('price', ascending=False)
                    st.dataframe(category_stats.style.format({'price': '${:,.2f}', 'order_id': '{:,.0f}'}), hide_index=True)
            with tab3:
                st.header("Customer Insights")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    repeat_customers = len(filtered_df.groupby('customer_id').filter(lambda x: len(x) > 1)['customer_id'].unique())
                    st.metric("Repeat Customers", f"{repeat_customers:,}")
                    st.markdown('</div>', unsafe_allow_html=True)
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    avg_customer_value = filtered_df.groupby('customer_id')['price'].sum().mean()
                    st.metric("Average Customer Value", f"${avg_customer_value:,.2f}")
                    st.markdown('</div>', unsafe_allow_html=True)
                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    avg_orders_per_customer = filtered_df.groupby('customer_id')['order_id'].nunique().mean()
                    st.metric("Avg Orders per Customer", f"{avg_orders_per_customer:.1f}")
                    st.markdown('</div>', unsafe_allow_html=True)
                st.subheader("Customer Behavior")
                col1, col2 = st.columns(2)
                with col1:
                    customer_freq = filtered_df.groupby('customer_id').agg({'order_id': 'count', 'price': 'sum'}).reset_index()
                    fig_freq = px.scatter(customer_freq, x='order_id', y='price', title="Customer Purchase Frequency vs Total Spent", labels={'order_id': 'Number of Orders', 'price': 'Total Spent ($)'}, color_discrete_sequence=['#9C27B0'], width=500, height=600)
                    st.plotly_chart(fig_freq, use_container_width=False, key="insights_customer_freq")
                    st.markdown("**Customer Segments**")
                    customer_freq['segment'] = pd.qcut(customer_freq['price'], q=4, labels=['Bronze', 'Silver', 'Gold', 'Platinum'])
                    segment_stats = customer_freq.groupby('segment').agg({'customer_id': 'count', 'price': 'mean', 'order_id': 'mean'}).reset_index()
                    st.dataframe(segment_stats.style.format({'price': '${:,.2f}', 'order_id': '{:.1f}', 'customer_id': '{:,.0f}'}), hide_index=True)
                with col2:
                    customer_timeline = filtered_df.groupby([
                        pd.to_datetime(filtered_df['order_purchase_timestamp']).dt.date
                    ])['customer_id'].nunique().reset_index()
                    fig_timeline = px.line(customer_timeline, x='order_purchase_timestamp', y='customer_id', title="Daily Active Customers", labels={'order_purchase_timestamp': 'Date', 'customer_id': 'Number of Customers'}, width=500, height=600)
                    st.plotly_chart(fig_timeline, use_container_width=False, key="customer_timeline")
                    st.markdown("**Customer Retention Analysis**")
                    retention_data = filtered_df.groupby('customer_id').agg({'order_purchase_timestamp': ['min', 'max'], 'order_id': 'count'}).reset_index()
                    retention_data.columns = ['customer_id', 'first_purchase', 'last_purchase', 'total_orders']
                    retention_data['days_active'] = (retention_data['last_purchase'] - retention_data['first_purchase']).dt.days
                    retention_stats = retention_data.groupby('total_orders').agg({'customer_id': 'count', 'days_active': 'mean'}).reset_index()
                    st.dataframe(retention_stats.style.format({'days_active': '{:.1f}', 'customer_id': '{:,.0f}'}), hide_index=True)
        except Exception as e:
            st.error(f"Error processing data: {str(e)}")
    else:
        st.error("Failed to load data. Please check your database connection and ensure the 'transformed_data' table exists.")
elif st.session_state['page'] == 'Modelisation':
    st.title('Modeling')
    st.info('This section will present machine learning models, predictions, and analytics.')
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Churn Prediction",
        "Product Recommendation",
        "Customer Segmentation",
        "Anomaly Detection",
        "Review Prediction"
    ])

    # Tab 1: Churn Prediction
    with tab1:
        st.header("Churn Prediction (Logistic Regression)")
        st.write("Predict the probability of churn for a customer.")
        # Simple churn model: churn if late delivery ratio or avg review is bad
        if not df.empty and all(col in df.columns for col in ["customer_unique_id", "is_late_delivery", "review_score", "order_id"]):
            # Aggregate features per customer
            agg = df.groupby('customer_unique_id').agg({
                'order_id': 'nunique',
                'is_late_delivery': 'mean',
                'review_score': 'mean'
            }).reset_index()
            agg.columns = ['customer_id', 'nb_orders', 'late_ratio', 'avg_review']
            # Fake churn label: churn if late_ratio > 0.5 or avg_review < 3
            agg['churn'] = ((agg['late_ratio'] > 0.5) | (agg['avg_review'] < 3)).astype(int)
            X = agg[['nb_orders', 'late_ratio', 'avg_review']]
            y = agg['churn']
            model = LogisticRegression().fit(X, y)
            with st.form("churn_form"):
                nb_orders = st.number_input("Number of orders", min_value=0, value=3)
                late_ratio = st.slider("Late delivery ratio", min_value=0.0, max_value=1.0, value=0.1)
                avg_review = st.slider("Average review score", min_value=1.0, max_value=5.0, value=4.0)
                submitted = st.form_submit_button("Predict Churn")
                if submitted:
                    X_input = np.array([[nb_orders, late_ratio, avg_review]])
                    churn_prob = model.predict_proba(X_input)[0, 1]
                    st.success(f"Churn probability: {churn_prob:.2%}")
        else:
            st.info("Data or required columns not available.")

    # Tab 2: Product Recommendation (unchanged)
    with tab2:
        st.header("Product Recommendation (Top Popular Products)")
        if not df.empty:
            st.write("Enter a Customer ID to get recommendations for popular products:")
            customer_id = st.text_input("Customer ID (optional)")
            if customer_id:
                purchased = set(df[df["customer_id"] == customer_id]["product_id"])
            else:
                purchased = set()
            product_scores = df.groupby("product_id")["review_score"].mean().sort_values(ascending=False)
            reco = [(pid, score) for pid, score in product_scores.items() if pid not in purchased][:3]
            st.subheader("Top 3 recommended products:")
            for pid, score in reco:
                st.write(f"Product {pid} — Average score: {score:.2f}")
        else:
            st.info("No data available.")

    # Tab 3: Customer Segmentation (KMeans)
    with tab3:
        st.header("Customer Segmentation (KMeans Clustering)")
        if not df.empty and all(col in df.columns for col in [
            'customer_unique_id','order_id','price','review_score','is_late_delivery','delivery_time_days',
            'product_category_name','seller_id','order_purchase_timestamp']):
            df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
            df['latest_date'] = df['order_purchase_timestamp'].max()
            df_customers = df.groupby('customer_unique_id').agg({
                'order_id': 'nunique',
                'price': 'sum',
                'review_score': 'mean',
                'is_late_delivery': 'mean',
                'delivery_time_days': 'mean',
                'product_category_name': 'nunique',
                'seller_id': 'nunique',
                'order_purchase_timestamp': 'max'
            }).reset_index()
            df_customers.columns = [
                'customer_id', 'nb_orders', 'total_spent', 'avg_review',
                'late_ratio', 'avg_delivery_time', 'category_diversity',
                'seller_diversity', 'last_purchase_date'
            ]
            df_customers['recency_days'] = (df['latest_date'].max() - df_customers['last_purchase_date']).dt.days
            df_features = df_customers.drop(columns=['customer_id', 'last_purchase_date'])
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(df_features)
            kmeans = KMeans(n_clusters=4, random_state=42)
            df_customers['segment'] = kmeans.fit_predict(X_scaled)
            st.write("Number of customers per segment:")
            st.dataframe(df_customers['segment'].value_counts().sort_index())
            st.write("Sample of customers per segment:")
            st.dataframe(df_customers.groupby('segment').head(3))
            fig, ax = plt.subplots(figsize=(6, 4))
            df_customers['segment'].value_counts().sort_index().plot(kind='bar', ax=ax)
            ax.set_xlabel("Segment")
            ax.set_ylabel("Number of customers")
            ax.set_title("Customer count per segment")
            st.pyplot(fig)
        else:
            st.info("Data or required columns not available for segmentation.")

    # Tab 4: Anomaly Detection (unchanged)
    with tab4:
        st.header("Anomaly Detection (Price or Delivery Time)")
        if not df.empty and "order_id" in df.columns:
            st.write("Enter an Order ID to check if the order is anomalous (price or delivery time):")
            order_id = st.text_input("Order ID")
            if order_id:
                df["price_z"] = zscore(df["price"].fillna(0))
                df["delivery_z"] = zscore(df["delivery_time_days"].fillna(0))
                row = df[df["order_id"] == order_id]
                if not row.empty:
                    price_z = row["price_z"].iloc[0]
                    delivery_z = row["delivery_z"].iloc[0]
                    if abs(price_z) > 2 or abs(delivery_z) > 2:
                        st.error("ANOMALOUS order (price or delivery time outlier)")
                    else:
                        st.success("Order is normal")
                else:
                    st.warning("Order ID not found.")
        else:
            st.info("Data or 'order_id' column not available.")

    # Tab 5: Review Prediction (unchanged)
    with tab5:
        st.header("Review Prediction (Linear Regression)")
        st.write("Predict the review score based on price, delivery time, and payment value.")
        if not df.empty and all(col in df.columns for col in ["review_score", "price", "delivery_time_days", "payment_value"]):
            train_df = df[["review_score", "price", "delivery_time_days", "payment_value"]].dropna().head(1000)
            X = train_df[["price", "delivery_time_days", "payment_value"]]
            y = train_df["review_score"]
            model = LinearRegression().fit(X, y)
            with st.form("review_pred_form"):
                price = st.number_input("Price", min_value=0.0, value=100.0)
                delivery = st.number_input("Delivery Time (days)", min_value=0.0, value=5.0)
                payment = st.number_input("Payment Value", min_value=0.0, value=100.0)
                submitted = st.form_submit_button("Predict Review Score")
                if submitted:
                    X_pred = np.array([[price, delivery, payment]])
                    pred = model.predict(X_pred)[0]
                    st.success(f"Predicted review score: {pred:.2f} / 5")
        else:
            st.info("Data or required columns not available.")
