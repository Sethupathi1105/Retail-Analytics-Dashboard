import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Retail Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# -------------------------------------------------
# Custom CSS
# -------------------------------------------------

st.markdown("""
<style>

.main{
    background:#F8FAFC;
}

h1,h2,h3{
    color:#1E3A8A;
}

div[data-testid="metric-container"]{
    background:white;
    padding:15px;
    border-radius:12px;
    box-shadow:0px 2px 8px rgba(0,0,0,0.08);
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Load Data
# -------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("cleaned_retail_data.csv")

df = load_data()

# -------------------------------------------------
# Sidebar
# -------------------------------------------------

st.sidebar.image(
    "https://img.icons8.com/color/96/combo-chart.png",
    width=80
)

st.sidebar.title("Retail Analytics")

page = st.sidebar.radio(
    "Select Module",
    [
        "🏠 Dashboard",
        "👥 RFM Segmentation",
        "📉 Churn Prediction",
        "📈 Demand Forecasting",
        "📦 Inventory Optimization",
        "📋 Dataset"
    ]
)

# -------------------------------------------------
# Dashboard
# -------------------------------------------------

if page == "🏠 Dashboard":

    st.title("📊 Retail Analytics Dashboard")

    st.write(
        "Monitor sales performance, customer behaviour, churn prediction and inventory optimization."
    )

    total_sales = df["TotalPrice"].sum()

    total_orders = (
        df["Invoice"].nunique()
        if "Invoice" in df.columns
        else len(df)
    )

    total_customers = (
        df["Customer ID"].nunique()
        if "Customer ID" in df.columns
        else 0
    )

    total_products = (
        df["StockCode"].nunique()
        if "StockCode" in df.columns
        else 0
    )

    c1,c2,c3,c4 = st.columns(4)

    c1.metric("💰 Total Sales",f"₹ {total_sales:,.0f}")
    c2.metric("🧾 Orders",total_orders)
    c3.metric("👥 Customers",total_customers)
    c4.metric("📦 Products",total_products)

    st.divider()

    col1,col2 = st.columns(2)

    with col1:

        if "Country" in df.columns:

            country_sales = (
                df.groupby("Country",as_index=False)["TotalPrice"]
                .sum()
                .sort_values(
                    "TotalPrice",
                    ascending=False
                )
                .head(10)
            )

            fig = px.bar(
                country_sales,
                x="Country",
                y="TotalPrice",
                color="TotalPrice",
                title="Top 10 Countries by Sales"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col2:

        if "InvoiceDate" in df.columns:

            df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

            monthly = (
                df.groupby(
                    df["InvoiceDate"].dt.to_period("M")
                )["TotalPrice"]
                .sum()
                .reset_index()
            )

            monthly["InvoiceDate"] = monthly["InvoiceDate"].astype(str)

            fig = px.line(
                monthly,
                x="InvoiceDate",
                y="TotalPrice",
                markers=True,
                title="Monthly Revenue Trend"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

# -------------------------------------------------
# RFM Segmentation
# -------------------------------------------------

elif page == "👥 RFM Segmentation":

    st.title("👥 RFM Customer Segmentation")

    rfm = pd.read_csv("rfm_segments.csv")

    st.dataframe(rfm.head())

    c1,c2 = st.columns(2)

    with c1:

        fig = px.pie(
            rfm,
            names="Customer_Segment",
            title="Customer Segments"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with c2:

        fig = px.histogram(
            rfm,
            x="Customer_Segment",
            color="Customer_Segment",
            title="Segment Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Segment Summary")

    st.dataframe(
        rfm["Customer_Segment"]
        .value_counts()
        .reset_index()
    )
# -------------------------------------------------
# Churn Prediction
# -------------------------------------------------

elif page == "📉 Churn Prediction":

    st.title("📉 Customer Churn Prediction")

    st.write("Predict whether a customer is likely to churn using the trained Machine Learning model.")

    try:

        model = joblib.load("churn_prediction_model.pkl")
        scaler = joblib.load("churn_scaler.pkl")

        col1, col2, col3 = st.columns(3)

        with col1:
            recency = st.number_input(
                "Recency (Days)",
                min_value=0,
                max_value=1000,
                value=30
            )

        with col2:
            frequency = st.number_input(
                "Frequency",
                min_value=1,
                max_value=500,
                value=5
            )

        with col3:
            monetary = st.number_input(
                "Monetary Value",
                min_value=0.0,
                value=5000.0
            )

        if st.button("Predict Customer Churn", use_container_width=True):

            sample = pd.DataFrame({
                "Recency":[recency],
                "Frequency":[frequency],
                "Monetary":[monetary]
            })

            sample_scaled = scaler.transform(sample)

            prediction = model.predict(sample_scaled)[0]

            probability = model.predict_proba(sample_scaled)[0][1]

            st.divider()

            if prediction == 1:

                st.error("⚠ Customer is likely to churn.")

            else:

                st.success("✅ Customer is likely to stay.")

            st.metric(
                "Churn Probability",
                f"{probability*100:.2f}%"
            )

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability*100,
                title={"text":"Churn Risk (%)"},
                gauge={
                    "axis":{"range":[0,100]},
                    "bar":{"color":"red"},
                    "steps":[
                        {"range":[0,40],"color":"lightgreen"},
                        {"range":[40,70],"color":"gold"},
                        {"range":[70,100],"color":"tomato"}
                    ]
                }
            ))

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    except Exception as e:

        st.error(f"Error : {e}")

# -------------------------------------------------
# Demand Forecasting
# -------------------------------------------------

elif page == "📈 Demand Forecasting":

    st.title("📈 Demand Forecasting")

    st.info("Historical Sales Trend")

    if "InvoiceDate" in df.columns:

        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

        monthly = (
            df.groupby(
                df["InvoiceDate"].dt.to_period("M")
            )["TotalPrice"]
            .sum()
            .reset_index()
        )

        monthly["InvoiceDate"] = monthly["InvoiceDate"].astype(str)

        fig = px.line(
            monthly,
            x="InvoiceDate",
            y="TotalPrice",
            markers=True,
            title="Monthly Demand"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if Path("demand_forecasting_model.pkl").exists():

        st.success("✅ Forecasting Model Loaded Successfully")

    else:

        st.warning("Forecast Model Not Found")

# -------------------------------------------------
# Inventory Optimization
# -------------------------------------------------

elif page == "📦 Inventory Optimization":

    st.title("📦 Inventory Optimization")

    if Path("inventory_optimization_results.csv").exists():

        inventory = pd.read_csv(
            "inventory_optimization_results.csv"
        )

        st.dataframe(inventory)

        numeric = inventory.select_dtypes(
            include="number"
        ).columns

        if len(numeric) >= 2:

            fig = px.bar(
                inventory.head(20),
                x=numeric[0],
                y=numeric[1],
                title="Inventory Analysis"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.warning("Inventory file not found.")

# -------------------------------------------------
# Dataset
# -------------------------------------------------

elif page == "📋 Dataset":

    st.title("📋 Retail Dataset")

    st.dataframe(df)

    st.download_button(
        label="⬇ Download Dataset",
        data=df.to_csv(index=False),
        file_name="retail_dataset.csv",
        mime="text/csv"
    )

# -------------------------------------------------
# Footer
# -------------------------------------------------

st.divider()

st.caption(
    "Retail Analytics Dashboard | Built with Streamlit • Machine Learning • Plotly"
)

# ==========================================================
# PROFESSIONAL SIDEBAR
# ==========================================================

st.sidebar.markdown("---")

st.sidebar.markdown("## 📊 Project Information")

st.sidebar.info(
    """
**Project Name**

Retail Analytics Dashboard

**Modules**

✅ RFM Segmentation

✅ Churn Prediction

✅ Demand Forecasting

✅ Inventory Optimization

**ML + Streamlit Project**
"""
)

# ==========================================================
# DATASET STATISTICS
# ==========================================================

if page == "📋 Dataset":

    st.subheader("Dataset Statistics")

    col1, col2 = st.columns(2)

    with col1:

        st.write(df.describe())

    with col2:

        missing = (
            df.isnull()
            .sum()
            .reset_index()
        )

        missing.columns = [
            "Column",
            "Missing Values"
        ]

        st.dataframe(missing)

# ==========================================================
# CORRELATION MATRIX
# ==========================================================

if page == "🏠 Dashboard":

    st.subheader("Correlation Matrix")

    numeric = df.select_dtypes(
        include="number"
    )

    if len(numeric.columns) > 1:

        fig = px.imshow(
            numeric.corr(),
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ==========================================================
# TOP PRODUCTS
# ==========================================================

if page == "🏠 Dashboard":

    if "Description" in df.columns:

        st.subheader("Top Selling Products")

        product = (
            df.groupby("Description")["TotalPrice"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            product,
            x="Description",
            y="TotalPrice",
            color="TotalPrice"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ==========================================================
# COUNTRY SALES MAP
# ==========================================================

if page == "🏠 Dashboard":

    if "Country" in df.columns:

        country = (
            df.groupby("Country")["TotalPrice"]
            .sum()
            .reset_index()
        )

        fig = px.choropleth(
            country,
            locations="Country",
            locationmode="country names",
            color="TotalPrice",
            title="Global Sales Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ==========================================================
# CUSTOMER SEGMENT TABLE
# ==========================================================

if page == "👥 RFM Segmentation":

    st.subheader("Customer Segment Summary")

    summary = (
        rfm.groupby("Customer_Segment")
        .agg({
            "Recency":"mean",
            "Frequency":"mean",
            "Monetary":"mean"
        })
        .round(2)
    )

    st.dataframe(summary)

# ==========================================================
# DOWNLOAD RFM DATA
# ==========================================================

if page == "👥 RFM Segmentation":

    st.download_button(
        "⬇ Download RFM Dataset",
        rfm.to_csv(index=False),
        "rfm_segments.csv",
        "text/csv"
    )

# ==========================================================
# INVENTORY DOWNLOAD
# ==========================================================

if page == "📦 Inventory Optimization":

    if Path("inventory_optimization_results.csv").exists():

        st.download_button(
            "⬇ Download Inventory Report",
            inventory.to_csv(index=False),
            "inventory_results.csv",
            "text/csv"
        )

# ==========================================================
# ABOUT PROJECT
# ==========================================================

st.sidebar.markdown("---")

st.sidebar.success(
"""
Developed using

• Streamlit

• Scikit-Learn

• Plotly

• Pandas

• Machine Learning
"""
)

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown(
"""
<center>

### 📊 Retail Analytics Dashboard

Machine Learning • Streamlit • Plotly • Data Analytics

Developed for **Retail Business Intelligence**

</center>
""",
unsafe_allow_html=True
)