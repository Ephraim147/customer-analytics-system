import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Customer Analytics System",
    page_icon="📊",
    layout="wide"
)

df = pd.read_csv("dataset/customer_segments.csv")
model = joblib.load("models/kmeans_model.pkl")
scaler = joblib.load("models/scaler.pkl")

segment_names = {
    0: "Regular Customers",
    1: "At Risk Customers",
    2: "High Value Customers",
    3: "VIP / Loyal Customers"
}
df["Segment"] = df["Cluster"].map(segment_names)

st.markdown("""
<style>
.stApp {
    background: #f8fafc;
}

.block-container {
    padding-top: 2rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020617, #0f172a);
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 42px;
    font-weight: 900;
    color: #0f172a;
    margin-bottom: 5px;
}

.sub-title {
    font-size: 18px;
    color: #64748b;
    margin-bottom: 25px;
}

.kpi-card {
    background: white;
    padding: 24px;
    border-radius: 18px;
    box-shadow: 0px 8px 25px rgba(15, 23, 42, 0.08);
    border: 1px solid #e5e7eb;
    min-height: 120px;
}

.kpi-gradient {
    background: linear-gradient(135deg, #ff6b5f, #ec4899);
    padding: 24px;
    border-radius: 18px;
    color: white;
    box-shadow: 0px 8px 25px rgba(236, 72, 153, 0.25);
    min-height: 120px;
}

.kpi-label {
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 10px;
}

.kpi-value {
    font-size: 30px;
    font-weight: 900;
    white-space: nowrap;
}

.kpi-card .kpi-label {
    color: #334155;
}

.kpi-card .kpi-value {
    color: #0f172a;
}

.chart-box {
    background: white;
    padding: 20px;
    border-radius: 18px;
    box-shadow: 0px 8px 25px rgba(15, 23, 42, 0.08);
    border: 1px solid #e5e7eb;
}

.section-heading {
    color: #0f172a;
    font-size: 26px;
    font-weight: 900;
    margin-top: 20px;
    margin-bottom: 10px;
}

.pred-card {
    background: linear-gradient(135deg, #020617, #1e293b);
    color: white;
    padding: 35px;
    border-radius: 22px;
    text-align: center;
    box-shadow: 0px 12px 35px rgba(15, 23, 42, 0.25);
}

[data-testid="stDataFrame"] {
    background: white;
    border-radius: 15px;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("## 📊 Analytics")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Dashboard", "🔮 Customer Prediction", "📈 Model Performance", "📁 Dataset"]
)

if page == "🏠 Dashboard":
    st.markdown('<div class="main-title">Customer Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Premium Customer Segmentation Dashboard</div>', unsafe_allow_html=True)

    total_customers = df.shape[0]
    avg_spending = round(df["Monetary"].mean(), 2)
    avg_frequency = round(df["Frequency"].mean(), 2)
    avg_recency = round(df["Recency"].mean(), 2)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="kpi-gradient">
            <div class="kpi-label">Total Customers</div>
            <div class="kpi-value">{total_customers}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Average Spending</div>
            <div class="kpi-value">₹{avg_spending}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Average Frequency</div>
            <div class="kpi-value">{avg_frequency}</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Average Recency</div>
            <div class="kpi-value">{avg_recency}</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    left, right = st.columns([1.45, 1])

    with left:
        fig = px.scatter(
            df,
            x="Frequency",
            y="Monetary",
            color="Segment",
            hover_data=["CustomerID", "Recency"],
            title="Customer Segments by Frequency and Monetary Value",
            template="plotly_white"
        )
        fig.update_layout(height=430, title_font_size=18)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        segment_counts = df["Segment"].value_counts().reset_index()
        segment_counts.columns = ["Segment", "Count"]

        fig2 = px.pie(
            segment_counts,
            values="Count",
            names="Segment",
            hole=0.55,
            title="Customer Segment Distribution",
            template="plotly_white"
        )
        fig2.update_layout(height=430, title_font_size=18)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-heading">📌 Segment Summary</div>', unsafe_allow_html=True)

    summary = df.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean().reset_index()
    summary["Recency"] = summary["Recency"].round(2)
    summary["Frequency"] = summary["Frequency"].round(2)
    summary["Monetary"] = summary["Monetary"].round(2)

    st.dataframe(summary, use_container_width=True, hide_index=True)

elif page == "🔮 Customer Prediction":
    st.markdown('<div class="main-title">Customer Segment Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Enter customer RFM values to predict the segment</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        recency = st.number_input("Recency", min_value=0, value=30)

    with c2:
        frequency = st.number_input("Frequency", min_value=1, value=50)

    with c3:
        monetary = st.number_input("Monetary", min_value=1.0, value=1000.0)

    if st.button("Predict Segment"):
        input_data = pd.DataFrame([[recency, frequency, monetary]], columns=["Recency", "Frequency", "Monetary"])
        scaled_input = scaler.transform(input_data)
        prediction = model.predict(scaled_input)[0]
        result = segment_names[prediction]

        st.markdown(f"""
        <div class="pred-card">
            <h2>Predicted Customer Segment</h2>
            <h1>{result}</h1>
        </div>
        """, unsafe_allow_html=True)

elif page == "📈 Model Performance":
    st.markdown('<div class="main-title">Model Performance</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithm", "K-Means")
    c2.metric("Clusters", "4")
    c3.metric("Silhouette Score", "0.6002")

    st.image("screenshots/elbow_method.png", caption="Elbow Method Graph")

elif page == "📁 Dataset":
    st.markdown('<div class="main-title">Dataset Preview</div>', unsafe_allow_html=True)
    st.write("Dataset Shape:", df.shape)
    st.dataframe(df.head(100), use_container_width=True)