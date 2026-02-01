import streamlit as st
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Student Specialization Intelligence",
    page_icon="🎓",
    layout="wide"
)

# --------------------------------------------------
# Minimal Professional Light Theme
# --------------------------------------------------
st.markdown("""
<style>
/* Reset and Base Colors */
.stApp {
    background-color: #FFFFFF !important;
}

/* Global Text Visibility Fix */
.stApp, .stApp p, .stApp span, .stApp label, .stApp li {
    color: #1E293B !important;
}

/* Headers */
h1, h2, h3, h4, h5, h6 {
    color: #0F172A !important;
    font-family: 'Inter', sans-serif;
}

/* Sidebar Specificity */
section[data-testid="stSidebar"] {
    background-color: #F8FAFC !important;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p, 
section[data-testid="stSidebar"] label {
    color: #334155 !important;
    font-weight: 500 !important;
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important;
}

div[data-testid="stMetricLabel"] p {
    color: #64748B !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.025em !important;
}

div[data-testid="stMetricValue"] div {
    color: #2563EB !important;
    font-weight: 800 !important;
}

/* Tabs Styling */
.stTabs [data-baseweb="tab-list"] {
    background-color: #F1F5F9 !important;
    border-radius: 12px !important;
    padding: 4px !important;
}

.stTabs [data-baseweb="tab"] {
    color: #64748B !important;
    border-radius: 8px !important;
}

.stTabs [aria-selected="true"] {
    background-color: #FFFFFF !important;
    color: #2563EB !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1) !important;
}

/* Dataframes */
.stDataFrame {
    border: 1px solid #E2E8F0 !important;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Load artifacts
# --------------------------------------------------
@st.cache_resource
def load_artifacts():
    return {
        "embedding": joblib.load("student_embedding.pkl"),
        "spec_matrix": joblib.load("specialization_matrix.pkl"),
        "clusters": joblib.load("cluster_labels.pkl"),
        "features": joblib.load("feature_names.pkl"),
        "raw_data": joblib.load("student_data.pkl"),
    }

artifacts = load_artifacts()

student_embedding = artifacts["embedding"]
specialization_matrix = artifacts["spec_matrix"]
cluster_labels = artifacts["clusters"]
feature_names = artifacts["features"]
student_data = artifacts["raw_data"]

specializations = ["HFT", "SWE", "AI/ML"]

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.title("🎛 Controls")
    st.markdown("---")

    student_id = st.number_input(
        "Select Student ID",
        min_value=1,
        max_value=len(student_embedding),
        value=1
    )

    st.info(
        "This system matches students to specializations using "
        "multi-modal embeddings and cosine similarity."
    )

# --------------------------------------------------
# Main Header
# --------------------------------------------------
st.title("🎓 Student Specialization Intelligence")
st.markdown("""
A transparent, data-driven system that aligns academic performance,
behavioral engagement, and technical activity with optimal specialization tracks.
""")
st.markdown("---")

# --------------------------------------------------
# Core Computation
# --------------------------------------------------
idx = student_id - 1
student_vector = student_embedding[idx].reshape(1, -1)

similarities = cosine_similarity(student_vector, specialization_matrix)[0]
ranked_idx = np.argsort(similarities)[::-1]

top_spec = specializations[ranked_idx[0]]
top_score = similarities[ranked_idx[0]]
confidence = top_score - similarities[ranked_idx[1]]

# --------------------------------------------------
# Metrics
# --------------------------------------------------
st.markdown("### 🎯 Decision Overview")
m1, m2, m3 = st.columns(3)

with m1:
    st.metric("Top Recommendation", top_spec)

with m2:
    st.metric("Match Score", f"{top_score:.3f}")

with m3:
    st.metric("Confidence Margin", f"{confidence:.3f}")

st.markdown("---")

# --------------------------------------------------
# Tabs
# --------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📊 Recommendation Analysis",
    "👤 Student Profile",
    "🧠 Explainability"
])

# --------------------------------------------------
# TAB 1: Recommendation Analysis
# --------------------------------------------------
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        sim_df = pd.DataFrame({
            "Specialization": specializations,
            "Similarity Score": similarities
        }).sort_values("Similarity Score")

        fig = px.bar(
            sim_df,
            y="Specialization",
            x="Similarity Score",
            orientation="h",
            color="Similarity Score",
            color_continuous_scale="Blues",
            text_auto=".3f",
            title="Specialization Similarity Scores"
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        cluster_id = cluster_labels[idx]
        st.subheader("📌 Key Insights")
        st.markdown(f"""
        - **Cluster ID:** {cluster_id}
        - **Best Fit:** {top_spec}
        - **Decision Strength:** {"Strong" if confidence > 0.15 else "Moderate"}
        """)

        st.markdown("### 💪 Strongest Signals")
        strengths = np.argsort(student_vector.flatten())[::-1][:5]
        for f in strengths:
            st.markdown(f"- **{feature_names[f]}**")

# --------------------------------------------------
# TAB 2: Student Profile
# --------------------------------------------------
with tab2:
    st.subheader("📋 Student Feature Profile")
    st.dataframe(student_data.iloc[idx:idx+1], use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Top Strengths**")
        top_df = pd.DataFrame({
            "Feature": feature_names,
            "Value": student_vector.flatten()
        }).sort_values("Value", ascending=False).head(10)
        st.table(top_df)

    with col2:
        st.markdown("**Areas for Improvement**")
        bottom_df = pd.DataFrame({
            "Feature": feature_names,
            "Value": student_vector.flatten()
        }).sort_values("Value").head(10)
        st.table(bottom_df)

# --------------------------------------------------
# TAB 3: Explainability
# --------------------------------------------------
with tab3:
    st.subheader(f"🧠 Why {top_spec}?")

    weights = specialization_matrix[ranked_idx[0]]
    contributions = student_vector.flatten() * weights

    explain_df = pd.DataFrame({
        "Feature": feature_names,
        "Student Value": student_vector.flatten(),
        "Spec Weight": weights,
        "Contribution": contributions
    }).sort_values("Contribution", ascending=False)

    fig = px.bar(
        explain_df.head(10),
        y="Feature",
        x="Contribution",
        orientation="h",
        color="Contribution",
        color_continuous_scale="Teal",
        title="Top Contributing Features"
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Show full feature contribution table"):
        st.dataframe(explain_df, use_container_width=True)

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.caption(
    "Built using multi-modal representation learning, unsupervised clustering, "
    "and explainable similarity-based recommendation. Advanced ML Project."
)
