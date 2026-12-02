"""FinSight's interactive Streamlit dashboard."""

from pathlib import Path
import sys

import streamlit as st

# Streamlit can set sys.path to the app/ directory when launched from a script
# path. Add the repository root so package imports work from the project root.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
SOURCE_ROOT = str(Path(PROJECT_ROOT) / "src")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)

from app.common import load_features
from app.views import debt, experiment, overview, products, profile, real_data, risk, segmentation, upload

st.set_page_config(page_title="FinSight", page_icon="✦", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
  .stApp { background: #f5f8fa; color: #12242d; }
  [data-testid="stSidebar"] { background: #102f3b; }
  [data-testid="stSidebar"] * { color: #edf7f5 !important; }
  h1, h2, h3 { color: #123b45; letter-spacing: -0.02em; }
  [data-testid="stMetric"] { background: white; border: 1px solid #e0e9eb; border-radius: 14px; padding: 16px; }
  [data-testid="stMetricLabel"] p { color: #607680 !important; opacity: 1 !important; }
  [data-testid="stMetricValue"] div { color: #123b45 !important; }
  [data-testid="stMetricDelta"] { color: #607680 !important; }
  div[data-testid="stProgress"] > div > div { background: #36a98b; }
  .stAlert { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("# ✦ FinSight")
    st.caption("Financial decision intelligence")
    page = st.radio("Workspace", ["Executive Overview", "Customer Profile", "Risk Prediction",
                                   "Customer Segmentation", "Debt Optimization", "Product Matching",
                                   "Experimentation", "Public Data Model Evaluation", "Upload & Insights"], label_visibility="collapsed")
    st.divider()
    if page == "Public Data Model Evaluation":
        st.caption("Historical public benchmark")
    elif page == "Upload & Insights":
        st.caption("Analyze a transaction CSV · aggregate results only")
    else:
        st.caption("Portfolio simulation · synthetic demo data")

frame = load_features()
views = {"Executive Overview": overview, "Customer Profile": profile, "Risk Prediction": risk,
         "Customer Segmentation": segmentation, "Debt Optimization": debt,
         "Product Matching": products, "Experimentation": experiment,
         "Public Data Model Evaluation": real_data, "Upload & Insights": upload}
views[page].render(frame)
st.markdown("---")
st.caption("FinSight is an educational portfolio simulation. Model estimates and product examples are not financial advice or actual lender offers.")

