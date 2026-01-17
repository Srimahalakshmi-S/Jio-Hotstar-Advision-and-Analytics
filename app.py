import streamlit as st
import os
import cv2
import tempfile
import psycopg2
import pandas as pd
from ultralytics import YOLO
from dotenv import load_dotenv
from datetime import datetime
import plotly.express as px

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()

MODEL_PATH = os.getenv("YOLO_MODEL_PATH")

DB_CONFIG = {
    "host": os.getenv("PG_HOST", "localhost"),
    "database": os.getenv("PG_DB", "jio_guvi"),
    "user": os.getenv("PG_USER", "postgres"),
    "password": os.getenv("PG_PASS"),
    "port": int(os.getenv("PG_PORT", 5432))
}

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Brand Exposure of Ads| Srimahalakshmi S",
    page_icon="🏏",
    layout="wide"
)

# -------------------------------
# 🎨 UI THEME (VIOLET + WHITE + PINK SIDEBAR)
# -------------------------------
st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #4b2c83, #6a4bcf, #ffffff);
    color: #2e2e2e;
}

/* Headings */
h1, h2, h3 {
    color: #4b2c83;
    font-weight: 800;
}

/* Glass cards */
.glass {
    background: rgba(255,255,255,0.92);
    padding: 26px;
    border-radius: 22px;
    box-shadow: 0 10px 30px rgba(75,44,131,0.25);
    margin-bottom: 26px;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg, #6a4bcf, #4b2c83);
    color: white;
    border-radius: 14px;
    border: none;
    font-weight: 600;
    padding: 10px 20px;
}

.stButton>button:hover {
    background: linear-gradient(135deg, #b38dfc, #6a4bcf);
    color: #2e2e2e;
}

/* 🌸 Light Pink Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #fde2f3, #f8cde8);
    color: #000000;
    border-right: 3px solid #6a4bcf;
}

/* Sidebar radio text (BLACK) */
section[data-testid="stSidebar"] label {
    color: #000000 !important;
    font-weight: 600;
}

/* Selected menu item */
section[data-testid="stSidebar"] input:checked + div {
    color: #4b2c83 !important;
    font-weight: 800;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background: white;
    border-radius: 16px;
    box-shadow: 0 6px 18px rgba(75,44,131,0.2);
}

/* Footer */
.footer-box {
    text-align: center;
    padding: 26px;
    margin-top: 40px;
    color: #4b2c83;
    font-weight: 600;
}

.creator {
    background: linear-gradient(135deg, #6a4bcf, #b38dfc);
    display: inline-block;
    padding: 10px 26px;
    border-radius: 30px;
    font-weight: 800;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# Header
# -------------------------------
st.markdown("""
<div class="glass">
    <h1>🏏 AI-based Brand Visibility Analytics</h1>
</div>
""", unsafe_allow_html=True)

# -------------------------------
# Load YOLO Model
# -------------------------------
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# -------------------------------
# Database Functions
# -------------------------------
def get_connection():
    return psycopg2.connect(**DB_CONFIG)

def init_db():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS jio_guvi (
                    id SERIAL PRIMARY KEY,
                    video_name TEXT,
                    frame INTEGER,
                    timestamp_sec REAL,
                    brand TEXT,
                    confidence REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

# -------------------------------
# Sidebar Navigation
# -------------------------------
st.sidebar.markdown("## Navigation")
page = st.sidebar.radio(
    "",
    ["System Setup", "Video Analysis", "Analytics Dashboard", "Data Records"]
)

# -------------------------------
# PAGE 1: SYSTEM SETUP
# -------------------------------
if page == "System Setup":
    st.subheader("System Initialization")

    if st.button("Initialize Database"):
        init_db()
        st.success("Database initialized successfully")

    st.markdown("""
    **System Components**
    - YOLO-based brand detection  
    - PostgreSQL database  
    - Streamlit dashboard  
    - AI-driven analytics  
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------
# PAGE 2: VIDEO ANALYSIS
# -------------------------------
elif page == "Video Analysis":
    st.subheader("Video Brand Detection")

    uploaded_video = st.file_uploader(
        "Upload Cricket Match Clip",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30

        detections = []
        frame_id = 0

        with st.spinner("Analyzing video frames..."):
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_id += 1
                timestamp = frame_id / fps

                results = model(frame, verbose=False)
                for r in results:
                    for box in r.boxes:
                        detections.append(
                            (
                                uploaded_video.name,
                                frame_id,
                                timestamp,
                                model.names[int(box.cls[0])],
                                float(box.conf[0])
                            )
                        )

            cap.release()

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.executemany("""
                    INSERT INTO jio_guvi
                    (video_name, frame, timestamp_sec, brand, confidence)
                    VALUES (%s, %s, %s, %s, %s)
                """, detections)
                conn.commit()

        st.success(f"✅ Processing completed — {len(detections)} records stored")
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------
# PAGE 3: ANALYTICS DASHBOARD
# -------------------------------
elif page == "Analytics Dashboard":
    st.subheader("Brand Exposure Insights")

    df = pd.read_sql("SELECT * FROM jio_guvi", get_connection())

    if df.empty:
        st.warning("No data available yet")
    else:
        summary = (
            df.groupby("brand")
            .agg(
                appearances=("brand", "count"),
                avg_confidence=("confidence", "mean")
            )
            .reset_index()
        )

        col1, col2 = st.columns(2)

        with col1:
            fig1 = px.bar(
                summary,
                x="brand",
                y="appearances",
                title="Brand Appearance Count",
                color="appearances",
                color_continuous_scale="Purples"
            )
            fig1.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#4b2c83")
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            fig2 = px.pie(
                summary,
                names="brand",
                values="appearances",
                title="Brand Exposure Share",
                color_discrete_sequence=[
                    "#4b2c83", "#6a4bcf", "#b38dfc", "#e3d7ff"
                ]
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#4b2c83")
            )
            st.plotly_chart(fig2, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------
# PAGE 4: DATA RECORDS
# -------------------------------
elif page == "Data Records":
    st.subheader("Detection Records")

    df = pd.read_sql(
        "SELECT * FROM jio_guvi ORDER BY created_at DESC",
        get_connection()
    )

    st.dataframe(df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------
# FOOTER
# -------------------------------
st.markdown(f"""
<div class="footer-box">
    <div class="creator">Developed by Srimahalakshmi S</div>
</div>
""", unsafe_allow_html=True)
