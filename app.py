import time
import sqlite3
import cv2
import pandas as pd
import streamlit as st
from src.database import init_db, DB_PATH
from src.processor import TrafficProcessor

st.set_page_config(page_title="Smart Traffic Analytics", layout="wide")
st.title("Smart Traffic & Vehicle Counter (Edge ONNX Pipeline)")

init_db()

# Sidebar controls
model_choice = st.sidebar.selectbox("Select Model Runtime", ["yolo11n.onnx", "yolo11n.pt"])
line_pos = st.sidebar.slider("Counting Line Position (Height %)", 0.2, 0.9, 0.6)
video_source = st.sidebar.text_input("Video Path or RTSP URL", "data/traffic_sample.mp4")
start_btn = st.sidebar.button("Start Processing")

col1, col2, col3 = st.columns(3)
in_metric = col1.empty()
out_metric = col2.empty()
fps_metric = col3.empty()

frame_placeholder = st.empty()

if start_btn:
    processor = TrafficProcessor(model_path=model_choice, line_y_ratio=line_pos)
    cap = cv2.VideoCapture(video_source)

    while cap.isOpened():
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        annotated_frame, in_count, out_count = processor.process_frame(frame)
        fps = 1.0 / (time.time() - start_time + 1e-6)

        # Live Metrics Update
        in_metric.metric("Vehicles IN", in_count)
        out_metric.metric("Vehicles OUT", out_count)
        fps_metric.metric("Inference FPS", f"{fps:.1f}")

        # BGR to RGB convert karke Streamlit par dikhayein
        rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

    cap.release()
    st.success("Video processing complete!")

# Database Logs & CSV Export
st.subheader("Logged Traffic Events")
conn = sqlite3.connect(DB_PATH)
df = pd.read_sql_query("SELECT * FROM vehicle_logs ORDER BY id DESC LIMIT 50", conn)
conn.close()

if not df.empty:
    st.dataframe(df, use_container_width=True)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Traffic Report (CSV)", csv, "traffic_report.csv", "text/csv")