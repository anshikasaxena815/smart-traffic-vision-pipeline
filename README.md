# Smart Traffic & Vehicle Counter (Edge ONNX Pipeline)

An end-to-end real-time computer vision pipeline for multi-class vehicle detection, object tracking, directional line-crossing analytics, and automated SQLite event logging.

## Demo




https://github.com/user-attachments/assets/b66bcbe5-ec95-47d3-880c-2d6e09a7888d













## Key Features
- **Real-Time Detection & Tracking:** Uses **YOLO11** paired with **ByteTrack** to assign persistent IDs and prevent double-counting.
- **Directional Line-Crossing:** Virtual tripwire counts `IN` and `OUT` traffic across Cars, Motorcycles, Buses, and Trucks.
- **Edge Optimization:** Exports PyTorch weights to **ONNX Runtime** for faster CPU inference.
- **Live Analytics & Export:** Interactive Streamlit dashboard with live FPS monitoring, SQLite logging, and one-click CSV report export.

## Tech Stack
- **CV & Deep Learning:** Ultralytics YOLO11, ByteTrack, Supervision, OpenCV, ONNX Runtime
- **Backend & Storage:** Python, SQLite3, Pandas
- **Frontend:** Streamlit

## Setup & Installation
1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/smart-traffic-vision-pipeline.git
   cd smart-traffic-vision-pipeline
