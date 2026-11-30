import sqlite3
from datetime import datetime

DB_PATH = "traffic_logs.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS vehicle_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tracker_id INTEGER,
            vehicle_type TEXT,
            direction TEXT,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_vehicle(tracker_id: int, vehicle_type: str, direction: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO vehicle_logs (tracker_id, vehicle_type, direction, timestamp) VALUES (?, ?, ?, ?)",
        (tracker_id, vehicle_type, direction, timestamp)
    )
    conn.commit()
    conn.close()