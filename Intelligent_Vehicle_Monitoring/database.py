
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "vehicle_history.db"


def create_database():
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                registration_number TEXT,
                detection_date TEXT,
                detection_time TEXT,
                source_type TEXT,
                source_name TEXT,
                confidence REAL,
                bounding_box TEXT
            )
        """)


def save_detection(record):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            INSERT INTO detections (
                registration_number,
                detection_date,
                detection_time,
                source_type,
                source_name,
                confidence,
                bounding_box
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            record.get("Registration Number", "Not recognized"),
            record.get("Date", ""),
            record.get("Time", ""),
            record.get("Source type", ""),
            record.get("Source", ""),
            record.get("Confidence", 0.0),
            record.get("Box (x1, y1, x2, y2)", "")
        ))


def get_all_detections():
    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("""
            SELECT * FROM detections ORDER BY id DESC
        """).fetchall()

        return [dict(row) for row in rows]

def clear_all_detections():
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("DELETE FROM detections")

if __name__ == "__main__":
    create_database()
    print("Database ready!")
    print("Location:", DB_PATH)
