
import sqlite3
from pathlib import Path
from datetime import datetime

# Database file location
DATABASE_PATH = (
    Path(__file__).resolve().parent
    / "safety_incidents.db"
)

# Columns added after the first version. They are added with
# ALTER TABLE, so existing incidents are kept.
EXTRA_COLUMNS = {
    "worker_count": "INTEGER",
    "ppe_missing": "TEXT",
    "snapshot_path": "TEXT",
    "source": "TEXT",
    "ai_verdict": "TEXT",   # confirmed / rejected / uncertain / error (AI check)
    "ai_note": "TEXT",      # the AI's one-sentence explanation
}

ALL_COLUMNS = [
    "id", "timestamp", "incident_type", "risk_score", "risk_level",
    "description", *EXTRA_COLUMNS,
]


SOURCE_TYPES = ["Live camera", "Video file", "Image files", "Earlier records"]
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v")


def classify_source(source):
    """Group the raw 'source' value of an incident for filtering."""
    if source is None or str(source).strip() in ("", "nan", "None"):
        return "Earlier records"
    text = str(source)
    if text.startswith("camera"):
        return "Live camera"
    if text.lower().endswith(VIDEO_EXTENSIONS):
        return "Video file"
    return "Image files"


def _connect():
    return sqlite3.connect(DATABASE_PATH)


def initialize_database():
    """Create the table if needed and add any missing columns."""

    connection = _connect()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            incident_type TEXT NOT NULL,
            risk_score INTEGER NOT NULL,
            risk_level TEXT NOT NULL,
            description TEXT NOT NULL
        )
    """)

    existing = {
        row[1] for row in connection.execute("PRAGMA table_info(incidents)")
    }
    for column, column_type in EXTRA_COLUMNS.items():
        if column not in existing:
            connection.execute(
                f"ALTER TABLE incidents ADD COLUMN {column} {column_type}"
            )

    connection.commit()
    connection.close()


def save_incident(
    incident_type,
    risk_score,
    risk_level,
    description,
    worker_count=None,
    ppe_missing=None,
    snapshot_path=None,
    source=None,
):
    """Save one safety incident and return its ID."""

    timestamp = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    if isinstance(ppe_missing, (list, tuple, set)):
        ppe_missing = ", ".join(sorted(ppe_missing)) or None

    connection = _connect()

    cursor = connection.execute("""
        INSERT INTO incidents (
            timestamp, incident_type, risk_score, risk_level, description,
            worker_count, ppe_missing, snapshot_path, source
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        timestamp,
        incident_type,
        int(risk_score),
        risk_level,
        description,
        worker_count,
        ppe_missing,
        str(snapshot_path) if snapshot_path else None,
        str(source) if source is not None else None,
    ))

    incident_id = cursor.lastrowid

    connection.commit()
    connection.close()

    return incident_id


def update_ai_result(incident_id, verdict, note):
    """Store the AI verification result of an incident."""

    connection = _connect()
    connection.execute(
        "UPDATE incidents SET ai_verdict = ?, ai_note = ? WHERE id = ?",
        (verdict, note, int(incident_id)),
    )
    connection.commit()
    connection.close()


def get_recent_incidents(limit=10):
    """Return the most recent incidents first (original 6 columns)."""

    connection = _connect()

    cursor = connection.execute("""
        SELECT id, timestamp, incident_type,
               risk_score, risk_level, description
        FROM incidents
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))

    incidents = cursor.fetchall()
    connection.close()

    return incidents


def get_all_incidents(limit=None):
    """Return incidents as a list of dicts with every column, newest first."""

    connection = _connect()
    connection.row_factory = sqlite3.Row
    query = f"SELECT {', '.join(ALL_COLUMNS)} FROM incidents ORDER BY id DESC"
    params = ()
    if limit:
        query += " LIMIT ?"
        params = (limit,)
    rows = [dict(row) for row in connection.execute(query, params)]
    connection.close()
    return rows


if __name__ == "__main__":

    initialize_database()

    # Insert a temporary test incident
    test_id = save_incident(
        incident_type="DATABASE_TEST",
        risk_score=80,
        risk_level="HIGH",
        description="Testing incident storage",
        worker_count=1,
        ppe_missing=["hardhat"],
    )

    print("\nTest incident saved successfully.")

    for incident in get_all_incidents(limit=5):
        if incident["id"] == test_id:
            print("Retrieved incident:", incident)
            break

    # Remove only the temporary test record
    connection = _connect()
    connection.execute("DELETE FROM incidents WHERE id = ?", (test_id,))
    connection.commit()
    connection.close()

    print("Database save and retrieval test completed.")
