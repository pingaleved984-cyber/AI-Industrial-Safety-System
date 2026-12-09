import sqlite3

import pytest

import database


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Point the database module at a temporary file - never the real DB."""
    path = tmp_path / "test.db"
    monkeypatch.setattr(database, "DATABASE_PATH", path)
    return path


def test_save_and_read_back(temp_db):
    database.initialize_database()
    incident_id = database.save_incident(
        "PPE_VIOLATION", 40, "MEDIUM", "No helmet",
        worker_count=2, ppe_missing=["vest", "hardhat"],
        snapshot_path="detection/snapshots/x.jpg", source="test",
    )
    rows = database.get_all_incidents()
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == incident_id
    assert row["incident_type"] == "PPE_VIOLATION"
    assert row["ppe_missing"] == "hardhat, vest"
    assert row["worker_count"] == 2
    assert row["snapshot_path"] == "detection/snapshots/x.jpg"


def test_recent_incidents_keeps_old_shape(temp_db):
    database.initialize_database()
    database.save_incident("RESTRICTED_ZONE", 70, "HIGH", "Zone")
    (row,) = database.get_recent_incidents()
    assert len(row) == 6


def test_migration_keeps_existing_rows(temp_db):
    # Build a database in the original 6-column format
    connection = sqlite3.connect(temp_db)
    connection.execute("""
        CREATE TABLE incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL, incident_type TEXT NOT NULL,
            risk_score INTEGER NOT NULL, risk_level TEXT NOT NULL,
            description TEXT NOT NULL)
    """)
    connection.execute(
        "INSERT INTO incidents (timestamp, incident_type, risk_score, risk_level, description) "
        "VALUES ('2026-10-16T06:02:37+05:30', 'RESTRICTED_ZONE', 80, 'HIGH', 'old row')"
    )
    connection.commit()
    connection.close()

    database.initialize_database()
    database.initialize_database()  # running twice must be safe

    rows = database.get_all_incidents()
    assert len(rows) == 1
    assert rows[0]["description"] == "old row"
    assert rows[0]["worker_count"] is None
    columns = {r[1] for r in sqlite3.connect(temp_db).execute("PRAGMA table_info(incidents)")}
    assert {"worker_count", "ppe_missing", "snapshot_path", "source"} <= columns


@pytest.mark.parametrize("source, expected", [
    (None, "Earlier records"),
    ("camera:0", "Live camera"),
    ("C:/videos/site.mp4", "Video file"),
    ("youtube-34_jpg.rf.978cd.jpg", "Image files"),
])
def test_classify_source(source, expected):
    assert database.classify_source(source) == expected
