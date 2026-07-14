from __future__ import annotations

import sqlite3
from pathlib import Path

# ==========================================================
# DATABASE
# ==========================================================

DATABASE_DIR = Path(__file__).parent

DATABASE_PATH = DATABASE_DIR / "nutrivision.db"


# ==========================================================
# CONNECTION
# ==========================================================

def get_connection() -> sqlite3.Connection:
    """
    Return SQLite connection.
    """

    return sqlite3.connect(DATABASE_PATH)


# ==========================================================
# INITIALIZE DATABASE
# ==========================================================

def init_database() -> None:
    """
    Create meals table if it doesn't exist.
    """

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS meals(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            food TEXT NOT NULL,

            calories INTEGER,

            protein REAL,

            carbs REAL,

            fat REAL,

            confidence REAL,

            status TEXT,

            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP

        );
        """
    )

    conn.commit()

    conn.close()