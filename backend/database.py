# database.py
# SQLite database for audit logging

import aiosqlite
from pathlib import Path
from datetime import datetime
from config import Config

async def init_db():
    # Initialize database and create tables
    async with aiosqlite.connect(Config.DB_PATH) as db:
        await db.execute('''
            CREATE TABLE IF NOT EXISTS inference_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                image_hash TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                model_version TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                tumor_probability REAL NOT NULL,
                confidence TEXT NOT NULL,
                requires_human_review INTEGER NOT NULL,
                inference_time_ms INTEGER NOT NULL
            )
        ''')
        await db.commit()
        print("Database initialized")

async def log_inference(data):
    # Insert inference record into database
    async with aiosqlite.connect(Config.DB_PATH) as db:
        await db.execute('''
            INSERT INTO inference_log (
                user_id, image_filename, image_hash, timestamp,
                model_version, predicted_label, tumor_probability,
                confidence, requires_human_review, inference_time_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            data["user_id"],
            data["image_filename"],
            data["image_hash"],
            data["timestamp"],
            data["model_version"],
            data["predicted_label"],
            data["tumor_probability"],
            data["confidence"],
            data["requires_human_review"],
            data["inference_time_ms"]
        ))
        await db.commit()

async def get_history(limit=50):
    # Get recent inference history
    async with aiosqlite.connect(Config.DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute('''
            SELECT * FROM inference_log
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,)) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

async def get_inference_by_id(inference_id):
    # Get specific inference record by ID
    async with aiosqlite.connect(Config.DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute('''
            SELECT * FROM inference_log WHERE id = ?
        ''', (inference_id,)) as cursor:
            row = await cursor.fetchone()
            return dict(row) if row else None
