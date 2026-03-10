@echo off
REM Script to run FastAPI backend on Windows

uvicorn app:app --reload --host 0.0.0.0 --port 8000
