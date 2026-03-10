#!/bin/bash
# Script to run FastAPI backend

uvicorn app:app --reload --host 0.0.0.0 --port 8000
