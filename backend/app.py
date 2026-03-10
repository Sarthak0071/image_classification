# app.py
# FastAPI application for brain tumor classification

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import io
from pathlib import Path

from config import Config
from database import init_db, log_inference, get_history, get_inference_by_id
from inference import get_model

app = FastAPI(
    title="Brain Tumor Classification API",
    description="AI-powered brain tumor detection from MRI images",
    version="0.1.0"
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    # Initialize database on startup
    await init_db()
    # Load model
    get_model()
    print("API ready")

@app.get("/")
async def root():
    return {
        "message": "Brain Tumor Classification API",
        "version": Config.MODEL_VERSION,
        "endpoints": ["/predict", "/history", "/audit/{id}"]
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Validate file type
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in Config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(Config.ALLOWED_EXTENSIONS)}"
        )

    # Read file
    file_bytes = await file.read()

    # Validate file size
    if len(file_bytes) > Config.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Max size: {Config.MAX_FILE_SIZE / (1024*1024):.0f}MB"
        )

    # Validate image can be opened
    try:
        image_io = io.BytesIO(file_bytes)
        from PIL import Image
        Image.open(image_io).verify()
        image_io.seek(0)  # Reset for inference
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Image decode failed. Upload JPEG/PNG under 10MB. Error: {str(e)}"
        )

    # Run inference
    try:
        model = get_model()
        result = model.predict(io.BytesIO(file_bytes), file.filename, file_bytes)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(e)}"
        )

    # Add timestamp
    result["timestamp"] = datetime.utcnow().isoformat() + "Z"

    # Log to database
    log_data = {
        "user_id": "mock_user",  # In production, get from auth
        "image_filename": result["image_filename"],
        "image_hash": result["image_hash"],
        "timestamp": result["timestamp"],
        "model_version": result["model_version"],
        "predicted_label": result["predicted_label"],
        "tumor_probability": result["tumor_probability"],
        "confidence": result["confidence"],
        "requires_human_review": 1 if result["requires_human_review"] else 0,
        "inference_time_ms": result["inference_time_ms"]
    }

    await log_inference(log_data)

    return result

@app.get("/history")
async def history(limit: int = 50):
    # Get recent inference history
    records = await get_history(limit)
    return {"count": len(records), "records": records}

@app.get("/audit/{inference_id}")
async def audit_detail(inference_id: int):
    # Get specific inference record
    record = await get_inference_by_id(inference_id)
    if not record:
        raise HTTPException(status_code=404, detail="Record not found")
    return record

@app.get("/health")
async def health():
    # Health check endpoint
    return {"status": "healthy", "model_version": Config.MODEL_VERSION}
