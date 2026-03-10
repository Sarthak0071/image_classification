# Brain Tumor Classification - AI Vision Prototype

A full-stack AI application for brain tumor detection from MRI images, built with ResNet-18, FastAPI, and Next.js.

## Overview

This project demonstrates an end-to-end machine learning pipeline for binary classification of brain MRI scans (healthy vs. tumor). The system includes model training, inference API, audit logging, and a web interface with trust-safety features.

**Important:** This is a research prototype only. It is not a medical device and must not be used for clinical diagnosis.

## Architecture

```
Frontend (Next.js)
    |
    | HTTP
    v
Backend API (FastAPI)
    |
    +-- Model Inference (ResNet-18)
    +-- Audit Logging (SQLite)
```

**Components:**
- Model: ResNet-18 pretrained on ImageNet, fine-tuned on brain MRI dataset
- Backend: FastAPI server with prediction, history, and audit endpoints
- Frontend: Next.js React application with upload and history pages
- Database: SQLite for inference audit trail

## Project Structure

```
assi/
├── model/              # Training and evaluation scripts
│   ├── train.py
│   ├── evaluate.py
│   ├── dataset.py
│   └── splits.json
├── models/             # Trained model artifacts
│   └── model_v0.1.0.pt
├── backend/            # FastAPI application
│   ├── app.py
│   ├── inference.py
│   ├── database.py
│   ├── config.py
│   └── audit.db
├── frontend/           # Next.js application
│   └── app/
├── docs/               # Evaluation documentation
│   ├── evaluation.md
│   ├── model_card.md
│   ├── test_metrics.json
│   └── confusion_matrix.png
├── data/               # Dataset (not included in repo)
└── requirements.txt    # Python dependencies
```

## Setup Instructions

### Prerequisites

- Python 3.11+
- Node.js 18+
- CUDA-capable GPU (optional, CPU works but slower)

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Download the Kaggle Brain Tumor MRI dataset and place it in the `data/` folder:

```
data/
└── Brain Tumor MRI images/
    ├── Healthy/
    └── Tumor/
```

### 3. Train Model (Optional - pre-trained model included)

```bash
cd model
python train.py
```

Training produces `models/model_v0.1.0.pt`.

### 4. Run Evaluation (Optional)

```bash
cd model
python evaluate.py
```

Outputs test metrics to `docs/test_metrics.json` and confusion matrix to `docs/confusion_matrix.png`.

### 5. Start Backend API

```bash
cd backend
python -m uvicorn app:app --reload
```

API runs on `http://localhost:8000`. Visit `http://localhost:8000/docs` for interactive API documentation.

### 6. Start Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend runs on `http://localhost:3000`.

## Usage

1. Open `http://localhost:3000` in browser
2. Upload a brain MRI image (JPEG or PNG)
3. Click "Run Prediction" to get classification result
4. View prediction history at `/history`
5. Click any row in history to see full audit details

## API Endpoints

- `POST /predict` - Upload image and receive prediction
- `GET /history` - Retrieve last 50 inference records
- `GET /audit/{id}` - Retrieve detailed audit record by ID
- `GET /health` - Health check endpoint

## Model Performance

- Accuracy: 98.93%
- ROC-AUC: 99.97%
- F1 Score: 99.11%
- Sensitivity: 98.89%
- Specificity: 99.00%

Evaluated on 750 held-out test images. See `docs/evaluation.md` for details.

## Assumptions

- Single modality: MRI only (no CT scans)
- Binary classification: healthy vs. tumor (no tumor subtyping)
- Local deployment only (no cloud hosting)
- Mock user authentication (single user: "mock_user")
- Dataset is representative of deployment population (no domain shift)

## Limitations

- Prototype only, not clinically validated
- Trained on single dataset (no external validation)
- No DICOM support (accepts JPEG/PNG only)
- Modality shift risk: model trained exclusively on dataset format
- Small test set (750 images)
- No explainability features (Grad-CAM not implemented)
- Confidence thresholds are heuristic, not calibrated

## Tradeoffs

### Model Selection
Chose ResNet-18 over larger models (EfficientNet-B4, ViT-L) for faster training and inference with minimal accuracy loss. Production would benefit from model ensemble.

### Database
Used SQLite instead of PostgreSQL for simplicity in local demo. Production would require PostgreSQL or similar for concurrent access and scalability.

### Confidence Policy
Implemented simple threshold-based confidence bands (high: >0.85, low: <0.65, medium: between) instead of calibration (e.g., temperature scaling) due to time constraints. Production should include proper calibration and calibration plots.

### Frontend-Backend Communication
No authentication or HTTPS. Production requires OAuth2/JWT authentication and TLS encryption.

## Next Steps for Production

1. **Validation:** External validation on independent datasets
2. **Calibration:** Implement temperature scaling and plot calibration curves
3. **Explainability:** Add Grad-CAM heatmaps for prediction visualization
4. **Authentication:** Implement role-based access control (analyst vs. admin)
5. **Infrastructure:** Deploy with Kubernetes, add load balancing and monitoring
6. **DICOM Support:** Accept medical imaging standard formats
7. **Modality Detection:** Auto-detect CT vs. MRI and route to appropriate model
8. **Model Monitoring:** Track prediction distribution drift and performance degradation
9. **Audit Compliance:** Ensure HIPAA/GDPR compliance for PHI handling

## License

This is a research prototype for educational purposes.

## Contact

For questions or issues, please contact the development team.
