# inference.py
# Model inference logic

import torch
import timm
from PIL import Image
from torchvision import transforms
import hashlib
import time
from config import Config

class ModelInference:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.transform = None
        self.load_model()

    def load_model(self):
        # Load trained model
        self.model = timm.create_model(
            Config.MODEL_NAME,
            pretrained=False,
            num_classes=Config.NUM_CLASSES
        )

        self.model.load_state_dict(
            torch.load(Config.MODEL_PATH, map_location=self.device)
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize(Config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        print(f"Model loaded on {self.device}")

    def hash_image(self, image_bytes):
        # Generate hash for image content
        return hashlib.md5(image_bytes).hexdigest()

    def get_confidence_level(self, probability):
        # Determine confidence level based on probability
        if probability >= Config.HIGH_CONFIDENCE or probability <= (1 - Config.HIGH_CONFIDENCE):
            return "high"
        elif probability <= Config.LOW_CONFIDENCE and probability >= (1 - Config.LOW_CONFIDENCE):
            return "low"
        else:
            return "medium"

    def predict(self, image_bytes_io, filename, raw_bytes):
        # Run inference on image
        # image_bytes_io: BytesIO object for Image.open
        # raw_bytes: raw bytes for hashing
        start_time = time.time()

        # Hash image
        image_hash = self.hash_image(raw_bytes)

        # Load and preprocess image
        image = Image.open(image_bytes_io).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            tumor_prob = probs[0][1].item()
            predicted_class = 1 if tumor_prob >= 0.5 else 0

        # Calculate inference time
        inference_time_ms = int((time.time() - start_time) * 1000)

        # Determine confidence and review flag
        confidence = self.get_confidence_level(tumor_prob)
        requires_review = confidence == "low"

        # Prepare result
        result = {
            "predicted_label": "tumor" if predicted_class == 1 else "healthy",
            "tumor_probability": round(tumor_prob, 4),
            "confidence": confidence,
            "requires_human_review": requires_review,
            "model_version": Config.MODEL_VERSION,
            "inference_time_ms": inference_time_ms,
            "image_filename": filename,
            "image_hash": image_hash
        }

        return result

# Global model instance
model_inference = None

def get_model():
    # Get or create model instance
    global model_inference
    if model_inference is None:
        model_inference = ModelInference()
    return model_inference
