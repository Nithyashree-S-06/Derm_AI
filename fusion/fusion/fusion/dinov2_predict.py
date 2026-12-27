# Load the clean DINOv2 model and predict a disease class from an image.
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms
from torch import nn
import joblib

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "fusion" / "models"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

label_encoder = joblib.load(MODEL_DIR / "dinov2_label_encoder_clean.joblib")

backbone = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vits14",
    trust_repo=True
)
backbone = backbone.to(DEVICE)
backbone.eval()

classifier = nn.Linear(384, len(label_encoder.classes_))
classifier.load_state_dict(
    torch.load(
        MODEL_DIR / "dinov2_linear_classifier_clean.pth",
        map_location="cpu",
        weights_only=True
    )
)
classifier = classifier.to(DEVICE)
classifier.eval()

def predict_image(image):
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        features = backbone(tensor)
        logits = classifier(features)
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_index = int(probabilities.argmax().item())

    return {
        "prediction": str(label_encoder.inverse_transform([predicted_index])[0]),
        "confidence": float(probabilities[predicted_index].item()),
        "probabilities": {
            str(label): float(probability)
            for label, probability in zip(
                label_encoder.classes_,
                probabilities.cpu().tolist()
            )
        }
    }