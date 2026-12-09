"""Shared inference helpers used by the Streamlit app."""
from pathlib import Path
import torch
from PIL import Image
from dataset import preprocess_image, CLASS_NAMES
from model import PneumoniaCNN

MODEL_PATH = Path(__file__).parent / "models" / "best_model.pth"

def load_model(path=MODEL_PATH, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not Path(path).exists(): raise FileNotFoundError(f"Model weights not found at {path}. Run train.py first.")
    model = PneumoniaCNN().to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    return model, device

def predict_image(model, image, device):
    if not isinstance(image, Image.Image): image = Image.open(image)
    tensor = preprocess_image(image).unsqueeze(0).to(device)
    with torch.no_grad(): probabilities = model(tensor).softmax(1)[0].cpu()
    index = int(probabilities.argmax())
    return {"class": CLASS_NAMES[index], "class_index": index, "probabilities": probabilities.numpy(), "tensor": tensor}
