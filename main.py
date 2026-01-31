
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io

app = FastAPI()

# --- 1. ARCHITECTURE DEFINITIONS (Exactly from your doc) ---
class GatekeeperModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.efficientnet_b3(weights=None)
        self.base.classifier[1] = nn.Linear(1536, 3) 
    def forward(self, x): return self.base(x)

class DiseaseModel(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.base = models.efficientnet_v2_s(weights=None)
        in_features = self.base.classifier[1].in_features
        self.base.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, num_classes)
        )
    def forward(self, x): return self.base(x)

# --- 2. CONFIGURATION & LOADING ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GATEKEEPER_CLASSES = ["Non___Leaf", "Other___Plant_Leaf", "Tomato___Leaf"]
DISEASE_CLASSES = [
    "Other___Tomato_disease", "Tomato___Bacterial_spot", 
    "Tomato___Early_blight", "Tomato___Late_blight", 
    "Tomato___Leaf_Mold", "Tomato___healthy"
]

# Load weights (Ensure these filenames match your folder exactly)
gatekeeper = GatekeeperModel().to(device)
gatekeeper.base.load_state_dict(torch.load('stage2_bestttTTT_model.pth', map_location=device))
gatekeeper.eval()

disease_doctor = DiseaseModel(num_classes=6).to(device)
disease_doctor.base.load_state_dict(torch.load('stage3_best_modelAD.pth', map_location=device))
disease_doctor.eval()

# Your specific transform from the documentation
transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Load and preprocess image
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    
    x = transform(image).unsqueeze(0).to(device)
    image_flipped = image.transpose(Image.FLIP_LEFT_RIGHT)
    x_flip = transform(image_flipped).unsqueeze(0).to(device)

    # -------- STAGE 1: GATEKEEPER --------
    with torch.no_grad():
        gate_out = gatekeeper(x)
        gate_prob = F.softmax(gate_out, dim=1)
        gate_conf, gate_pred = torch.max(gate_prob, 1)
        gate_label = GATEKEEPER_CLASSES[gate_pred.item()]

    if gate_label == "Non___Leaf":
        return {"status": "error", "message": "Not a leaf. Please upload a clear photo of a tomato leaf."}

    # -------- STAGE 2: DISEASE MODEL + RELAXED LOGIC --------
    with torch.no_grad():
        T = 1.5
        dis_out = disease_doctor(x)
        prob1 = F.softmax(dis_out / T, dim=1)
        
        # Blur check (Flipped consistency)
        dis_out_flip = disease_doctor(x_flip)
        prob_flip = F.softmax(dis_out_flip / T, dim=1)
        is_unstable = torch.abs(prob1 - prob_flip).max().item() > 0.45

        top_probs, top_idxs = torch.topk(prob1, 2)
        conf1, conf2 = top_probs[0][0].item(), top_probs[0][1].item()
        gap = conf1 - conf2
        label1, label2 = DISEASE_CLASSES[top_idxs[0][0].item()], DISEASE_CLASSES[top_idxs[0][1].item()]

    # -------- STAGE 3: THE "RELAXED" RESPONSE LOGIC (Plantix Style) --------
    if is_unstable:
        return {"status": "warning", "message": "QUALITY WARNING: Image is too blurry."}

    # Your "Healthy Fix" logic [cite: 246]
    elif label1 == "Tomato___healthy" and conf1 > 0.40:
        return {
            "status": "success",
            "prediction": "Healthy",
            "confidence": round(conf1, 2),
            "advice": "The leaf shows no significant disease patterns."
        }

    # Your "Dual Diagnosis" logic [cite: 254]
    elif gap < 0.25 and conf1 > 0.30:
        return {
            "status": "confused",
            "prediction_1": label1.replace("Tomato___", ""),
            "prediction_2": label2.replace("Tomato___", ""),
            "confidence": round(conf1, 2),
            "message": "The model is seeing mixed symptoms. Check for both."
        }

    # Standard Success [cite: 250]
    elif conf1 > 0.70 and gap > 0.35:
        return {
            "status": "success",
            "prediction": label1.replace("Tomato___", ""),
            "confidence": round(conf1, 2),
            "advice": "Symptoms match known patterns."
        }

    else:
        return {"status": "error", "message": "Result: Other Tomato Disease / Unknown Pattern"}