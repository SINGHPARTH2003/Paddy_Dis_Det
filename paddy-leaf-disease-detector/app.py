import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from flask import Flask, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from groq import Groq
import os
from PIL import Image
import torch.nn.functional as F


# Flask Setup
app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

classes = [
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
    "blast",
    "brown_spot",
    "dead_heart",
    "downy_mildew",
    "hispa",
    "normal",
    "tungro"
]

num_classes = len(classes)
model = models.mobilenet_v2(pretrained=False)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, num_classes)

# Load trained weights
model.load_state_dict(torch.load("best_mobilenetv2.pth", map_location=device))
model = model.to(device)
model.eval()

# Image Transform
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

def predict_image(img_path, threshold: float = 0.7):
    img = Image.open(img_path).convert("RGB")
    img_t = val_tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_t)
        probs = F.softmax(outputs, dim=1)
        max_prob, pred = torch.max(probs, 1)

    if max_prob.item() < threshold:
        return None, max_prob.item()  # Not confident enough
    return classes[pred.item()], max_prob.item()

# Groq LLM Setup
client = Groq(api_key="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")

def get_remedy(disease_name: str) -> str:
    """Ask Groq LLaMA model for remedies (bullet points only)."""
    prompt = f"""
    The detected rice disease is: {disease_name}.
    Return ONLY a concise list of remedies and preventive measures.
    Each item must start with a bullet point (-). No extra text before or after.
    Example format:
    - Use resistant varieties
    - Apply recommended fungicides
    - Ensure proper field sanitation
    """
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=250
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"- Error getting remedies: {e}"

    """Ask Groq LLaMA model for remedies."""
    prompt = f"""
    You are an agricultural expert. The detected rice disease is: {disease_name}.
    Suggest simple remedies and preventive measures in short points.
    """
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=250
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error getting remedies: {e}"

# Routes
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)
        file = request.files["file"]
        if file.filename == "":
            return redirect(request.url)

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        prediction, confidence = predict_image(filepath)

        if prediction is None:
            remedies = "This does not appear to be a valid paddy plant image."
            return render_template("index.html", filename=filename,
                                   prediction="❌ Not a Paddy Image",
                                   remedies=remedies)

        remedies = get_remedy(prediction)
        return render_template("index.html", filename=filename,
                               prediction=prediction,
                               remedies=remedies)

    return render_template("index.html")

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return redirect(url_for("static", filename="uploads/" + filename))

# Run
if __name__ == "__main__":
    app.run(debug=True)
