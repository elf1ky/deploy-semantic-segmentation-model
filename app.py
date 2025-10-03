from flask import Flask, request, jsonify, render_template, send_from_directory
import torch
import numpy as np
import tifffile
from PIL import Image
import segmentation_models_pytorch as smp
import os

app = Flask(__name__)

# -----------------------
# 1. Load your trained model
# -----------------------
model= smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=12,   
    classes=1,
    activation="sigmoid"
    )
model.load_state_dict(torch.load("/home/rwt/Documents/project00/unet_resnet34.pth", map_location="cuda"))
model.eval()

# -----------------------
# 2. Preprocessing
# -----------------------
def preprocess_image(file_path):
    img = tifffile.imread(file_path).astype(np.float32)
    max_pixel = img.max()
    if max_pixel > 0:
        img = img / max_pixel
    img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    return img

# -----------------------
# 3. Routes
# -----------------------

@app.route("/")
def index():
    print("Rendering index.html from:", os.getcwd())
    return render_template("index.html") 

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded"}), 400

    file = request.files["image"]
    file_path = "uploaded.tif"
    file.save(file_path)

    # preprocess
    img = preprocess_image(file_path)

    # inference
    with torch.no_grad():
        output = model(img)
        pred_mask = torch.sigmoid(output).squeeze().numpy()

    # convert to PNG
    pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255
    pred_pil = Image.fromarray(pred_mask)
    
    output_path = os.path.join("static", "prediction.png")
    pred_pil.save(output_path)

    return render_template("index.html", prediction="prediction.png")

@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)

# -----------------------
# 4. Run
# -----------------------
if __name__ == "__main__":
    app.run( port=3000, debug=True)
