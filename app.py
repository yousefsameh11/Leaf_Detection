# Disease info for tomato diseases
DISEASE_INFO = {
    "Pepper__bell___Bacterial_spot": {
        "description": "Bacterial spot in bell pepper causes small, dark, water-soaked lesions on leaves and fruits. Severe infections can cause defoliation and fruit blemishes.",
        "treatment": "Use certified disease-free seeds, copper-based bactericides, remove infected debris, rotate crops, and avoid overhead irrigation."
    },
    "Pepper__bell___healthy": {
        "description": "This is a healthy bell pepper leaf, showing no signs of disease or pest infestation.",
        "treatment": "Maintain good irrigation, apply balanced fertilizers, and regularly monitor for pests and diseases."
    },
    "Potato___Early_blight": {
        "description": "Early blight (caused by *Alternaria solani*) produces concentric, dark lesions on older leaves. Can reduce yield if not controlled.",
        "treatment": "Use resistant varieties, apply fungicides, rotate crops, remove infected leaves, and irrigate at soil level."
    },
    "Potato___Late_blight": {
        "description": "Late blight (caused by *Phytophthora infestans*) leads to dark, water-soaked lesions that can rapidly spread under cool and moist conditions.",
        "treatment": "Apply copper-based fungicides, use resistant varieties, avoid dense planting, and destroy infected plants."
    },
    "Potato___healthy": {
        "description": "This is a healthy potato leaf without visible disease symptoms.",
        "treatment": "Maintain good cultural practices and monitor regularly to prevent disease outbreaks."
    },
    "Tomato_Bacterial_spot": {
        "description": "Bacterial spot in tomato causes small, dark, water-soaked lesions on leaves and fruits, leading to defoliation and reduced fruit quality.",
        "treatment": "Use disease-free seeds, copper sprays, crop rotation, and remove infected debris."
    },
    "Tomato_Early_blight": {
        "description": "Early blight causes concentric ring lesions on older tomato leaves, leading to yellowing and premature leaf drop.",
        "treatment": "Remove affected leaves, apply fungicides (chlorothalonil, mancozeb), and rotate crops."
    },
    "Tomato_Late_blight": {
        "description": "Late blight leads to large, dark, water-soaked lesions on leaves, stems, and fruits. Fungal growth may appear under humid conditions.",
        "treatment": "Apply fungicides, improve air circulation, avoid overhead watering, and remove infected plants."
    },
    "Tomato_Leaf_Mold": {
        "description": "Leaf mold causes pale spots on the upper leaf surface and olive-green mold underneath in humid environments.",
        "treatment": "Reduce humidity, prune infected leaves, improve ventilation, and apply fungicides."
    },
    "Tomato_Septoria_leaf_spot": {
        "description": "Septoria leaf spot produces small, circular spots with dark edges and lighter centers, mainly on lower leaves.",
        "treatment": "Remove infected leaves, apply copper fungicides, rotate crops, and avoid wet foliage."
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "description": "Spider mites cause stippling on leaves, yellowing, and webbing. Heavy infestations may defoliate the plant.",
        "treatment": "Spray leaves with water, apply insecticidal soap or miticides, and encourage natural predators like ladybugs."
    },
    "Tomato__Target_Spot": {
        "description": "Target spot causes concentric ring lesions on tomato leaves and fruit, thriving in warm and humid conditions.",
        "treatment": "Use fungicides, prune infected parts, rotate crops, and maintain plant spacing."
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "description": "TYLCV causes upward curling and yellowing of leaves, stunted growth, and reduced fruit yield. Spread by whiteflies.",
        "treatment": "Control whiteflies, remove infected plants, and grow resistant varieties."
    },
    "Tomato__Tomato_mosaic_virus": {
        "description": "Mosaic virus causes mottling, leaf curling, and reduced fruit yield. Spread by contact and contaminated tools.",
        "treatment": "Remove infected plants, disinfect tools, avoid smoking near plants, and use resistant varieties."
    },
    "Tomato_healthy": {
        "description": "This is a healthy tomato leaf with no disease symptoms.",
        "treatment": "Maintain regular crop monitoring, proper irrigation, and fertilization to keep plants healthy."
    }
}
from flask import Flask, render_template, request
import os
from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
MODEL_PATH = "models/final_model.keras"


# Load model (replace with your actual model file)
import pickle
try:
    model = load_model(MODEL_PATH)
    with open('label_binarizer.pkl', 'rb') as f:
        lb = pickle.load(f)
    CLASS_NAMES = list(lb.classes_)
except Exception:
    model = None
    CLASS_NAMES = []


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    description = None
    treatment = None
    uploaded_image = None
    error = None
    example_image = None
    if request.method == 'POST':
        if 'file' not in request.files:
            error = 'No file uploaded.'
        else:
            file = request.files['file']
            if file.filename == '':
                error = 'No file selected.'
            else:
                filepath = os.path.join(UPLOAD_FOLDER, file.filename)
                file.save(filepath)
                uploaded_image = filepath
                if model:
                    img = image.load_img(filepath, target_size=(256, 256))
                    img_array = image.img_to_array(img) / 255.0
                    img_array = np.expand_dims(img_array, axis=0)
                    preds = model.predict(img_array)
                    class_idx = np.argmax(preds)
                    confidence = round(float(np.max(preds)) * 100, 2)
                    if 0 <= class_idx < len(CLASS_NAMES):
                        prediction = CLASS_NAMES[class_idx]
                        # Use DISEASE_INFO if available
                        info = DISEASE_INFO.get(prediction, {})
                        description = info.get("description", f"Description for {prediction}")
                        treatment = info.get("treatment", f"Treatment for {prediction}")
                        # Example image logic
                        example_path = f'static/example_images/{prediction}.jpg'
                        if os.path.exists(example_path):
                            example_image = example_path
                    else:
                        error = f"Prediction index {class_idx} is out of range for CLASS_NAMES. Please check your model and class labels."
                else:
                    error = 'Model not loaded.'
    return render_template('index.html', prediction=prediction, confidence=confidence, description=description, treatment=treatment, uploaded_image=uploaded_image, error=error, example_image=example_image)

if __name__ == '__main__':
    app.run(debug=True)
