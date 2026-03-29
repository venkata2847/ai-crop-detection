import numpy as np
from tensorflow.keras.models import load_model  # type: ignore
from PIL import Image
import os

# Load your model
MODEL_PATH = os.path.join("model", "ai_crop_detect_model.h5") 
model = load_model(MODEL_PATH)

CLASSES = ["Crop_diseased", "Crop_healthy", "Crop_nutrition_deficiency"]

def analyze_crop_health(image_path):
    """
    Analyze the uploaded crop image and return prediction + confidence.

    Args:
        image_path (str): Path to the uploaded image.

    Returns:
        tuple: (prediction_label, confidence) 
            prediction_label (str) - name of the predicted class
            confidence (float) - probability of the prediction
    """
    try:
        # Open image and convert to RGB (in case it's grayscale)
        img = Image.open(image_path).convert("RGB")
        img = img.resize((224, 224))  
        img_array = np.array(img) / 255.0  
        img_array = np.expand_dims(img_array, axis=0)  

        # Predict
        pred = model.predict(img_array)
        class_index = np.argmax(pred, axis=1)[0]
        confidence = float(np.max(pred))

        prediction_label = CLASSES[class_index]

        return prediction_label, confidence

    except Exception as e:
        print(f"Error in analyze_crop_health: {e}")
        return "Error", 0.0