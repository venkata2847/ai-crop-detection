import os
import numpy as np
from PIL import Image

folders = [
    "dataset/Crop_Healthy",
    "dataset/Crop_Diseased",
    "dataset/Crop_Nutrient_Deficiency"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

    for i in range(50):
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        image = Image.fromarray(img)
        image.save(os.path.join(folder, f"img_{i}.jpg"))

print(" Dataset created successfully!")