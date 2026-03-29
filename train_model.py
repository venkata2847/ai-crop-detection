import tensorflow as tf
train_gen = tf.keras.preprocessing.image.ImageDataGenerator
MobileNetV2 = tf.keras.applications.MobileNetV2
import numpy as np
import json

# Data Generator
datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train = datagen.flow_from_directory(
    "dataset",
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val = datagen.flow_from_directory(
    "dataset",
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# ✅ Save labels (IMPORTANT)
labels = list(train.class_indices.keys())
with open("labels.json", "w") as f:
    json.dump(labels, f)

print("Classes:", labels)

# ✅ Use MobileNetV2 (STRONG MODEL)
base_model = MobileNetV2(
    input_shape=(224,224,3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(train.num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ✅ Handle imbalance
class_weights = {
    0: 2.0,   # Deficiency (increase weight)
    1: 1.0,   # Diseased
    2: 1.0    # Healthy
}

# ✅ Train properly
model.fit(
    train,
    validation_data=val,
    epochs=20,
    class_weight=class_weights
)

# Save model
model.save("model/ai_crop_detect_model.h5")

print("✅ Model trained and saved!")