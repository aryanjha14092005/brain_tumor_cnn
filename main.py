import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

dataset_path = "."

data = []
labels = []

print("Loading images...")

for file in os.listdir(dataset_path):
    if file.endswith(('.jpg', '.png', '.jpeg')):
        img_path = os.path.join(dataset_path, file)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (224, 224))
        data.append(img)

        # Label from filename
        if "yes" in file.lower():
            labels.append(1)
        else:
            labels.append(0)

data = np.array(data) / 255.0
labels = np.array(labels)

print("Total images loaded:", len(data))

# Split
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# Model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("Starting training...")

model.fit(
    X_train, y_train,
    epochs=10,
    validation_data=(X_test, y_test)
)

model.save("brain_tumor_model.h5")

print("✅ Training complete!")