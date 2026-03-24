import cv2
import numpy as np
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("brain_tumor_model.h5")

# Load new image (change filename)
img_path = "test.jpg"

img = cv2.imread(img_path)

if img is None:
    print("Image not found!")
    exit()

# Preprocess
img = cv2.resize(img, (224, 224))
img = img / 255.0
img = np.reshape(img, (1, 224, 224, 3))

# Predict
prediction = model.predict(img)

# Output result
if prediction[0][0] > 0.5:
    print("🧠 Tumor Detected (YES)")
else:
    print("✅ No Tumor (NO)")