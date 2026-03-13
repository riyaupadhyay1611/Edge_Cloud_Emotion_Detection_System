import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("emotion_model.h5")

# Create converter
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Enable default optimization
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Allow float fallback (important for stability)
converter.target_spec.supported_types = [tf.float16]

# Convert
tflite_model = converter.convert()

# Save file
with open("emotion_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model created successfully!")
