import cv2
import numpy as np
import tensorflow as tf

# Emotion labels
emotions = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# Load TFLite model (LOAD ONCE)
interpreter = tf.lite.Interpreter(model_path="emotion_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def predict_frame(frame):
    """
    Takes a BGR image (numpy array) and returns emotion string
    """

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return "No face detected"

    # Take first detected face
    (x, y, w, h) = faces[0]

    face_img = gray[y:y+h, x:x+w]
    face_img = cv2.resize(face_img, (48, 48))
    face_img = face_img / 255.0
    face_img = face_img.reshape(1, 48, 48, 1).astype('float32')

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], face_img)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])

    emotion = emotions[np.argmax(output)]

    return emotion