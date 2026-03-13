import cv2
import numpy as np
import tensorflow as tf
import time
from collections import Counter

# ----------------------------
# Emotion setup
# ----------------------------
all_emotions = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']
allowed_emotions = ['Happy', 'Angry', 'Neutral', 'Surprise']

# ----------------------------
# Load TFLite model
# ----------------------------
interpreter = tf.lite.Interpreter(model_path="emotion_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ----------------------------
# Face detector
# ----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ----------------------------
# Webcam setup
# ----------------------------
cap = cv2.VideoCapture(0)

previous_emotion = ""
last_print_time = 0
print_delay = 7  # seconds

prediction_buffer = []
buffer_size = 5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (48, 48))
        face_img = face_img / 255.0
        face_img = face_img.reshape(1, 48, 48, 1).astype('float32')

        # Run inference
        interpreter.set_tensor(input_details[0]['index'], face_img)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])

        predicted = all_emotions[np.argmax(output)]

        # Restrict to only 4 emotions
        if predicted not in allowed_emotions:
            predicted = "Neutral"

        # Add prediction to buffer
        prediction_buffer.append(predicted)

        # Keep only last 5 predictions
        if len(prediction_buffer) > buffer_size:
            prediction_buffer.pop(0)

        # Majority vote when buffer full
        if len(prediction_buffer) == buffer_size:
            most_common = Counter(prediction_buffer).most_common(1)[0][0]

            current_time = time.time()

            if (most_common != previous_emotion) and \
               (current_time - last_print_time > print_delay):

                print("\nStable Emotion:", most_common)
                previous_emotion = most_common
                last_print_time = current_time

            cv2.putText(frame, most_common, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0,255,0), 2)

    cv2.imshow("Emotion Detection - Stable 4 Class", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
