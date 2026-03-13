import cv2
import requests
import base64
import time
from picamera2 import Picamera2

API_URL = "http://localhost:8000/predict"

picam2 = Picamera2()
picam2.start()

while True:
    frame = picam2.capture_array()

    if frame is None:
        print("Warning: Failed to capture frame. Skipping.")
        time.sleep(0.1)
        continue

    # picamera2 returns XRGB/RGBA by default, convert to BGR for OpenCV
    frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

    _, buffer = cv2.imencode('.jpg', frame)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    try:
        response = requests.post(API_URL, json={"image": img_base64}, timeout=5)
        response.raise_for_status()
        result = response.json()
        print("Detected Emotion:", result.get("prediction", result))
    except requests.exceptions.ConnectionError:
        print("Warning: Could not connect to API server.")
    except requests.exceptions.Timeout:
        print("Warning: API request timed out.")
    except requests.exceptions.RequestException as e:
        print(f"Warning: API request failed: {e}")

    time.sleep(0.05)  # ~20 FPS cap, reduces CPU load on Raspberry Pi

picam2.stop()
