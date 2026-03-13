# Emotion Detection System

A real-time facial emotion detection system built for embedded/edge devices (Raspberry Pi). A CNN model trained on FER2013 detects emotions from a live camera feed and serves predictions via a FastAPI REST API.

## Architecture

```
Raspberry Pi (webcam_client.py)
        |
        | HTTP POST /predict (base64 image)
        v
ML Service (FastAPI on port 8000)
        |
        | TFLite inference
        v
Emotion prediction (7 classes)
```

## Emotion Classes

Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral

## Project Structure

```
ES_assignment/
├── ml_service/
│   ├── app.py               # FastAPI server
│   ├── webcam_test.py       # TFLite inference logic
│   └── emotion_model.tflite # Converted model (not tracked in git)
├── training/
│   ├── train_model.py       # Train CNN on FER2013
│   ├── convert_to_tflite.py # Convert .h5 → .tflite
│   ├── fer2013.csv          # Dataset (not tracked in git)
│   └── emotion_model.h5     # Trained Keras model (not tracked in git)
├── webcam_client.py         # Raspberry Pi camera client
├── startml.sh               # Start the ML service
├── startwebcam.sh           # Start the webcam client
└── requirements.txt
```

## Setup

### 1. Train the model (on a PC/GPU machine)

```bash
cd training
pip install tensorflow pandas numpy
python train_model.py          # outputs emotion_model.h5
python convert_to_tflite.py    # outputs emotion_model.tflite
```

Copy `emotion_model.tflite` to `ml_service/`.

### 2. Run the ML service (on Raspberry Pi or server)

```bash
cd ml_service
python -m venv tf_env && source tf_env/bin/activate
pip install -r ../requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
# or use the helper script:
bash startml.sh
```

### 3. Run the webcam client (on Raspberry Pi)

```bash
pip install picamera2 requests opencv-python
python webcam_client.py
# or:
bash startwebcam.sh
```

## API

**POST** `/predict`

Request body:
```json
{ "image": "<base64-encoded JPEG>" }
```

Response:
```json
{ "prediction": "Happy" }
```

## Dataset

Uses the [FER2013](https://www.kaggle.com/datasets/msambare/fer2013) dataset (~35,000 labeled 48×48 grayscale face images). Download `fer2013.csv` and place it in `training/` before training.
