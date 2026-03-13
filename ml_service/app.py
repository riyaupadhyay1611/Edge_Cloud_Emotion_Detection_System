from fastapi import FastAPI
from webcam_test import predict_frame
import base64
import numpy as np
import cv2

app = FastAPI()


@app.post("/predict")
async def predict(data: dict):
    try:
        img_bytes = base64.b64decode(data["image"])
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        result = predict_frame(frame)

        return {"prediction": result}

    except Exception as e:
        return {"error": str(e)}