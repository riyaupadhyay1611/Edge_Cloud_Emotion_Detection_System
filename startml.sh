#!/bin/bash
cd ml_service
source tf_env/bin/activate
uvicorn app:app --host 0.0.0.0 --port 8000