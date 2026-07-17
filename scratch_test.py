import os
import urllib.request
import cv2
import numpy as np

# URLs for models
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

def download_models():
    os.makedirs("models", exist_ok=True)
    yunet_path = os.path.join("models", "face_detection_yunet_2023mar.onnx")
    sface_path = os.path.join("models", "face_recognition_sface_2021dec.onnx")
    
    if not os.path.exists(yunet_path):
        print("Downloading YuNet...")
        urllib.request.urlretrieve(YUNET_URL, yunet_path)
        print("YuNet downloaded.")
    else:
        print("YuNet already exists.")
        
    if not os.path.exists(sface_path):
        print("Downloading SFace...")
        urllib.request.urlretrieve(SFACE_URL, sface_path)
        print("SFace downloaded.")
    else:
        print("SFace already exists.")
        
    return yunet_path, sface_path

def test_models():
    yunet_path, sface_path = download_models()
    
    print("Initializing YuNet...")
    # Create detector
    detector = cv2.FaceDetectorYN.create(
        model=yunet_path,
        config="",
        input_size=(320, 320),
        score_threshold=0.9,
        nms_threshold=0.3,
        top_k=5000,
        backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
        target_id=cv2.dnn.DNN_TARGET_CPU
    )
    print("YuNet initialized successfully!")
    
    print("Initializing SFace...")
    recognizer = cv2.FaceRecognizerSF.create(
        model=sface_path,
        config="",
        backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
        target_id=cv2.dnn.DNN_TARGET_CPU
    )
    print("SFace initialized successfully!")

if __name__ == "__main__":
    test_models()
