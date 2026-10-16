import urllib.request
import os

print("Downloading face detection and recognition models...")

models = [
    {
        # YuNet: fast face detector with 5 facial landmarks (used for alignment + head pose)
        'name': 'face_detection_yunet_2023mar.onnx',
        'url': 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
    },
    {
        # SFace: face recognition embeddings (needs OpenCV >= 4.5.4)
        'name': 'face_recognition_sface_2021dec.onnx',
        'url': 'https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx'
    }
]

for model in models:
    if not os.path.exists(model['name']):
        print(f"Downloading {model['name']}...")
        try:
            urllib.request.urlretrieve(model['url'], model['name'])
            print(f"✓ Downloaded {model['name']}")
        except Exception as e:
            print(f"✗ Failed to download {model['name']}: {e}")
            print(f"  Please download manually from: {model['url']}")
    else:
        print(f"✓ {model['name']} already exists")

print("\nDone! All models downloaded.")
