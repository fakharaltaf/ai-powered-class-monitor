import urllib.request
import os

print("Downloading face detection and recognition models...")

models = [
    {
        'name': 'deploy.prototxt',
        'url': 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt'
    },
    {
        'name': 'res10_300x300_ssd_iter_140000.caffemodel',
        'url': 'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel'
    },
    {
        'name': 'openface_nn4.small2.v1.t7',
        'url': 'https://github.com/pyannote/pyannote-data/raw/master/openface.nn4.small2.v1.t7'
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
