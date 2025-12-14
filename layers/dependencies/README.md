# Lambda Dependencies Layer

This layer contains the Python dependencies needed for face recognition:
- face_recognition
- opencv-python-headless
- numpy
- Pillow
- boto3

## Building the Layer

The layer will be automatically built by AWS SAM during the build process.

To manually build:
```bash
cd layers/dependencies
pip install -r requirements.txt -t python/lib/python3.11/site-packages/
```
