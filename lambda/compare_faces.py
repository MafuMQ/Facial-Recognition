"""
Lambda function to compare faces from S3 images
"""
import json
import boto3
import os
import tempfile
from typing import Dict, Any

# Lazy import heavy libraries to reduce cold start time
face_processor = None

s3_client = boto3.client('s3')
UPLOAD_BUCKET = os.environ['UPLOAD_BUCKET']

def get_face_processor():
    """Lazy load FaceProcessor only when needed"""
    global face_processor
    if face_processor is None:
        from face_processor import FaceProcessor
        face_processor = FaceProcessor(
            gender_model_path='/opt/gender_net.caffemodel',
            gender_proto_path='/opt/gender_deploy.prototxt',
            age_model_path='/opt/age_net.caffemodel',
            age_proto_path='/opt/age_deploy.prototxt'
        )
    return face_processor

def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    Compare faces from two S3 images
    
    Expected event structure:
    {
        "image1_key": "s3_key_for_image1",
        "image2_key": "s3_key_for_image2"
    }
    
    Or warmup event:
    {
        "warmup": true
    }
    
    Returns:
    {
        "statusCode": 200,
        "body": {
            "success": true,
            "message": "These images are of the same person.",
            "likelihood": 85.5,
            "is_same_person": true,
            "gender1": "Male",
            "gender1_confidence": 95.2,
            "age1": "(25-32)",
            "age1_confidence": 78.3,
            "gender2": "Male",
            "gender2_confidence": 93.8,
            "age2": "(25-32)",
            "age2_confidence": 75.1
        }
    }
    """
    # Handle warmup events
    if event.get('warmup'):
        print("Warmup invocation - loading models")
        get_face_processor()  # Pre-load the face processor
        return {
            'statusCode': 200,
            'body': json.dumps({'message': 'Warmup complete'})
        }
    
    temp_files = []
    
    try:
        # Parse the input
        if isinstance(event.get('body'), str):
            body = json.loads(event['body'])
        else:
            body = event
        
        image1_key = body.get('image1_key')
        image2_key = body.get('image2_key')
        
        if not image1_key or not image2_key:
            return {
                'statusCode': 400,
                'headers': {
                    'Content-Type': 'application/json',
                    'Access-Control-Allow-Origin': '*'
                },
                'body': json.dumps({
                    'success': False,
                    'message': 'Both image keys are required'
                })
            }
        
        # Download images from S3 to temp files
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp1:
            temp_files.append(temp1.name)
            s3_client.download_fileobj(UPLOAD_BUCKET, image1_key, temp1)
            temp1_path = temp1.name
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp2:
            temp_files.append(temp2.name)
            s3_client.download_fileobj(UPLOAD_BUCKET, image2_key, temp2)
            temp2_path = temp2.name
        
        # Compare faces
        processor = get_face_processor()
        result = processor.compare_faces(temp1_path, temp2_path)
        
        # Clean up S3 objects
        try:
            s3_client.delete_object(Bucket=UPLOAD_BUCKET, Key=image1_key)
            s3_client.delete_object(Bucket=UPLOAD_BUCKET, Key=image2_key)
        except Exception as e:
            print(f"Error deleting S3 objects: {str(e)}")
        
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps(result)
        }
        
    except Exception as e:
        print(f"Error in compare_faces: {str(e)}")
        return {
            'statusCode': 500,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'success': False,
                'message': f'Error comparing faces: {str(e)}',
                'likelihood': 0,
                'is_same_person': False,
                'gender1': 'Unknown',
                'gender1_confidence': 0.0,
                'age1': 'Unknown',
                'age1_confidence': 0.0,
                'gender2': 'Unknown',
                'gender2_confidence': 0.0,
                'age2': 'Unknown',
                'age2_confidence': 0.0
            })
        }
    finally:
        # Clean up temp files
        for temp_file in temp_files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except Exception as e:
                print(f"Error removing temp file {temp_file}: {str(e)}")
