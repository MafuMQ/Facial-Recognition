"""
Lambda function to handle image uploads and generate presigned URLs
"""
import json
import boto3
import os
import uuid
import base64
from typing import Dict, Any

s3_client = boto3.client('s3')
UPLOAD_BUCKET = os.environ['UPLOAD_BUCKET']

def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    Handle image upload to S3 and return presigned URLs
    
    Expected event structure:
    {
        "image1": "base64_encoded_image_data",
        "image2": "base64_encoded_image_data",
        "filename1": "original_filename1.jpg",
        "filename2": "original_filename2.jpg"
    }
    
    Returns:
    {
        "statusCode": 200,
        "body": {
            "success": true,
            "image1_key": "s3_key_for_image1",
            "image2_key": "s3_key_for_image2"
        }
    }
    """
    try:
        # Parse the input
        if isinstance(event.get('body'), str):
            body = json.loads(event['body'])
        else:
            body = event
        
        image1_data = body.get('image1')
        image2_data = body.get('image2')
        filename1 = body.get('filename1', 'image1.jpg')
        filename2 = body.get('filename2', 'image2.jpg')
        
        if not image1_data or not image2_data:
            return {
                'statusCode': 400,
                'headers': {
                    'Content-Type': 'application/json',
                    'Access-Control-Allow-Origin': '*'
                },
                'body': json.dumps({
                    'success': False,
                    'message': 'Both images are required'
                })
            }
        
        # Generate unique keys for S3
        ext1 = filename1.split('.')[-1] if '.' in filename1 else 'jpg'
        ext2 = filename2.split('.')[-1] if '.' in filename2 else 'jpg'
        
        image1_key = f"{uuid.uuid4()}.{ext1}"
        image2_key = f"{uuid.uuid4()}.{ext2}"
        
        # Decode base64 images
        image1_bytes = base64.b64decode(image1_data.split(',')[1] if ',' in image1_data else image1_data)
        image2_bytes = base64.b64decode(image2_data.split(',')[1] if ',' in image2_data else image2_data)
        
        # Upload to S3
        s3_client.put_object(
            Bucket=UPLOAD_BUCKET,
            Key=image1_key,
            Body=image1_bytes,
            ContentType=f'image/{ext1}'
        )
        
        s3_client.put_object(
            Bucket=UPLOAD_BUCKET,
            Key=image2_key,
            Body=image2_bytes,
            ContentType=f'image/{ext2}'
        )
        
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'success': True,
                'image1_key': image1_key,
                'image2_key': image2_key
            })
        }
        
    except Exception as e:
        print(f"Error in upload_image: {str(e)}")
        return {
            'statusCode': 500,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'success': False,
                'message': f'Error uploading images: {str(e)}'
            })
        }
