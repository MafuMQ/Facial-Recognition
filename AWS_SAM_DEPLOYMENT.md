# AWS SAM Deployment Guide

This guide will help you deploy the Face Recognition application to AWS using AWS SAM (Serverless Application Model).

## Architecture

- **Frontend**: Static website hosted on S3 with CloudFront CDN
- **Backend**: Two Lambda functions (no API Gateway)
  - `UploadImage`: Handles image uploads to S3
  - `CompareFaces`: Performs face recognition and comparison
- **Storage**: S3 bucket for temporary image storage (auto-deletion after 1 day)
- **Authentication**: Cognito Identity Pool for unauthenticated Lambda invocation
- **Models**: Lambda layers containing pre-trained models and dependencies

## Prerequisites

1. **AWS CLI** installed and configured with credentials
   ```powershell
   aws configure
   ```

2. **AWS SAM CLI** installed
   ```powershell
   # Install via pip
   pip install aws-sam-cli
   
   # Or via Chocolatey
   choco install aws-sam-cli
   ```

3. **Python 3.11** installed

4. **Docker Desktop** (optional, for local testing)

## Deployment Steps

### Step 1: Build the Application

Run the build script to prepare Lambda layers and build the SAM application:

```powershell
.\build.ps1
```

This script will:
- Copy model files to the Lambda layer
- Build the SAM application
- Package dependencies

### Step 2: Deploy to AWS

Deploy the application to your AWS account:

```powershell
.\deploy.ps1 -StackName "face-recognition-app" -Region "us-east-1"
```

You can customize the stack name and region:
```powershell
.\deploy.ps1 -StackName "my-face-app" -Region "us-west-2"
```

This will create:
- S3 buckets (frontend and uploads)
- CloudFront distribution
- Lambda functions
- Lambda layers
- IAM roles and policies

### Step 3: Set Up Cognito Identity Pool

Create a Cognito Identity Pool to allow the frontend to invoke Lambda functions:

```powershell
.\setup-cognito.ps1 -StackName "face-recognition-app" -Region "us-east-1"
```

This script will:
- Create a Cognito Identity Pool
- Create an IAM role for unauthenticated users
- Grant Lambda invocation permissions
- Update `static/config.js` with the Identity Pool ID

### Step 4: Upload Static Files

Upload the frontend files to S3:

```powershell
.\upload-static.ps1 -StackName "face-recognition-app" -Region "us-east-1"
```

This script will:
- Upload static files to the S3 bucket
- Invalidate CloudFront cache
- Display the application URL

### Step 5: Access Your Application

Open the CloudFront URL provided in the output:
```
https://d1234567890abc.cloudfront.net
```

## Configuration Files

### samconfig.toml
Contains default SAM CLI configuration for building and deploying.

### template.yaml
Defines all AWS resources:
- S3 buckets
- CloudFront distribution
- Lambda functions
- Lambda layers
- IAM policies

### static/config.js
Frontend configuration file containing:
- AWS region
- Cognito Identity Pool ID
- Lambda function names

## Lambda Functions

### UploadImage Function
- **Purpose**: Receives base64-encoded images and uploads them to S3
- **Input**: Two images in base64 format
- **Output**: S3 keys for the uploaded images
- **Memory**: 3GB
- **Timeout**: 300 seconds

### CompareFaces Function
- **Purpose**: Downloads images from S3, performs face recognition and comparison
- **Input**: S3 keys from UploadImage function
- **Output**: Face comparison results (match percentage, gender, age)
- **Memory**: 3GB
- **Timeout**: 300 seconds
- **Models**: Uses pre-trained Caffe models for gender/age detection

## Lambda Layers

### Dependencies Layer
Contains Python packages:
- face_recognition
- opencv-python-headless
- numpy
- Pillow
- boto3

### Models Layer
Contains pre-trained Caffe models:
- age_net.caffemodel
- age_deploy.prototxt
- gender_net.caffemodel
- gender_deploy.prototxt

## Cost Optimization

- **S3 Lifecycle Policy**: Uploaded images are automatically deleted after 1 day
- **CloudFront Caching**: Static content is cached at edge locations
- **Lambda Cold Start**: Models are loaded during cold start and reused
- **Ephemeral Storage**: Lambda functions use 2GB ephemeral storage for temporary files

## Updating the Application

### Update Lambda Code
```powershell
.\build.ps1
sam deploy --stack-name face-recognition-app --region us-east-1 --no-confirm-changeset
```

### Update Static Files Only
```powershell
.\upload-static.ps1
```

### Update Configuration
Edit `static/config.js` and run:
```powershell
.\upload-static.ps1
```

## Local Testing (Optional)

Test Lambda functions locally with SAM CLI:

```powershell
# Start local Lambda endpoint
sam local start-lambda

# Invoke function locally
sam local invoke CompareFacesFunction --event test-event.json
```

## Monitoring and Debugging

### View Lambda Logs
```powershell
# Get logs for a function
aws logs tail /aws/lambda/face-recognition-app-CompareFaces --follow
```

### CloudWatch Metrics
Monitor in AWS Console:
- Lambda → Functions → Select function → Monitoring
- CloudFront → Distributions → Select distribution → Monitoring

## Cleanup

To delete all resources:

```powershell
# Delete CloudFormation stack
aws cloudformation delete-stack --stack-name face-recognition-app --region us-east-1

# Delete Cognito Identity Pool (if created)
aws cognito-identity delete-identity-pool --identity-pool-id YOUR_POOL_ID --region us-east-1

# Delete S3 buckets (must empty first)
aws s3 rm s3://face-recognition-app-frontend-ACCOUNT_ID --recursive
aws s3 rb s3://face-recognition-app-frontend-ACCOUNT_ID

aws s3 rm s3://face-recognition-app-uploads-ACCOUNT_ID --recursive
aws s3 rb s3://face-recognition-app-uploads-ACCOUNT_ID
```

## Troubleshooting

### Lambda Function Errors
- Check CloudWatch Logs for detailed error messages
- Verify model files are in the Lambda layer
- Ensure sufficient memory and timeout settings

### Frontend Can't Invoke Lambda
- Verify Cognito Identity Pool is configured
- Check IAM role has Lambda invoke permissions
- Ensure `static/config.js` has correct function names
- Check browser console for CORS errors

### Images Not Processing
- Verify S3 bucket permissions
- Check Lambda execution role has S3 access
- Ensure images are valid format (JPEG, PNG)
- Review Lambda timeout settings (may need increase for large images)

### CloudFront Not Serving Files
- Wait 10-15 minutes after deployment for CloudFront distribution to deploy
- Check S3 bucket policy allows CloudFront access
- Verify Origin Access Control is configured

## Security Best Practices

1. **Cognito Identity Pool**: Only allows invocation of specific Lambda functions
2. **S3 Buckets**: Private buckets with CloudFront-only access
3. **Lambda Functions**: Minimal IAM permissions (S3 read/write only)
4. **CORS**: Configured to allow requests from CloudFront only
5. **Data Retention**: Images automatically deleted after 1 day

## Support

For issues or questions:
1. Check AWS CloudWatch Logs
2. Review AWS SAM documentation: https://docs.aws.amazon.com/serverless-application-model/
3. Check Lambda function metrics in AWS Console

## License

See LICENSE file in the repository.
