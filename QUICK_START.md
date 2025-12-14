# Quick Reference - AWS SAM Deployment

## Prerequisites
- AWS CLI configured with credentials
- AWS SAM CLI installed
- Python 3.11

## One-Time Setup

```powershell
# 1. Build the application
.\build.ps1

# 2. Deploy to AWS
.\deploy.ps1 -StackName "face-recognition-app" -Region "us-east-1"

# 3. Setup Cognito for authentication
.\setup-cognito.ps1 -StackName "face-recognition-app" -Region "us-east-1"

# 4. Upload static files to S3
.\upload-static.ps1 -StackName "face-recognition-app" -Region "us-east-1"
```

## Update Application

```powershell
# Update Lambda functions
.\build.ps1
sam deploy --no-confirm-changeset

# Update static files only
.\upload-static.ps1
```

## View Logs

```powershell
# CompareFaces function logs
aws logs tail /aws/lambda/face-recognition-app-CompareFaces --follow

# UploadImage function logs
aws logs tail /aws/lambda/face-recognition-app-UploadImage --follow
```

## Get Stack Info

```powershell
aws cloudformation describe-stacks --stack-name face-recognition-app --query "Stacks[0].Outputs"
```

## Delete Stack

```powershell
aws cloudformation delete-stack --stack-name face-recognition-app
```

## Architecture

```
User Browser
    ↓
CloudFront (CDN)
    ↓
S3 (Static Website)
    ↓
AWS SDK (JavaScript)
    ↓
Lambda Functions (Direct Invocation via Cognito)
    ├── UploadImage → S3 (Temporary Storage)
    └── CompareFaces → Face Recognition
```

## Key Files

- `template.yaml` - SAM template defining all AWS resources
- `lambda/` - Lambda function handlers
- `layers/` - Lambda layers (dependencies + models)
- `static/` - Frontend files (HTML, CSS, JS)
- `static/config.js` - AWS configuration (updated after deployment)
- `*.ps1` - PowerShell deployment scripts

## Lambda Function Flow

1. User uploads 2 images in browser
2. Browser converts images to base64
3. Browser invokes `UploadImage` Lambda (via AWS SDK)
4. `UploadImage` saves images to S3, returns S3 keys
5. Browser invokes `CompareFaces` Lambda with S3 keys
6. `CompareFaces` downloads images, performs face recognition
7. Results returned to browser
8. Images auto-deleted from S3 after 1 day

## Costs (Approximate)

- **S3**: ~$0.023/GB storage + requests
- **CloudFront**: ~$0.085/GB data transfer + requests
- **Lambda**: First 1M requests free, then $0.20/1M requests
- **Cognito**: Free tier for up to 50,000 MAU
- **Total**: Likely under $5/month for moderate usage

## Support Resources

- [AWS SAM Documentation](https://docs.aws.amazon.com/serverless-application-model/)
- [AWS Lambda Documentation](https://docs.aws.amazon.com/lambda/)
- [CloudFront Documentation](https://docs.aws.amazon.com/cloudfront/)
