# Script to upload static files to S3 and invalidate CloudFront cache

param(
    [string]$StackName = "face-recognition-app",
    [string]$Region = "us-east-1"
)

Write-Host "Uploading static files to S3..." -ForegroundColor Green

# Get the frontend bucket name from CloudFormation outputs
$frontendBucket = aws cloudformation describe-stacks --stack-name $StackName --region $Region --query "Stacks[0].Outputs[?OutputKey=='FrontendBucket'].OutputValue" --output text

if ([string]::IsNullOrWhiteSpace($frontendBucket)) {
    Write-Host "Error: Could not retrieve frontend bucket name" -ForegroundColor Red
    exit 1
}

Write-Host "Frontend Bucket: $frontendBucket" -ForegroundColor Cyan

# Sync static files to S3
Write-Host "`nSyncing files..." -ForegroundColor Yellow
aws s3 sync static/ "s3://$frontendBucket/" --exclude "*.pyc" --exclude "__pycache__/*" --exclude "uploads/*" --delete

if ($LASTEXITCODE -ne 0) {
    Write-Host "Upload failed!" -ForegroundColor Red
    exit 1
}

Write-Host "Static files uploaded successfully!" -ForegroundColor Green

# Get CloudFront distribution ID
$distributionId = aws cloudformation describe-stacks --stack-name $StackName --region $Region --query "Stacks[0].Outputs[?OutputKey=='CloudFrontDistributionId'].OutputValue" --output text

if (-not [string]::IsNullOrWhiteSpace($distributionId)) {
    Write-Host "`nInvalidating CloudFront cache..." -ForegroundColor Yellow
    aws cloudfront create-invalidation --distribution-id $distributionId --paths "/*"
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "CloudFront cache invalidation initiated!" -ForegroundColor Green
    } else {
        Write-Host "Warning: CloudFront invalidation failed, but files were uploaded" -ForegroundColor Yellow
    }
}

$cloudFrontUrl = aws cloudformation describe-stacks --stack-name $StackName --region $Region --query "Stacks[0].Outputs[?OutputKey=='CloudFrontURL'].OutputValue" --output text

Write-Host "`nDeployment complete!" -ForegroundColor Green
Write-Host "Application URL: $cloudFrontUrl" -ForegroundColor Cyan
