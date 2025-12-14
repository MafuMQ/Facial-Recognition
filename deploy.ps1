# Deployment script for AWS SAM application

param(
    [string]$StackName = "face-recognition-app",
    [string]$Region = "us-east-1"
)

Write-Host "Deploying AWS SAM application..." -ForegroundColor Green
Write-Host "Stack Name: $StackName" -ForegroundColor Cyan
Write-Host "Region: $Region" -ForegroundColor Cyan

# Deploy with SAM
sam deploy --stack-name $StackName --region $Region

if ($LASTEXITCODE -ne 0) {
    Write-Host "Deployment failed!" -ForegroundColor Red
    exit 1
}

Write-Host "`nDeployment completed successfully!" -ForegroundColor Green

# Get stack outputs
Write-Host "`nRetrieving stack outputs..." -ForegroundColor Yellow
$outputs = aws cloudformation describe-stacks --stack-name $StackName --region $Region --query "Stacks[0].Outputs" --output json | ConvertFrom-Json

$cloudFrontUrl = ($outputs | Where-Object { $_.OutputKey -eq "CloudFrontURL" }).OutputValue
$frontendBucket = ($outputs | Where-Object { $_.OutputKey -eq "FrontendBucket" }).OutputValue
$uploadFunctionName = ($outputs | Where-Object { $_.OutputKey -eq "UploadImageFunctionName" }).OutputValue
$compareFunctionName = ($outputs | Where-Object { $_.OutputKey -eq "CompareFacesFunctionName" }).OutputValue

Write-Host "`n========== Deployment Information ==========" -ForegroundColor Cyan
Write-Host "CloudFront URL: $cloudFrontUrl" -ForegroundColor White
Write-Host "Frontend S3 Bucket: $frontendBucket" -ForegroundColor White
Write-Host "Upload Function: $uploadFunctionName" -ForegroundColor White
Write-Host "Compare Function: $compareFunctionName" -ForegroundColor White
Write-Host "===========================================" -ForegroundColor Cyan

# Create a temporary config file with actual values
$configContent = @"
// AWS Configuration
window.AWS_CONFIG = {
    region: '$Region',
    identityPoolId: 'YOUR_COGNITO_IDENTITY_POOL_ID',  // You need to create a Cognito Identity Pool
    uploadFunctionName: '$uploadFunctionName',
    compareFunctionName: '$compareFunctionName'
};
"@

$configContent | Out-File -FilePath "static\config.js" -Encoding UTF8

Write-Host "`nUpdated static/config.js with function names" -ForegroundColor Green

Write-Host "`nNext steps:" -ForegroundColor Yellow
Write-Host "1. Create a Cognito Identity Pool for unauthenticated access" -ForegroundColor White
Write-Host "2. Update static/config.js with your Cognito Identity Pool ID" -ForegroundColor White
Write-Host "3. Upload static files: aws s3 sync static/ s3://$frontendBucket/ --exclude '*.pyc'" -ForegroundColor White
Write-Host "4. Invalidate CloudFront cache: aws cloudfront create-invalidation --distribution-id YOUR_DIST_ID --paths '/*'" -ForegroundColor White
Write-Host "5. Access your application at: $cloudFrontUrl" -ForegroundColor White
