# Build script for preparing Lambda layers and deploying with SAM

Write-Host "Starting AWS SAM build process..." -ForegroundColor Green

# Step 1: Prepare model files for Docker build
Write-Host "`nStep 1: Copying model files to lambda directory for Docker build..." -ForegroundColor Yellow
if (-not (Test-Path "layers\models")) {
    New-Item -ItemType Directory -Path "layers\models" -Force | Out-Null
}

# Copy to layers/models (for ModelsLayer)
Copy-Item "age_deploy.prototxt" -Destination "layers\models\" -Force
Copy-Item "age_net.caffemodel" -Destination "layers\models\" -Force
Copy-Item "gender_deploy.prototxt" -Destination "layers\models\" -Force
Copy-Item "gender_net.caffemodel" -Destination "layers\models\" -Force

# Also copy to lambda directory for Docker image
Copy-Item "age_deploy.prototxt" -Destination "lambda\" -Force
Copy-Item "age_net.caffemodel" -Destination "lambda\" -Force
Copy-Item "gender_deploy.prototxt" -Destination "lambda\" -Force
Copy-Item "gender_net.caffemodel" -Destination "lambda\" -Force

Write-Host "Model files copied successfully!" -ForegroundColor Green

# Step 2: Build SAM application
Write-Host "`nStep 2: Building SAM application with Docker..." -ForegroundColor Yellow
sam build --use-container

if ($LASTEXITCODE -ne 0) {
    Write-Host "SAM build failed!" -ForegroundColor Red
    exit 1
}

Write-Host "`nBuild completed successfully!" -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Cyan
Write-Host "1. Run './deploy.ps1' to deploy the application to AWS" -ForegroundColor White
Write-Host "2. After deployment, run './setup-cognito.ps1' to configure authentication" -ForegroundColor White
Write-Host "3. Upload the static files to S3 with './upload-static.ps1'" -ForegroundColor White
