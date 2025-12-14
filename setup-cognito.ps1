# Script to set up Cognito Identity Pool for unauthenticated Lambda access

param(
    [string]$StackName = "face-recognition-app",
    [string]$Region = "us-east-1"
)

Write-Host "Setting up Cognito Identity Pool..." -ForegroundColor Green

# Get Lambda function ARNs
$uploadFunctionArn = aws cloudformation describe-stacks --stack-name $StackName --region $Region --query "Stacks[0].Outputs[?OutputKey=='UploadImageFunctionArn'].OutputValue" --output text
$compareFunctionArn = aws cloudformation describe-stacks --stack-name $StackName --region $Region --query "Stacks[0].Outputs[?OutputKey=='CompareFacesFunctionArn'].OutputValue" --output text

# Create Cognito Identity Pool
$identityPoolName = "$StackName-identity-pool"
Write-Host "Creating identity pool: $identityPoolName" -ForegroundColor Yellow

$createPoolResult = aws cognito-identity create-identity-pool `
    --identity-pool-name $identityPoolName `
    --allow-unauthenticated-identities `
    --region $Region `
    --output json | ConvertFrom-Json

$identityPoolId = $createPoolResult.IdentityPoolId
Write-Host "Identity Pool ID: $identityPoolId" -ForegroundColor Cyan

# Create IAM role for unauthenticated users
$roleName = "$StackName-unauth-role"
$trustPolicy = @{
    Version = "2012-10-17"
    Statement = @(
        @{
            Effect = "Allow"
            Principal = @{
                Federated = "cognito-identity.amazonaws.com"
            }
            Action = "sts:AssumeRoleWithWebIdentity"
            Condition = @{
                StringEquals = @{
                    "cognito-identity.amazonaws.com:aud" = $identityPoolId
                }
                "ForAnyValue:StringLike" = @{
                    "cognito-identity.amazonaws.com:amr" = "unauthenticated"
                }
            }
        }
    )
} | ConvertTo-Json -Depth 10

$trustPolicyFile = [System.IO.Path]::GetTempFileName()
$trustPolicy | Out-File -FilePath $trustPolicyFile -Encoding ASCII

Write-Host "Creating IAM role: $roleName" -ForegroundColor Yellow
$roleResult = aws iam create-role `
    --role-name $roleName `
    --assume-role-policy-document "file://$trustPolicyFile" `
    --output json | ConvertFrom-Json

$roleArn = $roleResult.Role.Arn
Remove-Item $trustPolicyFile

# Create policy to allow Lambda invocation
$policyDocument = @{
    Version = "2012-10-17"
    Statement = @(
        @{
            Effect = "Allow"
            Action = "lambda:InvokeFunction"
            Resource = @($uploadFunctionArn, $compareFunctionArn)
        }
    )
} | ConvertTo-Json -Depth 10

$policyFile = [System.IO.Path]::GetTempFileName()
$policyDocument | Out-File -FilePath $policyFile -Encoding ASCII

Write-Host "Creating inline policy for Lambda invocation..." -ForegroundColor Yellow
aws iam put-role-policy `
    --role-name $roleName `
    --policy-name "LambdaInvokePolicy" `
    --policy-document "file://$policyFile"

Remove-Item $policyFile

# Wait for role to be available
Write-Host "Waiting for IAM role to propagate..." -ForegroundColor Yellow
Start-Sleep -Seconds 10

# Set identity pool roles
Write-Host "Configuring identity pool roles..." -ForegroundColor Yellow
aws cognito-identity set-identity-pool-roles `
    --identity-pool-id $identityPoolId `
    --roles "unauthenticated=$roleArn" `
    --region $Region

Write-Host "`nCognito Identity Pool setup complete!" -ForegroundColor Green
Write-Host "`n========== Configuration Details ==========" -ForegroundColor Cyan
Write-Host "Identity Pool ID: $identityPoolId" -ForegroundColor White
Write-Host "IAM Role ARN: $roleArn" -ForegroundColor White
Write-Host "===========================================" -ForegroundColor Cyan

# Update config.js
$configContent = Get-Content "static\config.js" -Raw
$configContent = $configContent -replace "YOUR_COGNITO_IDENTITY_POOL_ID", $identityPoolId
$configContent | Out-File -FilePath "static\config.js" -Encoding UTF8 -NoNewline

Write-Host "`nUpdated static/config.js with Identity Pool ID" -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Yellow
Write-Host "1. Run './upload-static.ps1' to upload the updated config to S3" -ForegroundColor White
