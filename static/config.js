// AWS Configuration
// Replace these values after deployment with your actual AWS resources
window.AWS_CONFIG = {
    region: 'us-east-1',  // Change to your AWS region
    identityPoolId: 'us-east-1:c1886029-f27f-4417-89af-20815394bb82',  // Replace after setting up Cognito
    uploadFunctionName: 'face-recognition-app-UploadImage',  // Replace with actual function name
    compareFunctionName: 'face-recognition-app-CompareFaces'  // Replace with actual function name
};
