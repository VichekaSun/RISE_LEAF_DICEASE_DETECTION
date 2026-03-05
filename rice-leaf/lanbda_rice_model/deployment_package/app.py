import json
import base64
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import boto3
import os

# Initialize model (will be loaded once per container)
model = None
class_names = None
device = None
transform = None

def load_model():
    """Load model once (cold start)"""
    global model, class_names, device, transform
    
    print("Loading model...")
    
    # Load from S3 or local directory
    model_path = "/opt/ml/model/rice_leaf_model.pth"  # Lambda layer path
    if not os.path.exists(model_path):
        model_path = "./model_weights/rice_leaf_model.pth"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]
    
    # Recreate model
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    print("Model loaded successfully")

def preprocess_image(image_bytes):
    """Convert image bytes to tensor"""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)  # Add batch dimension
    return image.to(device)

def lambda_handler(event, context):
    """Lambda handler function"""
    global model, class_names
    
    # Lazy load model
    if model is None:
        load_model()
    
    try:
        # Parse request
        if 'body' in event:
            if event.get('isBase64Encoded', False):
                body = base64.b64decode(event['body'])
            else:
                body = event['body'].encode('utf-8')
            
            # Parse JSON if needed
            if event.get('headers', {}).get('content-type', '').startswith('application/json'):
                data = json.loads(body)
                if 'image' in data:  # Base64 encoded image
                    image_bytes = base64.b64decode(data['image'])
                else:
                    return {
                        'statusCode': 400,
                        'body': json.dumps({'error': 'No image in request'})
                    }
            else:
                # Direct image upload
                image_bytes = body
        else:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'No body in request'})
            }
        
        # Process image
        image_tensor = preprocess_image(image_bytes)
        
        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted = torch.max(probabilities, 0)
            
        predicted_class = class_names[predicted.item()]
        confidence_score = confidence.item()
        
        # Get top 3 predictions
        top_probs, top_indices = torch.topk(probabilities, 3)
        top_classes = [class_names[idx] for idx in top_indices]
        top_confidences = top_probs.tolist()
        
        response = {
            'predicted_class': predicted_class,
            'confidence': confidence_score,
            'top_predictions': [
                {'class': cls, 'confidence': conf}
                for cls, conf in zip(top_classes, top_confidences)
            ],
            'timestamp': context.aws_request_id
        }
        
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps(response)
        }
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }

# For local testing
if __name__ == "__main__":
    # Test with a sample image
    with open("test_image.jpg", "rb") as f:
        image_bytes = f.read()
    
    event = {
        'body': base64.b64encode(image_bytes).decode('utf-8'),
        'isBase64Encoded': True,
        'headers': {'content-type': 'application/json'}
    }
    
    class MockContext:
        aws_request_id = 'test-123'
    
    load_model()
    result = lambda_handler(event, MockContext())
    print(result)