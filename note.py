import torch
import time
import numpy as np
from torchvision import transforms
from PIL import Image
import cv2

def test_gpu_performance():
    """Test GPU performance with various operations"""
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("CUDA is not available. Testing CPU performance instead.")
        device = torch.device('cpu')
    else:
        device = torch.device('cuda')
        print(f"Testing GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Test 1: Basic tensor operations
    print("\n=== Test 1: Basic Tensor Operations ===")
    start_time = time.time()
    
    # Create large tensors
    size = (50, 50, 3)
    tensor1 = torch.randn(size, device=device)
    tensor2 = torch.randn(size, device=device)
    
    # Perform operations
    result = tensor1 + tensor2
    result = torch.matmul(tensor1.view(-1, 3), tensor2.view(3, -1))
    result = torch.exp(tensor1)
    
    torch.cuda.synchronize() if device.type == 'cuda' else None
    elapsed = time.time() - start_time
    print(f"Basic tensor operations: {elapsed:.4f} seconds")
    
    # Test 2: Convolution operations
    print("\n=== Test 2: Convolution Operations ===")
    start_time = time.time()
    
    # Create batch of images
    batch_size = 32
    channels = 3
    height, width = 224, 224
    
    input_tensor = torch.randn(batch_size, channels, height, width, device=device)
    conv_layer = torch.nn.Conv2d(channels, 64, kernel_size=3, padding=1).to(device)
    
    # Forward pass
    output = conv_layer(input_tensor)
    
    torch.cuda.synchronize() if device.type == 'cuda' else None
    elapsed = time.time() - start_time
    print(f"Convolution operations: {elapsed:.4f} seconds")
    
    # Test 3: Memory transfer
    print("\n=== Test 3: Memory Transfer ===")
    start_time = time.time()
    
    # CPU to GPU transfer
    cpu_tensor = torch.randn(1000, 1000)
    gpu_tensor = cpu_tensor.to(device)
    
    # GPU to CPU transfer
    cpu_result = gpu_tensor.cpu()
    
    torch.cuda.synchronize() if device.type == 'cuda' else None
    elapsed = time.time() - start_time
    print(f"Memory transfer: {elapsed:.4f} seconds")
    
    # Test 4: Image processing operations
    print("\n=== Test 4: Image Processing ===")
    start_time = time.time()
    
    # Create synthetic image
    image = torch.randn(1, 3, 480, 640, device=device)
    
    # Apply transforms
    transform = transforms.Compose([
        transforms.Lambda(lambda x: x * 255),
        transforms.Lambda(lambda x: torch.clamp(x, 0, 255)),
    ])
    
    processed = transform(image)
    
    torch.cuda.synchronize() if device.type == 'cuda' else None
    elapsed = time.time() - start_time
    print(f"Image processing: {elapsed:.4f} seconds")
    
    # Test 5: Memory usage
    if device.type == 'cuda':
        print("\n=== Test 5: GPU Memory Usage ===")
        print(f"Allocated: {torch.cuda.memory_allocated() / 1e6:.2f} MB")
        print(f"Cached: {torch.cuda.memory_reserved() / 1e6:.2f} MB")
        
        # Clear cache
        torch.cuda.empty_cache()
        print("GPU cache cleared")
    
    print("\n=== Performance Test Complete ===")

if __name__ == "__main__":
    test_gpu_performance()