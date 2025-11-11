"""
Quick test to verify the environment is working.
Run this before running the full notebook.
"""

import sys
print("Python version:", sys.version)

# Test imports
print("\nTesting imports...")
try:
    import numpy as np
    print("✓ NumPy version:", np.__version__)
except Exception as e:
    print("✗ NumPy failed:", e)

try:
    import torch
    print("✓ PyTorch version:", torch.__version__)
    print("  CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("  GPU:", torch.cuda.get_device_name(0))
except Exception as e:
    print("✗ PyTorch failed:", e)

try:
    import matplotlib
    print("✓ Matplotlib version:", matplotlib.__version__)
except Exception as e:
    print("✗ Matplotlib failed:", e)

try:
    from tqdm import tqdm
    print("✓ tqdm available")
except Exception as e:
    print("✗ tqdm failed:", e)

# Test memory
print("\nTesting memory allocation...")
try:
    # Test small array
    test_array = np.random.randn(1000, 5).astype(np.float32)
    print(f"✓ Small array created: {test_array.shape}, {test_array.nbytes / 1024:.2f} KB")

    # Test medium array (40k samples)
    test_array = np.random.randn(40000, 5).astype(np.float32)
    print(f"✓ 40K array created: {test_array.shape}, {test_array.nbytes / 1024:.2f} KB")

    # Test torch tensor
    test_tensor = torch.randn(1000, 1, 5)
    print(f"✓ Torch tensor created: {test_tensor.shape}")

    del test_array, test_tensor
    print("✓ Memory test passed")

except Exception as e:
    print(f"✗ Memory test failed: {e}")

print("\n" + "="*60)
print("Environment test complete!")
print("="*60)
