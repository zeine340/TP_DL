import torch
import tensorflow as tf
import numpy as np

print(f"PyTorch Version: {torch.__version__} | CUDA Available: {torch.cuda.is_available()}")
print(f"TensorFlow Version: {tf.__version__} | GPU Detected: {tf.config.list_physical_devices('GPU')}")