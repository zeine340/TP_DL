import torch
import tensorflow as tf

# PyTorch
device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")
print("Torch device:", device)

# TensorFlow
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    with tf.device("/GPU:0"):
        a = tf.constant([1.0, 2.0])
else:
    a = tf.constant([1.0, 2.0])

print("TF tensor device handled implicitly")

# Explanation
print("""
PyTorch tensors on GPU must be moved to CPU before NumPy conversion:
tensor.cpu().numpy()

TensorFlow performs this transfer automatically.
""")