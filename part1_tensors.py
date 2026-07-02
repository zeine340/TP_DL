import torch
import tensorflow as tf
import numpy as np

# Reproducibility
torch.manual_seed(42)
tf.random.set_seed(42)
np.random.seed(42)

# Exercise 1
t_torch = torch.zeros((3, 4))
t_tf = tf.zeros((3, 4))

i_torch = torch.eye(5)
i_tf = tf.eye(5)

r_torch = torch.randn((2, 3, 3))
r_tf = tf.random.normal((2, 3, 3))

print("Random Torch:", r_torch[0, 0, 0].item())
print("Random TF:", r_tf[0, 0, 0].numpy())

# Exercise 2
arr = np.arange(1, 13).reshape(3, 4)

torch_tensor = torch.from_numpy(arr).float()
tf_tensor = tf.convert_to_tensor(arr, dtype=tf.float32)

arr[0, 0] = 999
print("Torch shared memory:", torch_tensor[0, 0].item())
print("TF copy:", tf_tensor[0, 0].numpy())

print(torch_tensor.view(2, 6))
print(torch_tensor.view(-1))