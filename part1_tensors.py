import torch
import tensorflow as tf
import numpy as np

# Reproducibility
torch.manual_seed(42)
tf.random.set_seed(42)
np.random.seed(42)

# Exercise 1
matrice_de_zeros_torch = torch.zeros((3, 4))
matrice_de_zeros_tf = tf.zeros((3, 4))

matrice_identite_torch = torch.eye(5)
matrice_identite_tf = tf.eye(5)

matrice_aleatoire_torch = torch.randn((2, 3, 3))
matrice_aleatoire_tf = tf.random.normal((2, 3, 3))

# print("Random Torch:", matrice_aleatoire_torch[0, 0, 0].item())
# print("Random TF:", matrice_aleatoire_tf[0, 0, 0].numpy())


# # Exercise 2
arr = np.arange(1, 13).reshape(3, 4)

torch_tensor = torch.from_numpy(arr).float()
tf_tensor = tf.convert_to_tensor(arr, dtype=tf.float32)

arr[0, 0] = 999
print("Torch shared memory:", torch_tensor[0, 0].item())
print("TF copy:", tf_tensor[0, 0].numpy())

print(torch_tensor.view(2, 6))
print(torch_tensor.view(-1))