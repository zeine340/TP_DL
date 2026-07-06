import torch
import tensorflow as tf

a, b = 1.0, 100.0
lr = 0.002

# PyTorch
x = torch.tensor(0.0, requires_grad=True)
y = torch.tensor(0.0, requires_grad=True)

for _ in range(100):
    loss = (a - x)**2 + b * (y - x**2)**2
    loss.backward()
    with torch.no_grad():
        x -= lr * x.grad
        y -= lr * y.grad
        x.grad.zero_()
        y.grad.zero_()

print("Torch minimum:", x.item(), y.item())

# TensorFlow
x = tf.Variable(0.0)
y = tf.Variable(0.0)

for _ in range(100):
    with tf.GradientTape() as tape:
        loss = (a - x)**2 + b * (y - x**2)**2
    grads = tape.gradient(loss, [x, y])
    x.assign_sub(lr * grads[0])
    y.assign_sub(lr * grads[1])

print("TF minimum:", x.numpy(), y.numpy())