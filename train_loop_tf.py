import tensorflow as tf
from tensorflow.keras.datasets import mnist
from part3_cnn_tf import CNN

(x_train, y_train), _ = mnist.load_data()
x_train = x_train[..., None] / 255.0

model = CNN()
optimizer = tf.keras.optimizers.Adam(0.001)
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

for x, y in zip(x_train[:64], y_train[:64]):
    with tf.GradientTape() as tape:
        logits = model(x[None, ...], training=True)
        # loss = loss_fn([y], logits)
        y = tf.convert_to_tensor([y], dtype=tf.int32)
        loss = loss_fn(y, logits)
        
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

print("TF training step completed")