# 訓練 MNIST 卷積神經網路模型並輸出 mnist_cnn.h5
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
# 為 CNN 增加通道維度
x_train = (x_train.reshape(-1, 28, 28, 1) / 255.0).astype("float32")
x_test  = (x_test.reshape(-1, 28, 28, 1) / 255.0).astype("float32")

model = keras.Sequential([
    layers.Conv2D(32, kernel_size=(3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"),
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

history = model.fit(x_train, y_train,
                    epochs=10, batch_size=128,
                    validation_split=0.1, verbose=2)

test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy = {test_acc:.4f}")

model.save("mnist_cnn.h5")
print("Saved model to mnist_cnn.h5")