import tensorflow as tf #used to build and train a model
from tensorflow.keras import layers,models #build a neural network
import matplotlib.pyplot as plt #draw graph-display the digit
#load the MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
#turn the images into pixels
x_train, x_test = x_train / 255.0, x_test / 255.0
#build the model
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])
#compile/run the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
#train the model
model.fit(x_train, y_train, epochs=5)
#evaluate
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc}")
#make predictions
predictions = model.predict(x_test)
#display the predicted number 
index=0
plt.imshow(x_test[index], cmap=plt.cm.binary)
plt.title(f"Predicted: {predictions[index].argmax()}")
plt.show()