import tensorflow as tf
import numpy as np
import pandas as pd

# Load dataset
data = pd.read_csv("fer2013.csv")

pixels = data['pixels'].tolist()
faces = []

for pixel_sequence in pixels:
    face = np.array(pixel_sequence.split(' '), dtype='float32')
    face = face.reshape(48, 48)
    faces.append(face)

faces = np.array(faces)
faces = faces / 255.0
faces = faces.reshape(-1, 48, 48, 1)

labels = pd.get_dummies(data['emotion']).values

# Split dataset
x_train = faces[:28709]
y_train = labels[:28709]

x_test = faces[28709:]
y_test = labels[28709:]

# Build lightweight CNN
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(7, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

model.fit(x_train, y_train, epochs=10, batch_size=64)

model.save("emotion_model.h5")

print("Model trained and saved successfully!")
