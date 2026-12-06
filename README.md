# Le-Net-CNN-architecture
# LeNet Convolutional Neural Network for Fashion MNIST Classification

## Overview
This project implements a LeNet-style Convolutional Neural Network (CNN) to classify grayscale clothing images from the Fashion MNIST dataset into ten categories. The model is built with TensorFlow/Keras and trained on 28x28 pixel images.

## Objective
The objective is to implement the LeNet-5 architecture, one of the earliest successful CNN designs, and to evaluate its performance on an image classification task.

## Key Components
- Dataset loading and exploration
- Data preprocessing (pixel normalization and channel dimension handling)
- Model construction using the LeNet architecture
- Model training with validation
- Performance evaluation (accuracy and loss)
- Visualization of training curves
- Model export in `.keras` format

## Dataset
The Fashion MNIST dataset contains 60,000 training images and 10,000 test images. Each image is 28x28 pixels in grayscale and belongs to one of ten classes.

| Label | Class | Label | Class |
|---|---|---|---|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Ankle boot |
| 4 | Coat | 9 | Bag |

## Data Preprocessing
- Pixel values are normalized to the range [0, 1] by dividing by 255.
- A channel dimension is added, giving an input shape of `(28, 28, 1)`.
- Class labels are encoded as integers from 0 to 9.

## Model Architecture

| Layer | Output Shape |
|---|---|
| Input | (28, 28, 1) |
| Conv2D (6 filters, 5x5) | (28, 28, 6) |
| AveragePooling2D (2x2) | (14, 14, 6) |
| Conv2D (16 filters, 5x5) | (10, 10, 16) |
| AveragePooling2D (2x2) | (5, 5, 16) |
| Flatten | 400 |
| Dense (120) | 120 |
| Dense (84) | 84 |
| Dense (10, softmax) | 10 |

## Training Configuration
- Optimizer: Adam
- Loss function: Sparse categorical cross-entropy
- Evaluation metric: Accuracy
- Epochs: XX
- Batch size: XX

## Results

| Metric | Value |
|---|---|
| Training accuracy | XX% |
| Test accuracy | XX% |
| Test loss | XX |

## Tools and Libraries
Python, TensorFlow/Keras, NumPy, Matplotlib

## Repository Structure

| File | Description |
|---|---|
| `LeNet_cnn.ipynb` | Notebook containing the full implementation |
| `CNN_LeNet_Fashion_Mnist.keras` | Trained model file |
| `README.md` | Project documentation |

## Usage
Load the trained model and evaluate it on the test set:

```python
import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist

model = tf.keras.models.load_model("CNN_LeNet_Fashion_Mnist.keras")

(_, _), (x_test, y_test) = fashion_mnist.load_data()
x_test = (x_test.astype("float32") / 255.0)[..., None]

loss, accuracy = model.evaluate(x_test, y_test)
print(f"Test accuracy: {accuracy:.4f}")
```

**Note:** Input images must be normalized to the range [0, 1]. Providing raw pixel values (0 to 255) will cause accuracy to fall to approximately 10%.

## Author
Mohamed Hany Abada, Machine Learning Engineer and Data Analyst
