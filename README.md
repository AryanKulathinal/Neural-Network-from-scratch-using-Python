# Custom Deep Learning Framework and MNIST Classifier

## Overview
This project implements custom artificial neural networks from scratch using NumPy to classify the MNIST handwritten digit dataset. It explores the foundational math behind deep learning by manually implementing forward propagation, backward propagation, activation functions, loss functions, and optimization algorithms without relying on high-level deep learning libraries like TensorFlow or PyTorch.

The repository includes two distinct approaches:
1. **Model 1**: A functional implementation of a basic two-layer neural network.
2. **Model 2**: A modular, object-oriented deep learning framework featuring customizable layers, advanced optimizers, and a graphical user interface (GUI) for inference.

## Architecture and Features

### Model 1: Functional Neural Network
Located in the `model1/` directory, this implementation focuses on raw mathematical transparency.
- **Architecture**: Input Layer (784 neurons) -> Hidden Layer (20 neurons) -> Output Layer (10 neurons).
- **Core Components**:
  - Custom Gradient Descent implementation.
  - ReLU and Softmax activation functions.
  - Parameter initialization, forward propagation, and backpropagation operations defined explicitly as pure functions.
  - Checkpointing for model parameters (`W1`, `b1`, `W2`, `b2`).

### Model 2: Object-Oriented Deep Learning Framework
Located in the `model2/` directory, this implementation abstracts neural network components into reusable classes, mirroring the structure of modern deep learning frameworks.
- **Layers**: 
  - `LayerDense`: Fully connected layers with L1/L2 weight and bias regularization.
  - `LayerDropout`: Dropout layers with inverted dropout logic for training phase regularization.
  - `LayerOutput`: Dedicated output layer combining Softmax activation with Categorical Cross-Entropy loss for stable gradient computation.
- **Optimizers**: Includes an implementation of the Adam Optimizer (`Optimizer.Adam`) with learning rate decay, momentum, and caching.
- **Loss and Metrics**: Categorical Cross-Entropy loss calculation and accuracy metrics.
- **Model Interface**: A `Model` class to sequentially stack layers, compile, train, and save/load state via Python's `pickle`.

### Interactive GUI
The project includes a Tkinter-based Graphical User Interface (`model2/interface.py`) that loads a pre-trained model and allows users to randomly sample images from the test dataset, visualize the handwritten digit, and view the model's real-time prediction.

## Project Structure
```text
.
├── Dataset/
│   ├── mnist_train.csv       # Training dataset 
│   └── mnist_test.csv        # Testing dataset 
├── model1/
│   ├── dependencies.py       # Core mathematical functions for Model 1
│   └── train.py              # Training script for Model 1
├── model2/
│   ├── library.py            # OOP deep learning framework classes
│   ├── train.py              # Model compilation and training script using the framework
│   └── interface.py          # Tkinter GUI for visual inference
├── saved_models/             # Pickled models from Model 2
├── saved_params/             # NumPy arrays of weights/biases from Model 1
└── exp.py                    # Experimental utility script
```

## Setup and Installation

1. **Clone the repository**:
   Ensure you have cloned this repository to your local machine.

2. **Install Dependencies**:
   The project requires Python 3.x and a few fundamental libraries. Install them via pip:
   ```bash
   pip install numpy pandas Pillow
   ```
   *Note: `tkinter` is used for the GUI. It is included in the standard Python library, but on some Linux distributions, you may need to install it separately (e.g., `sudo apt-get install python3-tk`).*


## Usage

### Training Model 1
To train the functional neural network:
```bash
cd model1
python train.py
```
This will run gradient descent and output the accuracy on the training and validation sets at periodic intervals. Weights and biases are saved in `../saved_params/`.

### Training Model 2
To train the OOP deep learning model using the Adam optimizer:
```bash
cd model2
python train.py
```
This script configures a dense network with dropout, trains it over a specified number of epochs, prints loss and accuracy metrics, and saves the serialized model to `../saved_models/model1.pkl`.

### Running the GUI Inference
To launch the interactive Tkinter application (requires a pre-trained model saved from Model 2):
```bash
cd model2
python interface.py
```
Click the button in the application to randomly sample an image from the test set, render it, and display the network's prediction.
