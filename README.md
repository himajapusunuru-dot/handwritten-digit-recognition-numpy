# 🧠 Handwritten Digit Recognition using Fully Connected Neural Network (NumPy)

This project implements a **fully connected neural network (FCNN) from
scratch in NumPy** to classify handwritten digits using the **MNIST
dataset**.\
Everything --- including forward pass, backward pass, activations, loss
functions, optimizers, and gradient checking --- is implemented manually
without using deep‑learning frameworks like TensorFlow or PyTorch.

This entire model is contained in **one Python file** for simplicity.

------------------------------------------------------------------------

## 🚀 Features

-   Implementation of **Dense layers**, **ReLU**, **Sigmoid**,
    **Softmax**
-   **Cross‑Entropy** and **MSE Loss**
-   **Stochastic Gradient Descent** + **Momentum** optimizers
-   Automatic MNIST download + preprocessing
-   Optional **gradient checking** for backprop validation
-   Saves model weights, logs, and sample predictions
-   Achieves \~95% accuracy on MNIST test set

------------------------------------------------------------------------

## 📂 Project Structure

    📦 project/
     └── mnist_fcnn.py     # Entire neural network + training code in one file

------------------------------------------------------------------------

## 🧠 Model Architecture

    Input (784)
     → Dense (128) → ReLU
     → Dense (64) → ReLU
     → Dense (10) → Softmax

------------------------------------------------------------------------

## 🔧 Implementation Details

### 1. Layers

-   Fully Connected Layer (Dense)
-   Xavier / He / Normal initialization
-   Manual gradient computation

### 2. Activation Functions

-   ReLU
-   Sigmoid
-   Softmax (numerically stable)

### 3. Loss Functions

-   Mean Squared Error
-   Cross-Entropy Loss (default)

### 4. Optimizers

-   SGD
-   SGD with Momentum

### 5. Extra Features

-   Gradient checking
-   Save/load weights
-   Training history logs

------------------------------------------------------------------------

## 📊 Dataset --- MNIST

-   60,000 training images\
-   10,000 test images\
-   Handwritten digits (0--9)\
-   Automatically downloaded if not available

------------------------------------------------------------------------

## ▶️ How to Run

### 1. Install Dependencies

``` bash
pip install numpy
```

### 2. Run the Training Script

``` bash
python mnist_fcnn.py
```

### 3. Output Files Generated

-   `model_weights.npz`
-   `training_log.txt`
-   `predictions.txt`

------------------------------------------------------------------------

## 📈 Expected Results

-   Test Accuracy: \~95%
-   Training Time: \~4--6 minutes (CPU-dependent)

------------------------------------------------------------------------

## 📌 Key Learning Outcomes

-   Understanding forward & backward propagation\
-   Manual gradient computation\
-   Loss function mechanics\
-   Optimization algorithms\
-   Numerical stability techniques\
-   Training + evaluation loops

------------------------------------------------------------------------

## 🤝 Contributing

Feel free to submit issues or pull requests!
"# handwritten-digit-recognition-numpy" 
"# handwritten-digit-recognition-numpy" 
