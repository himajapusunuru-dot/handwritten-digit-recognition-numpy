import numpy as np
import struct
import gzip
from typing import List, Tuple, Dict
import pickle


# ============================================================================
# Data Loading Utilities
# ============================================================================

def load_mnist(path='data/'):
    """
    Load MNIST dataset from files or download if not present.
    
    Returns:
        X_train, y_train, X_test, y_test as numpy arrays
    """
    import os
    import urllib.request
    
    # Create data directory if it doesn't exist
    if not os.path.exists(path):
        os.makedirs(path)
    
    # MNIST file information
    files = {
        'train_images': 'train-images-idx3-ubyte.gz',
        'train_labels': 'train-labels-idx1-ubyte.gz',
        'test_images': 't10k-images-idx3-ubyte.gz',
        'test_labels': 't10k-labels-idx1-ubyte.gz'
    }
    
    # Download files if not present
    base_url = 'https://raw.githubusercontent.com/fgnt/mnist/master/'
    for file in files.values():
        filepath = os.path.join(path, file)
        if not os.path.exists(filepath):
            print(f"Downloading {file}...")
            urllib.request.urlretrieve(base_url + file, filepath)
    
    # Load data
    def load_images(filename):
        with gzip.open(filename, 'rb') as f:
            magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
            images = np.frombuffer(f.read(), dtype=np.uint8)
            images = images.reshape(num, rows * cols)
            return images / 255.0  # Normalize to [0, 1]
    
    def load_labels(filename):
        with gzip.open(filename, 'rb') as f:
            magic, num = struct.unpack('>II', f.read(8))
            labels = np.frombuffer(f.read(), dtype=np.uint8)
            return labels
    
    X_train = load_images(os.path.join(path, files['train_images']))
    y_train = load_labels(os.path.join(path, files['train_labels']))
    X_test = load_images(os.path.join(path, files['test_images']))
    y_test = load_labels(os.path.join(path, files['test_labels']))
    
    return X_train, y_train, X_test, y_test


def one_hot_encode(y, num_classes=10):
    """Convert integer labels to one-hot encoding."""
    one_hot = np.zeros((y.shape[0], num_classes))
    one_hot[np.arange(y.shape[0]), y] = 1
    return one_hot


# ============================================================================
# Layer Implementedations
# ============================================================================

class Layer:
    """Base class for all layers."""
    def forward(self, X):
        raise NotImplementededError
    
    def backward(self, dL_dY):
        raise NotImplementededError
    
    def get_params(self):
        return {}
    
    def get_grads(self):
        return {}
    
    def set_params(self, params):


class Dense(Layer):
    """
    Fully connected (dense) layer.
    
    Parameters:
        input_dim: Number of input features
        output_dim: Number of output features
        weight_init: Weight initialization method ('xavier', 'he', 'normal')
    """
    def __init__(self, input_dim, output_dim, weight_init='xavier'):
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Initialized weights and biases
        # Use different initialization strategies:
        # - 'xavier': sqrt(2 / (input_dim + output_dim))
        # - 'he': sqrt(2 / input_dim)
        # - 'normal': standard normal * 0.01
      # Shape: (output_dim,)
        
        # Storage for backward pass
        if weight_init=='xavier':
            limit=np.sqrt(6/(input_dim+output_dim))
            self.W = np.random.uniform(-limit,limit,(input_dim,output_dim))
        elif weight_init=='he':
            stddev=np.sqrt(2/input_dim)
            self.W = np.random.normal(0,stddev,(input_dim,output_dim))
        elif weight_init=='normal':
            self.W = np.random.normal(0,0.01,(input_dim,output_dim))
        else:
            raise ValueError("Invalid weight initialization method.")
        self.b = np.zeros(output_dim)
        self.X = None
        self.dW = None
        self.db = None
    
    def forward(self, X):
        """
        Forward pass: Y = XW + b
        
        Args:
            X: Input data, shape (batch_size, input_dim)
            
        Returns:
            Y: Output data, shape (batch_size, output_dim)
        """
        # Implemented forward pass
        # Store X for backward pass
        self.X=X
        return X @ self.W + self.b
    
    def backward(self, dL_dY):
        """
        Backward pass: compute gradients.
        
        Args:
            dL_dY: Gradient of loss w.r.t. output, shape (batch_size, output_dim)
            
        Returns:
            dL_dX: Gradient of loss w.r.t. input, shape (batch_size, input_dim)
        """
        # Computed gradients
        # dL_dW = X.T @ dL_dY
        # dL_db = sum(dL_dY, axis=0)
        # dL_dX = dL_dY @ W.T
        self.dW = self.X.T @ dL_dY
        self.db = np.sum(dL_dY, axis=0)
        dL_dX = dL_dY @ self.W.T
        return dL_dX
    
    def get_params(self):
        return {'W': self.W, 'b': self.b}
    
    def get_grads(self):
        return {'W': self.dW, 'b': self.db}
    
    def set_params(self, params):
        self.W = params['W']
        self.b = params['b']


# ============================================================================
# Activation Functions
# ============================================================================

class Activation(Layer):
    """Base class for activation functions."""
    def __init__(self):
        self.cache = None


class ReLU(Activation):
    """Rectified Linear Unit activation function."""
    
    def forward(self, X):
        """
        Forward pass: f(x) = max(0, x)
        
        Args:
            X: Input data
            
        Returns:
            Output after applying ReLU
        """
        # Implemented ReLU forward pass
        # Store input for backward pass
        self.cache=X
        return np.maximum(0,X)
    
    def backward(self, dL_dY):
        """
        Backward pass: f'(x) = 1 if x > 0 else 0
        
        Args:
            dL_dY: Gradient of loss w.r.t. output
            
        Returns:
            dL_dX: Gradient of loss w.r.t. input
        """
        # Implemented ReLU backward pass
        dL_dX=dL_dY*(self.cache>0)
        return dL_dX


class Sigmoid(Activation):
    """Sigmoid activation function."""
    
    def forward(self, X):
        """
        Forward pass: f(x) = 1 / (1 + exp(-x))
        
        Args:
            X: Input data
            
        Returns:
            Output after applying sigmoid
        """
        # Implemented sigmoid forward pass
        # Store output for backward pass
        S=1/(1+np.exp(-X))
        self.cache=S
        return S
    
    def backward(self, dL_dY):
        """
        Backward pass: f'(x) = f(x) * (1 - f(x))
        
        Args:
            dL_dY: Gradient of loss w.r.t. output
            
        Returns:
            dL_dX: Gradient of loss w.r.t. input
        """
        # Implemented sigmoid backward pass
        S=self.cache
        dL_dX=dL_dY*S*(1-S)
        return dL_dX


class Softmax(Activation):
    """Softmax activation function."""
    
    def forward(self, X):
        """
        Forward pass: f(x_i) = exp(x_i) / sum(exp(x))
        
        Args:
            X: Input data, shape (batch_size, num_classes)
            
        Returns:
            Output probabilities, shape (batch_size, num_classes)
        """
        # Implemented softmax forward pass
        # Subtract max for numerical stability
        exps=np.exp(X-np.max(X,axis=1,keepdims=True))
        S=exps/np.sum(exps,axis=1,keepdims=True)
        self.cache=S
        return S
    
    def backward(self, dL_dY):
        """
        Backward pass for softmax.
        
        Args:
            dL_dY: Gradient of loss w.r.t. output
            
        Returns:
            dL_dX: Gradient of loss w.r.t. input
        """
        # Implemented softmax backward pass
        # This is complex - consider the Jacobian matrix
        return dL_dY


# ============================================================================
# Loss Functions
# ============================================================================

class Loss:
    """Base class for loss functions."""
    def compute(self, y_pred, y_true):
        raise NotImplementededError
    
    def gradient(self, y_pred, y_true):
        raise NotImplementededError


class MSELoss(Loss):
    """Mean Squared Error loss."""
    
    def compute(self, y_pred, y_true):
        """
        Compute MSE loss: L = 0.5 * mean((y_pred - y_true)^2)
        
        Args:
            y_pred: Predictions, shape (batch_size, num_features)
            y_true: True values, shape (batch_size, num_features)
            
        Returns:
            Scalar loss value
        """
        # Implemented MSE loss
        return 0.5 * np.mean((y_pred - y_true) ** 2)

    
    def gradient(self, y_pred, y_true):
        """
        Compute gradient of MSE loss.
        
        Args:
            y_pred: Predictions
            y_true: True values
            
        Returns:
            Gradient w.r.t. predictions
        """
        # Implemented MSE gradient
        # dL/dy_pred = (y_pred - y_true) / batch_size
        batch_size=y_pred.shape[0]
        return(y_pred - y_true) / batch_size


class CrossEntropyLoss(Loss):
    """Cross-entropy loss for classification."""
    
    def compute(self, y_pred, y_true):
        """
        Compute cross-entropy loss: L = -mean(sum(y_true * log(y_pred)))
        
        Args:
            y_pred: Predicted probabilities, shape (batch_size, num_classes)
            y_true: True labels (one-hot), shape (batch_size, num_classes)
            
        Returns:
            Scalar loss value
        """
        # Implemented cross-entropy loss
        # Add small epsilon to prevent log(0)
        epsilon = 1e-12
        y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
    
    def gradient(self, y_pred, y_true):
        """
        Compute gradient of cross-entropy loss.
        
        Args:
            y_pred: Predicted probabilities
            y_true: True labels (one-hot)
            
        Returns:
            Gradient w.r.t. predictions
        """
        # Implemented cross-entropy gradient
        # For softmax + cross-entropy: gradient = (y_pred - y_true) / batch_size
        batch_size = y_pred.shape[0]
        return (y_pred - y_true) / batch_size


# ============================================================================
# Optimizers
# ============================================================================

class Optimizer:
    """Base class for optimizers."""
    def update(self, params, grads):
        raise NotImplementededError


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer."""
    
    def __init__(self, learning_rate=0.01):
        self.lr = learning_rate
    
    def update(self, params, grads):
        """
        Update parameters using vanilla SGD.
        
        Args:
            params: Dictionary of parameters
            grads: Dictionary of gradients
        """
        # Implemented SGD update rule
        # params = params - learning_rate * grads
        for key in params:
            params[key] = params[key].astype(np.float64)
            params[key] -= self.lr * grads[key]


class Momentum(Optimizer):
    """SGD with momentum optimizer."""
    
    def __init__(self, learning_rate=0.01, momentum=0.9):
        self.lr = learning_rate
        self.momentum = momentum
        self.velocity = {}
    
    def update(self, params, grads):
        """
        Update parameters using SGD with momentum.
        
        Args:
            params: Dictionary of parameters
            grads: Dictionary of gradients
        """
        # Implemented momentum update rule
        # v = momentum * v - learning_rate * grads
        # params = params + v
        for key in params.keys():
            params[key] = params[key].astype(np.float64)
            if key not in self.velocity:
                self.velocity[key] = np.zeros_like(grads[key], dtype=np.float64)
            self.velocity[key] = self.momentum * self.velocity[key] - self.lr * grads[key]
            params[key] += self.velocity[key]


# ============================================================================
# Neural Network Class
# ============================================================================

class NeuralNetwork:
    """
    Modular neural network Implementedation.
    
    Example usage:
        model = NeuralNetwork()
        model.add(Dense(784, 128))
        model.add(ReLU())
        model.add(Dense(128, 10))
        model.add(Softmax())
        model.compile(loss=CrossEntropyLoss(), optimizer=SGD(0.01))
        model.fit(X_train, y_train, epochs=10, batch_size=32)
    """
    
    def __init__(self):
        self.layers = []
        self.loss_fn = None
        self.optimizer = None
    
    def add(self, layer):
        """Add a layer to the network."""
        self.layers.append(layer)
    
    def compile(self, loss, optimizer):
        """Configure the model for training."""
        self.loss_fn = loss
        self.optimizer = optimizer
    
    def forward(self, X):
        """
        Forward propagation through all layers.
        
        Args:
            X: Input data
            
        Returns:
            Output of the network
        """
        # Implemented forward pass through all layers
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        return output
    
    def backward(self, dL_dY):
        """
        Backward propagation through all layers.
        
        Args:
            dL_dY: Gradient of loss w.r.t. network output
        """
        # Implemented backward pass through all layers in reverse order
        grad = dL_dY
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    
    def update_params(self):
        """Update parameters of all trainable layers using the optimizer."""
        # Collect parameters and gradients from all layers
        # Use optimizer to update parameters
        for layer in self.layers:
            params = layer.get_params()
            grads = layer.get_grads()
            if params and grads:
                self.optimizer.update(params, grads)
                layer.set_params(params)
      # ...existing code...
    def set_params(self, params_dict):
        for layer in self.layers:
            if hasattr(layer, 'set_params'):
                layer.set_params(params_dict)
    
    def fit(self, X_train, y_train, epochs, batch_size, 
            X_val=None, y_val=None, verbose=True):
        """
        Train the neural network.
        
        Args:
            X_train: Training data
            y_train: Training labels
            epochs: Number of training epochs
            batch_size: Batch size for mini-batch training
            X_val: Validation data (optional)
            y_val: Validation labels (optional)
            verbose: Print training progress
            
        Returns:
            Dictionary containing training history
        """
        history = {'train_loss': [], 'train_acc': [], 
                   'val_loss': [], 'val_acc': []}
        
        n_samples = X_train.shape[0]
        n_batches = n_samples // batch_size
        
        for epoch in range(epochs):            
            # Implemented training loop
            # 1. Shuffle training data
            # 2. Process mini-batches
            # 3. Forward pass
            # 4. Compute loss
            # 5. Backward pass
            # 6. Update parameters
            # 7. Track metrics
              perm = np.random.permutation(n_samples)
              X_train_shuffled = X_train[perm]
              y_train_shuffled = y_train[perm] 
              epoch_loss=0
              epoch_correct=0
              for i in range(0, n_samples, batch_size):
                X_batch = X_train_shuffled[i:i+batch_size]
                y_batch = y_train_shuffled[i:i+batch_size]
                outputs = self.forward(X_batch)
                loss = self.loss_fn.compute(outputs, y_batch)
                epoch_loss += loss * X_batch.shape[0]
                preds=np.argmax(outputs,axis=1)
                labels = np.argmax(y_batch, axis=1)
                epoch_correct += np.sum(preds == labels)
                grad_loss = self.loss_fn.gradient(outputs, y_batch)
                self.backward(grad_loss)
                self.update_params()
              epoch_loss /= n_samples
              epoch_acc = epoch_correct / n_samples
              history['train_loss'].append(epoch_loss)
              history['train_acc'].append(epoch_acc)
              if X_val is not None and y_val is not None:
                val_loss, val_acc = self.evaluate(X_val, y_val)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)            
              if verbose:
                print(f"Epoch {epoch+1}/{epochs}")
                # Print metrics
            
        return history
    
    def predict(self, X):
        """
        Make predictions on input data.
        
        Args:
            X: Input data
            
        Returns:
            Predictions (class indices for classification)
        """
        # Forward pass and return predictions
        outputs = self.forward(X)
        return np.argmax(outputs, axis=1)
    
    def evaluate(self, X, y):
        """
        Evaluate model performance.
        
        Args:
            X: Input data
            y: True labels
            
        Returns:
            loss, accuracy
        """
        # Compute loss and accuracy
        outputs = self.forward(X)
        loss = self.loss_fn.compute(outputs, y)
        preds = np.argmax(outputs, axis=1)
        labels = np.argmax(y, axis=1)
        accuracy = np.mean(preds == labels)
        return loss, accuracy
    
    def save_weights(self, filename):
        """Save model weights to file."""
        weights = {}
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'get_params'):
                weights[f'layer_{i}'] = layer.get_params()
        np.savez(filename, **weights)
    
    def load_weights(self, filename):
        """Load model weights from file."""
        weights = np.load(filename)
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'set_params') and f'layer_{i}' in weights:
                layer.set_params(weights[f'layer_{i}'])


# ============================================================================
# Gradient Checking
# ============================================================================

def gradient_check(model, X, y, epsilon=1e-7):

    """
    Verify gradients using finite differences.
    
    Args:
        model: Neural network model
        X: Sample input data
        y: Sample labels
        epsilon: Small value for numerical differentiation
        
    Returns:
        Dictionary with gradient checking results
    """
    # Implemented gradient checking
    # 1. Compute gradients using backpropagation
    # 2. Compute numerical gradients using finite differences
    # 3. Compare and return relative error
    errors = {}
    y_pred = model.forward(X)
    dL_dY = model.loss_fn.gradient(y_pred, y)
    model.backward(dL_dY)
    for i, layer in enumerate(model.layers):
        params = layer.get_params()
        grads = layer.get_grads()
        if not params or not grads:
            continue
        for name in params:
            param = params[name]
            grad = grads[name]
            if param is None or grad is None:
                continue

            numeric_grad = np.zeros_like(param)
            it = np.nditer(param, flags=['multi_index'], op_flags=['readwrite'])
            while not it.finished:
                idx = it.multi_index
                orig_val = param[idx]

                # Perturb up
                param[idx] = orig_val + epsilon
                model.set_params({**params, name: param})  # Update parameter temporarily
                loss_plus = model.loss_fn.compute(model.forward(X), y)

                # Perturb down
                param[idx] = orig_val - epsilon
                model.set_params({**params, name: param})
                loss_minus = model.loss_fn.compute(model.forward(X), y)

                # Restore original value
                param[idx] = orig_val
                model.set_params(params)

                # Approximate gradient
                numeric_grad[idx] = (loss_plus - loss_minus) / (2 * epsilon)
                it.iternext()
            numerator = np.linalg.norm(grad - numeric_grad)
            denominator = np.linalg.norm(grad) + np.linalg.norm(numeric_grad) + 1e-12
            rel_error = numerator / denominator
            errors[f'layer{i}_{name}'] = rel_error
    return errors



    pass


# ============================================================================
# Main Training Script
# ============================================================================

if __name__ == "__main__":
    # Load MNIST dataset
    print("Loading MNIST dataset...")
    X_train, y_train, X_test, y_test = load_mnist()
    
    # Convert labels to one-hot encoding
    y_train_oh = one_hot_encode(y_train)
    y_test_oh = one_hot_encode(y_test)
    
    # Create model
    print("Building neural network...")
    model = NeuralNetwork()
    model.add(Dense(784, 128))
    model.add(ReLU())
    model.add(Dense(128, 64))
    model.add(ReLU())
    model.add(Dense(64, 10))
    model.add(Softmax())
    
    
    # Build the network architecture
    # Input (784) → Dense (128) → ReLU → Dense (64) → ReLU → Dense (10) → Softmax
    
    # Compile model with CrossEntropyLoss and SGD optimizer
    print("Compiling model...")
    model.compile(loss=CrossEntropyLoss(), optimizer=SGD(learning_rate=0.01))
    
    # Train the model
    print("Training model...")
    # history = model.fit(...)
    history = model.fit(X_train, y_train_oh, epochs=10, batch_size=32, verbose=True)
    
    # Evaluate on test set
    test_loss, test_acc = model.evaluate(X_test, y_test_oh)
    print("Evaluating model...")
    # test_loss, test_acc = model.evaluate(X_test, y_test_oh)
    print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")
    # Save model weights
    # model.save_weights('model_weights.npz')
    model.save_weights('model_weights.npz')    
    # Save training log
    # with open('training_log.txt', 'w') as f:
    #     f.write("Training Log\n")
    #     ...
    print("Saving training log...")
    with open('training_log.txt', 'w') as f:
        for epoch_idx in range(len(history['train_loss'])):
            f.write(f"Epoch {epoch_idx+1}: loss={history['train_loss'][epoch_idx]}, acc={history['train_acc'][epoch_idx]}\n")
    # Save sample predictions
    # predictions = model.predict(X_test[:100])
    # np.savetxt('predictions_sample.txt', predictions, fmt='%d')
    print("Saving sample predictions...")
    predictions = model.predict(X_test[:100])
    np.savetxt('predictions.txt', predictions, fmt='%d')
    
    print("Training complete!")