"""
AI Intern Week 1 Project: Basic Neural Network
"""

import gzip
import os
import struct
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
MNIST_BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"


def download_mnist():
    os.makedirs(DATA_DIR, exist_ok=True)
    for filename in MNIST_FILES.values():
        path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(path):
            url = MNIST_BASE_URL + filename
            print(f"Downloading {filename} ...")
            try:
                urllib.request.urlretrieve(url, path)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not download {filename}. Check your internet connection "
                    f"and try again. Original error: {exc}"
                ) from exc


def load_images(path):
    with gzip.open(path, "rb") as file:
        magic, count, rows, cols = struct.unpack(">IIII", file.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected image-file header in {path}")
        images = np.frombuffer(file.read(), dtype=np.uint8)
    images = images.reshape(count, rows * cols)
    return images.astype(np.float32) / 255.0


def load_labels(path):
    with gzip.open(path, "rb") as file:
        magic, count = struct.unpack(">II", file.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected label-file header in {path}")
        labels = np.frombuffer(file.read(), dtype=np.uint8)
    if len(labels) != count:
        raise ValueError(f"Label count mismatch in {path}")
    return labels.astype(np.int64)


def one_hot(labels, number_of_classes=10):
    result = np.zeros((len(labels), number_of_classes), dtype=np.float32)
    result[np.arange(len(labels)), labels] = 1.0
    return result


class NeuralNetwork:

    def __init__(self, input_size=784, hidden_size=128, output_size=10, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((input_size, hidden_size)) *
                   np.sqrt(2.0 / input_size)).astype(np.float32)
        self.b1 = np.zeros((1, hidden_size), dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden_size, output_size)) *
                   np.sqrt(2.0 / hidden_size)).astype(np.float32)
        self.b2 = np.zeros((1, output_size), dtype=np.float32)

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def softmax(z):
        shifted = z - np.max(z, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = self.relu(z1)
        z2 = a1 @ self.W2 + self.b2
        probabilities = self.softmax(z2)
        cache = (X, z1, a1, probabilities)
        return probabilities, cache

    @staticmethod
    def cross_entropy(probabilities, y_one_hot):
        epsilon = 1e-9
        probabilities = np.clip(probabilities, epsilon, 1.0)
        return -np.mean(np.sum(y_one_hot * np.log(probabilities), axis=1))

    def backward(self, cache, y_one_hot):
        X, z1, a1, probabilities = cache
        batch_size = X.shape[0]

        dz2 = (probabilities - y_one_hot) / batch_size
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0) 
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        return dW1, db1, dW2, db2

    def update(self, gradients, learning_rate):
        dW1, db1, dW2, db2 = gradients
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

    def predict(self, X, batch_size=1000):
        predictions = []
        for start in range(0, len(X), batch_size):
            probabilities, _ = self.forward(X[start:start + batch_size])
            predictions.append(np.argmax(probabilities, axis=1))
        return np.concatenate(predictions)


def accuracy_score(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def train_model(model, X_train, y_train, X_val, y_val,
                epochs=5, batch_size=128, learning_rate=0.1):
    history = {"train_loss": [], "train_accuracy": [],
               "val_loss": [], "val_accuracy": []}
    rng = np.random.default_rng(123)
    y_train_hot = one_hot(y_train)
    y_val_hot = one_hot(y_val)

    for epoch in range(epochs):
        order = rng.permutation(len(X_train))
        X_shuffled = X_train[order]
        y_shuffled_hot = y_train_hot[order]

        for start in range(0, len(X_train), batch_size):
            end = start + batch_size
            X_batch = X_shuffled[start:end]
            y_batch_hot = y_shuffled_hot[start:end]
            probabilities, cache = model.forward(X_batch)
            gradients = model.backward(cache, y_batch_hot)
            model.update(gradients, learning_rate)

        train_probabilities, _ = model.forward(X_train)
        val_probabilities, _ = model.forward(X_val)
        train_loss = model.cross_entropy(train_probabilities, y_train_hot)
        val_loss = model.cross_entropy(val_probabilities, y_val_hot)
        train_acc = accuracy_score(y_train, np.argmax(train_probabilities, axis=1))
        val_acc = accuracy_score(y_val, np.argmax(val_probabilities, axis=1))

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train loss: {train_loss:.4f} | train accuracy: {train_acc:.2%} | "
            f"validation loss: {val_loss:.4f} | validation accuracy: {val_acc:.2%}"
        )

    return history


def plot_training_history(history, output_dir):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Training")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Validation")
    axes[0].set_title("Loss by Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_accuracy"], marker="o", label="Training")
    axes[1].plot(epochs, history["val_accuracy"], marker="o", label="Validation")
    axes[1].set_title("Accuracy by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def plot_confusion_matrix(y_true, y_pred, output_dir):
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, interpolation="nearest")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("Actual digit")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    fig.colorbar(image, ax=ax, label="Number of images")
    threshold = matrix.max() / 2
    for row in range(10):
        for col in range(10):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                    color="white" if matrix[row, col] > threshold else "black",
                    fontsize=8)
    fig.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def plot_sample_predictions(model, X_test, y_test, output_dir, count=16):
    count = min(count, len(X_test))
    probabilities, _ = model.forward(X_test[:count])
    predictions = np.argmax(probabilities, axis=1)

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X_test[i].reshape(28, 28), cmap="gray")
        color = "green" if predictions[i] == y_test[i] else "red"
        ax.set_title(f"Pred: {predictions[i]} | True: {y_test[i]}", color=color)
        ax.axis("off")
    fig.suptitle("Sample MNIST Predictions (green = correct, red = incorrect)")
    fig.tight_layout()
    path = os.path.join(output_dir, "sample_predictions.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Step 1: Downloading/checking MNIST dataset...")
    download_mnist()

    print("Step 2: Loading data...")
    X_train_all = load_images(os.path.join(DATA_DIR, MNIST_FILES["train_images"]))
    y_train_all = load_labels(os.path.join(DATA_DIR, MNIST_FILES["train_labels"]))
    X_test = load_images(os.path.join(DATA_DIR, MNIST_FILES["test_images"]))
    y_test = load_labels(os.path.join(DATA_DIR, MNIST_FILES["test_labels"]))

    validation_size = 5000
    X_val, y_val = X_train_all[:validation_size], y_train_all[:validation_size]
    X_train, y_train = X_train_all[validation_size:], y_train_all[validation_size:]

    print(f"Training images: {len(X_train):,}")
    print(f"Validation images: {len(X_val):,}")
    print(f"Test images: {len(X_test):,}")

    print("Step 3: Creating neural network...")
    model = NeuralNetwork(input_size=784, hidden_size=128, output_size=10)

    print("Step 4: Training...")
    history = train_model(
        model, X_train, y_train, X_val, y_val,
        epochs=5, batch_size=128, learning_rate=0.1
    )

    print("Step 5: Testing final model...")
    test_predictions = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_predictions)
    print(f"Final test accuracy: {test_accuracy:.2%}")

    plot_training_history(history, OUTPUT_DIR)
    plot_confusion_matrix(y_test, test_predictions, OUTPUT_DIR)
    plot_sample_predictions(model, X_test, y_test, OUTPUT_DIR)

    results_path = os.path.join(OUTPUT_DIR, "results.txt")
    with open(results_path, "w", encoding="utf-8") as file:
        file.write("Basic Neural Network from Scratch - Results\n")
        file.write(f"Final test accuracy: {test_accuracy:.4f} ({test_accuracy:.2%})\n")
        file.write(f"Epochs: {len(history['train_loss'])}\n")
        file.write(f"Training samples: {len(X_train)}\n")
        file.write(f"Validation samples: {len(X_val)}\n")
        file.write(f"Test samples: {len(X_test)}\n")
        file.write("\nEpoch metrics:\n")
        for i in range(len(history["train_loss"])):
            file.write(
                f"Epoch {i + 1}: train_loss={history['train_loss'][i]:.4f}, "
                f"train_accuracy={history['train_accuracy'][i]:.4f}, "
                f"val_loss={history['val_loss'][i]:.4f}, "
                f"val_accuracy={history['val_accuracy'][i]:.4f}\n"
            )
    print(f"Saved {results_path}")
    print("Done! Open the outputs folder to view the plots and results.")


if __name__ == "__main__":
    main()
