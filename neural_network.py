
import numpy as np
import matplotlib.pyplot as plt
import os


# 1. Prepare the dataset
def dataset():
    # Illustrative observations, not real football statistics.
    raw = np.array([
        [8, 60, 40, 2],
        [5, 50, 50, 5],
        [2, 40, 60, 8]
    ])

    X = raw / [10, 100, 100, 10]
    Y = np.eye(3)

    return X, Y


# 2. Initialize weights and biases
def initialize():
    W = [
        np.array([
            [0.2, -0.3, 0.1],
            [0.4, -0.2, 0.3],
            [0.1, 0.1, 0.2],
            [0.3, -0.1, 0.4]
        ]),

        np.array([
            [0.5, 0.2],
            [-0.3, 0.4],
            [0.2, 0.3]
        ]),

        np.array([
            [0.6, 0.2, -0.3],
            [0.1, 0.4, 0.2]
        ])
    ]

    b = [
        np.array([0.1, -0.1, 0.1]),
        np.array([0.1, 0.1]),
        np.array([0.1, 0, -0.1])
    ]

    return W, b


# 3. ReLU activation function
def relu(z):
    return np.maximum(0, z)


# 4. Softmax activation function
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))

    return e / e.sum(axis=1, keepdims=True)


# 5. Forward propagation
def forward(X, W, b):

    # First hidden layer
    z1 = X @ W[0] + b[0]
    h1 = relu(z1)

    # Second hidden layer
    z2 = h1 @ W[1] + b[1]
    h2 = relu(z2)

    # Output layer
    z3 = h2 @ W[2] + b[2]
    p = softmax(z3)

    return z1, h1, z2, h2, z3, p


# 6. Cross-entropy loss
def loss(Y, p):
    return -np.mean(
        np.sum(Y * np.log(np.clip(p, 1e-15, 1)), axis=1)
    )


# 7. Backpropagation
def backward(X, Y, W, cache):
    z1, h1, z2, h2, z3, p = cache

    # Output layer error
    d3 = p - Y

    # Second hidden layer error
    d2 = (d3 @ W[2].T) * (z2 > 0)

    # First hidden layer error
    d1 = (d2 @ W[1].T) * (z1 > 0)

    n = len(X)

    # Weight gradients
    dW = [
        X.T @ d1 / n,
        h1.T @ d2 / n,
        h2.T @ d3 / n
    ]

    # Bias gradients
    db = [
        d1.mean(axis=0),
        d2.mean(axis=0),
        d3.mean(axis=0)
    ]

    return dW, db, (d1, d2, d3)


# 8. Gradient descent parameter updates
def update(W, b, dW, db, alpha):

    new_W = [
        w - alpha * g
        for w, g in zip(W, dW)
    ]

    new_b = [
        v - alpha * g
        for v, g in zip(b, db)
    ]

    return new_W, new_b


# 9. Plot neural network architecture
def plot_architecture():

    layers = [4, 3, 2, 3]

    names = [
        "Input Layer",
        "Hidden Layer 1\nReLU",
        "Hidden Layer 2\nReLU",
        "Output Layer\nSoftmax"
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    positions = []

    # Calculate neuron positions
    for neurons in layers:
        y = np.arange(neurons) - (neurons - 1) / 2
        positions.append(y)

    # Draw connections
    for i in range(len(layers) - 1):
        for y1 in positions[i]:
            for y2 in positions[i + 1]:
                ax.plot(
                    [i, i + 1],
                    [y1, y2],
                    color="gray",
                    alpha=0.4
                )

    # Draw neurons
    for i, neurons in enumerate(layers):

        ax.scatter(
            [i] * neurons,
            positions[i],
            s=1200,
            zorder=3
        )

        for j, y in enumerate(positions[i]):

            if i == 3:
                label = ["A", "B", "C"][j]
            else:
                label = str(j + 1)

            ax.text(
                i, y, label,
                ha="center",
                va="center",
                color="white",
                fontsize=12
            )

        ax.text(
            i, -2.2, names[i],
            ha="center",
            fontsize=11
        )

    ax.set_title("Neural Network Architecture (4-3-2-3)")
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-2.6, 2.1)
    ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        "images/neural_network_architecture.png",
        dpi=300
    )

    plt.show()


# 10. Plot Softmax probabilities
def plot_probabilities(p):

    classes = ["A", "B", "C"]
    probabilities = p.flatten() * 100

    plt.figure(figsize=(8, 5))

    bars = plt.bar(classes, probabilities)

    plt.bar_label(bars, fmt="%.2f%%")

    plt.xlabel("Output Class")
    plt.ylabel("Probability (%)")
    plt.title("Softmax Probabilities - Example A Before Training")
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "images/softmax_probabilities.png",
        dpi=300
    )

    plt.show()


# 11. Plot training loss
def plot_training_loss(history):

    plt.figure(figsize=(8, 5))

    plt.plot(range(len(history)), history)

    plt.xlabel("Epoch")
    plt.ylabel("Mean Cross-Entropy Loss")
    plt.title("Neural Network Training Loss")
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "images/training_loss.png",
        dpi=300
    )

    plt.show()


# 12. Main program
def main():

    np.set_printoptions(precision=6, suppress=True)

    # Create images folder automatically
    os.makedirs("images", exist_ok=True)

    X, Y = dataset()
    W, b = initialize()

    alpha = 0.1
    epochs = 1000

    classes = np.array(["A", "B", "C"])

    print("\n===== DATASET =====")
    print("Input X:\n", X)
    print("Target Y:\n", Y)

    print("\n===== NETWORK ARCHITECTURE =====")
    print("4 - 3 - 2 - 3")
    print("Total weights:", sum(w.size for w in W))
    print("Total biases:", sum(v.size for v in b))

    print("\n===== INITIAL WEIGHTS AND BIASES =====")

    for i in range(3):
        print(f"\nW{i+1}:\n", W[i])
        print(f"b{i+1}:", b[i])

    # Worked example A
    print("\n===== WORKED EXAMPLE A =====")

    x = X[:1]
    y = Y[:1]

    # Forward propagation
    cache = forward(x, W, b)

    names = [
        "Z1",
        "H1",
        "Z2",
        "H2",
        "Z3",
        "Softmax"
    ]

    print("\n===== FORWARD PROPAGATION =====")

    for name, value in zip(names, cache):
        print(name, value)

    initial_probabilities = cache[-1].copy()

    # Initial classification
    predicted_class = classes[np.argmax(initial_probabilities)]

    print("\n===== INITIAL CLASSIFICATION =====")

    for name, probability in zip(
        classes, initial_probabilities.flatten()
    ):
        print(f"Class {name}: {probability * 100:.2f}%")

    print("Predicted Class:", predicted_class)
    print("Actual Class: A")

    # Initial loss
    print(
        "\nLoss before:",
        f"{loss(y, cache[-1]):.6f}"
    )

    # Backpropagation
    print("\n===== BACKPROPAGATION =====")

    dW, db, deltas = backward(x, y, W, cache)

    for i in range(3):
        print(f"\nDelta {i+1}:", deltas[i])
        print(f"dW{i+1}:\n", dW[i])
        print(f"db{i+1}:", db[i])

    # Gradient descent update
    print("\n===== GRADIENT DESCENT UPDATE =====")
    print("Learning Rate:", alpha)

    Wnew, bnew = update(W, b, dW, db, alpha)

    print(
        "Updated output weight:",
        f"{Wnew[2][0, 0]:.6f}"
    )

    print(
        "Updated output bias:",
        f"{bnew[2][0]:.6f}"
    )

    print(
        "Loss after:",
        f"{loss(y, forward(x, Wnew, bnew)[-1]):.6f}"
    )

    # Restart from original weights
    # Train using all three observations
    W, b = initialize()

    history = [
        loss(Y, forward(X, W, b)[-1])
    ]

    print("\n===== TRAINING ALL THREE ROWS =====")
    print("Learning Rate:", alpha)
    print("Epochs:", epochs)

    for epoch in range(1, epochs + 1):

        cache = forward(X, W, b)

        dW, db, _ = backward(X, Y, W, cache)

        W, b = update(W, b, dW, db, alpha)

        current_loss = loss(
            Y, forward(X, W, b)[-1]
        )

        history.append(current_loss)

    for epoch in [0, 1, 10, 100, 1000]:
        print(f"Epoch {epoch}: {history[epoch]:.6f}")

    # Final training classification results
    print("\n===== FINAL CLASSIFICATION RESULTS =====")

    final_probabilities = forward(X, W, b)[-1]

    predicted = np.argmax(final_probabilities, axis=1)
    actual = np.argmax(Y, axis=1)

    for i in range(len(X)):

        print(f"\nExample {classes[i]}")

        for name, probability in zip(
            classes, final_probabilities[i]
        ):
            print(f"Class {name}: {probability * 100:.2f}%")

        print("Actual Class:", classes[actual[i]])
        print("Predicted Class:", classes[predicted[i]])

    # Training accuracy
    accuracy = np.mean(predicted == actual) * 100

    print("\n===== FINAL TRAINING RESULTS =====")
    print(f"Initial Loss: {history[0]:.6f}")
    print(f"Final Loss: {history[-1]:.6f}")
    print(f"Training Accuracy: {accuracy:.2f}%")

    # Generate and save all graphs
    plot_architecture()
    plot_probabilities(initial_probabilities)
    plot_training_loss(history)

    print("\nAll graphs saved inside the images folder.")


if __name__ == "__main__":
    main()
