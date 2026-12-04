# ⚽ Football Classification — Neural Network

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blue)
![Neural Network](https://img.shields.io/badge/Neural%20Network-4--3--2--3-orange)
![Classification](https://img.shields.io/badge/ML-Classification-green)
![Implementation](https://img.shields.io/badge/Implementation-From%20Scratch-purple)

## 📖 Project Overview

This machine learning final project demonstrates how
a neural network learns relationships between football
performance features to classify observations into
three possible output classes.

The neural network is implemented from scratch using
NumPy without relying on TensorFlow, PyTorch or
Scikit-learn.

The project applies forward propagation, activation
functions, cross-entropy loss, backpropagation and
Gradient Descent.

**Research Question:** How can a multilayer neural
network learn relationships between multiple football
features to classify observations into three categories?

The dataset contains illustrative football observations
rather than actual match statistics.

---

## 🎯 Project Objectives

- Understand the structure of a neural network.
- Normalize input features.
- Implement one-hot encoding.
- Initialize weights and biases.
- Perform forward propagation.
- Apply ReLU and Softmax activation functions.
- Calculate cross-entropy loss.
- Implement backpropagation.
- Optimize parameters using Gradient Descent.
- Evaluate training classification results.
- Visualize the learning process.

---

## 📊 Visualizations

### Neural Network Architecture

<p align="center">
  <img src="images/neural_network_architecture.png" width="90%">
</p>

The neural network uses a 4–3–2–3 architecture
consisting of four input neurons, two hidden layers
and three output neurons.

### Classification and Model Training

<table>
  <tr>
    <td align="center" width="50%">
      <b>Softmax Probabilities</b><br>
      <img src="images/softmax_probabilities.png" width="100%">
    </td>
    <td align="center" width="50%">
      <b>Training Loss</b><br>
      <img src="images/training_loss.png" width="100%">
    </td>
  </tr>
</table>

The Softmax graph displays the initial classification
probabilities for Example A.

The training loss graph demonstrates how the neural
network reduces its loss over 1,000 epochs.

---

## 🏆 Dataset

The dataset consists of three illustrative football
observations with four input features.

| Example | Shots | Possession (%) | Pass Accuracy (%) | Defense Score | Class |
|---|---:|---:|---:|---:|---|
| A | 8 | 60 | 40 | 2 | A |
| B | 5 | 50 | 50 | 5 | B |
| C | 2 | 40 | 60 | 8 | C |

### Input Features

- Shots
- Ball possession
- Pass accuracy
- Defense score

### Output Classes

The three classes can be interpreted as:

| Class | Illustrative Outcome |
|---|---|
| A | Win |
| B | Draw |
| C | Loss |

These labels are illustrative and do not represent
verified football match results.

---

## 🔢 Data Preprocessing

### Normalization

The input features are scaled to smaller values
to make the numerical calculations easier to handle.

- Shots are divided by 10.
- Possession is divided by 100.
- Pass accuracy is divided by 100.
- Defense score is divided by 10.

The normalized input matrix is:

$$
X=
\begin{bmatrix}
0.8 & 0.6 & 0.4 & 0.2\\
0.5 & 0.5 & 0.5 & 0.5\\
0.2 & 0.4 & 0.6 & 0.8
\end{bmatrix}
$$

### One-Hot Encoding

The target classes are represented using binary vectors.

| Class | Target Vector |
|---|---|
| A | [1, 0, 0] |
| B | [0, 1, 0] |
| C | [0, 0, 1] |

The value 1 represents the correct class, while
0 represents the other classes.

---

## 🧠 Neural Network Architecture

The project uses a 4–3–2–3 neural network.

| Layer | Neurons | Activation Function |
|---|---:|---|
| Input Layer | 4 | None |
| Hidden Layer 1 | 3 | ReLU |
| Hidden Layer 2 | 2 | ReLU |
| Output Layer | 3 | Softmax |

### Network Structure

```mermaid
flowchart LR
    A[Input Layer: 4] --> B[Hidden Layer 1: 3]
    B --> C[Hidden Layer 2: 2]
    C --> D[Output Layer: 3]
```

The four input neurons represent the four football
features, while the three output neurons represent
the three classification categories.

The hidden layer sizes were selected to demonstrate
the multilayer architecture studied in class.

### Trainable Parameters

| Layer | Weights | Biases |
|---|---:|---:|
| Hidden Layer 1 | 12 | 3 |
| Hidden Layer 2 | 6 | 2 |
| Output Layer | 6 | 3 |
| **Total** | **24** | **8** |

The neural network contains **32 trainable parameters**.

---

## 📐 Weight and Bias Initialization

Weights determine the influence of the inputs,
while biases allow neurons to adjust their outputs.

Small, different starting values are manually
selected before training.

### First Hidden Layer

$$
W_1=
\begin{bmatrix}
0.2 & -0.3 & 0.1\\
0.4 & -0.2 & 0.3\\
0.1 & 0.1 & 0.2\\
0.3 & -0.1 & 0.4
\end{bmatrix}
$$

$$
b_1=[0.1,-0.1,0.1]
$$

### Second Hidden Layer

$$
W_2=
\begin{bmatrix}
0.5 & 0.2\\
-0.3 & 0.4\\
0.2 & 0.3
\end{bmatrix}
$$

$$
b_2=[0.1,0.1]
$$

### Output Layer

$$
W_3=
\begin{bmatrix}
0.6 & 0.2 & -0.3\\
0.1 & 0.4 & 0.2
\end{bmatrix}
$$

$$
b_3=[0.1,0,-0.1]
$$

These values are initialization parameters rather
than the final optimized parameters.

---

## ➡️ Forward Propagation

Forward propagation passes the input values through
the neural network to calculate output probabilities.

The weighted sum is calculated using:

$$
Z=XW+b
$$

### First Hidden Layer

Using Example A:

$$
X=[0.8,0.6,0.4,0.2]
$$

The first neuron's calculation is:

$$
z_1=0.8(0.2)+0.6(0.4)+0.4(0.1)+0.2(0.3)+0.1
$$

$$
z_1=0.6000
$$

The complete first hidden layer result is:

$$
Z_1=[0.6000,-0.4400,0.5200]
$$

---

## ⚡ Activation Functions

### ReLU

ReLU is used in both hidden layers to introduce
nonlinearity into the neural network.

$$
ReLU(z)=\max(0,z)
$$

- Positive values remain unchanged.
- Negative values become zero.

Applying ReLU to the first hidden layer:

$$
H_1=[0.6000,0,0.5200]
$$

The second hidden layer is calculated using:

$$
Z_2=H_1W_2+b_2
$$

After applying ReLU:

$$
H_2=[0.5040,0.3760]
$$

### Output Layer

The final weighted scores are calculated using:

$$
Z_3=H_2W_3+b_3
$$

The results are:

$$
Z_3=[0.4400,0.2512,-0.1760]
$$

### Softmax

Softmax converts the output scores into probabilities
that add up to 1.

$$
P_i=\frac{e^{z_i}}{\sum_{j=1}^{k}e^{z_j}}
$$

The initial probabilities for Example A are:

| Class | Probability |
|---|---:|
| A | **42.23%** |
| B | 34.96% |
| C | 22.81% |

The class with the highest probability is selected.

**Initial Predicted Class: A**

---

## 📉 Cross-Entropy Loss

Cross-entropy loss measures the difference between
the predicted probability distribution and the
correct target class.

For a single observation:

$$
L=-\sum_{i=1}^{k}y_i\ln(p_i)
$$

For the worked example:

$$
Y=[1,0,0]
$$

Only the probability of the correct class contributes
to the loss.

$$
L=-\ln(0.422288)
$$

$$
L\approx0.862068
$$

A lower loss indicates that the model assigns
a higher probability to the correct class.

---

## 🔄 Backpropagation

Backpropagation works backward through the network
to calculate how the weights and biases affect
the loss function.

### Output Layer Error Signal

$$
\delta_3=P-Y
$$

For Example A:

$$
\delta_3=[-0.5777,0.3496,0.2281]
$$

### Second Hidden Layer Error Signal

$$
\delta_2=(\delta_3W_3^T)\odot ReLU'(Z_2)
$$

### First Hidden Layer Error Signal

$$
\delta_1=(\delta_2W_2^T)\odot ReLU'(Z_1)
$$

The ReLU derivative is:

- 1 when the input is positive.
- 0 otherwise.

### Weight Gradients

For a batch of n observations:

$$
dW_3=\frac{H_2^T\delta_3}{n}
$$

$$
dW_2=\frac{H_1^T\delta_2}{n}
$$

$$
dW_1=\frac{X^T\delta_1}{n}
$$

### Bias Gradients

The bias gradients are calculated by averaging
the corresponding layer error signals across
the training observations.

These gradients are used to update the network's
weights and biases.

---

## 🚀 Gradient Descent

Gradient Descent minimizes the loss by repeatedly
updating the trainable parameters.

### Training Configuration

| Parameter | Value |
|---|---:|
| Learning Rate | 0.1 |
| Epochs | 1,000 |
| Training Observations | 3 |
| Trainable Weights | 24 |
| Trainable Biases | 8 |
| Total Parameters | 32 |

### Parameter Updates

$$
W_{new}=W_{old}-\alpha dW
$$

$$
b_{new}=b_{old}-\alpha db
$$

The learning rate determines the size of each
parameter update.

### Worked Update Example

For the first output weight:

$$
w_{old}=0.6
$$

$$
dw=-0.291167
$$

$$
w_{new}=0.6-0.1(-0.291167)
$$

$$
w_{new}=0.629117
$$

For the corresponding output bias:

$$
b_{new}=0.1-0.1(-0.577712)
$$

$$
b_{new}=0.157771
$$

### Loss Before and After One Update

| Metric | Result |
|---|---:|
| Initial Loss | 0.862068 |
| Loss After One Update | **0.765855** |

This demonstrates how one Gradient Descent update
can reduce the loss.

---

## 🧩 Training Methodology

```mermaid
flowchart TD
    A[Prepare Dataset] --> B[Normalize Inputs]
    B --> C[One-Hot Encoding]
    C --> D[Initialize Weights and Biases]
    D --> E[Forward Propagation]
    E --> F[ReLU and Softmax]
    F --> G[Cross-Entropy Loss]
    G --> H[Backpropagation]
    H --> I[Calculate Gradients]
    I --> J[Update Weights and Biases]
    J --> K{Training Complete?}
    K -->|No| E
    K -->|Yes| L[Final Classification]
    L --> M[Model Evaluation]
```

The worked example demonstrates one training update
using Example A.

The full training process then restarts from the
original parameters and uses all three observations
for 1,000 epochs.

All gradients are calculated before updating
the parameters.

---

## 📈 Training Results

### Loss During Training

| Epoch | Mean Cross-Entropy Loss |
|---:|---:|
| 0 | 1.135633 |
| 1 | 1.130144 |
| 10 | 1.104961 |
| 100 | 0.991484 |
| 1,000 | **0.002187** |

<p align="center">
  <img src="images/training_loss.png" width="80%">
</p>

The decreasing loss demonstrates how the neural
network improves its fit to the training observations.

### Final Classification

After training, the network calculates new Softmax
probabilities using the optimized weights and biases.

| Example | Actual Class | Predicted Class |
|---|---|---|
| A | A | A |
| B | B | B |
| C | C | C |

### Training Performance

| Metric | Result |
|---|---:|
| Initial Training Loss | 1.135633 |
| Final Training Loss | 0.002187 |
| Training Accuracy | 100% |
| Training Epochs | 1,000 |

**The neural network successfully learns to classify
the three illustrative training observations.**

The reported accuracy is training accuracy only.
It does not represent performance on unseen data
or actual football matches.

---

## ⚙️ Program Structure

| Function | Purpose |
|---|---|
| `dataset()` | Creates and normalizes the illustrative dataset |
| `initialize()` | Initializes weights and biases |
| `relu()` | Applies the ReLU activation function |
| `softmax()` | Converts scores into probabilities |
| `forward()` | Performs forward propagation |
| `loss()` | Calculates cross-entropy loss |
| `backward()` | Performs backpropagation and calculates gradients |
| `update()` | Updates weights and biases |
| `plot_architecture()` | Draws the network architecture |
| `plot_probabilities()` | Displays initial Softmax probabilities |
| `plot_training_loss()` | Displays the training loss graph |
| `main()` | Executes the complete program |

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Matrix operations and mathematical calculations |
| Matplotlib | Graphs and visualizations |
| OS | Automatic creation of the images folder |
| GitHub | Project documentation and version control |

The neural network calculations are implemented
manually without external machine learning frameworks.

---

## 📁 Project Structure

```text
football-neural-network-classification/
│
├── neural_network.py
├── README.md
├── requirements.txt
├── .gitignore
│
└── images/
    ├── neural_network_architecture.png
    ├── softmax_probabilities.png
    └── training_loss.png
```

---

## 💻 Installation and Usage

### Install Dependencies

```bash
python -m pip install numpy matplotlib
```

Alternatively:

```bash
python -m pip install -r requirements.txt
```

### Run the Program

```bash
python neural_network.py
```

The program automatically:

1. Creates and normalizes the dataset.
2. Initializes weights and biases.
3. Performs forward propagation.
4. Calculates ReLU and Softmax outputs.
5. Identifies the initial predicted class.
6. Calculates cross-entropy loss.
7. Performs backpropagation.
8. Updates weights and biases.
9. Trains the neural network for 1,000 epochs.
10. Displays final classification probabilities.
11. Calculates training accuracy.
12. Generates and saves three visualizations.

No interactive user input or external dataset
is required.

The graphs are automatically saved inside the
`images/` directory.

Close each graph window to display the next graph
if necessary.

---

## 🏁 Conclusion

This project demonstrates how a multilayer neural
network can learn relationships between multiple
input features to perform classification.

Forward propagation calculates the output
probabilities, while cross-entropy loss measures
the difference between the predicted and correct
outputs.

Backpropagation calculates the gradients, and
Gradient Descent improves the weights and biases
to minimize the loss.

The network reduces its mean training loss from
1.135633 to approximately 0.002187 and learns to
classify all three training observations.

This project demonstrates the fundamental
mathematical concepts behind neural networks
using a football-themed classification problem.

### Limitations

- The dataset contains only three observations.
- The football statistics are illustrative.
- No independent testing dataset is used.
- Training accuracy does not measure generalization.
- The architecture has not been compared with other
  neural network architectures.
- Actual football match prediction accuracy has
  not been verified.

---

## 📚 References

- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Python Documentation](https://docs.python.org/3/)
- Machine Learning Course — Neural Network Lecture Notes

---

## 🎓 Academic Information

**Course:** Machine Learning  
**Project:** Final Project  
**Topic:** Artificial Neural Networks  
**Architecture:** 4–3–2–3  
**Application:** Football Classification  
**Learning Method:** Supervised Learning  

---

<p align="center">
  ⚽ Football × Mathematics × Neural Networks
</p>
