# 🧠 MNIST DigitVision
### A Comparative Deep Learning Study of Perceptron, ANN & CNN

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white">
  <img src="https://img.shields.io/badge/Deep%20Learning-Neural%20Networks-8A2BE2?style=for-the-badge">
  <img src="https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white">
</p>

<p align="center">
  <b>From pixels to predictions — exploring how neural networks learn to recognize handwritten digits.</b>
</p>

<p align="center">
  <a href="https://github.com/tejuhnk/CNN_Digit_Classification">📂 GitHub Repository</a> &nbsp; • &nbsp;
  <a href="#-model-architectures">🧠 Architectures</a> &nbsp; • &nbsp;
  <a href="#-streamlit-application">🚀 Live Application</a> &nbsp; • &nbsp;
  <a href="#-getting-started">⚙️ Setup</a>
</p>

---

## 🎯 Project Overview

How does a neural network learn to recognize handwritten digits?

**MNIST DigitVision** explores this question through a comparative implementation of three neural network architectures: **Perceptron, Artificial Neural Network (ANN), and Convolutional Neural Network (CNN).**

Using the MNIST handwritten digit dataset, this project investigates how different architectures learn patterns from 28 × 28 grayscale images and how their learning capabilities affect classification performance.

Instead of relying on a single model, the project trains and evaluates three approaches using accuracy metrics, learning curves, prediction comparisons, and confusion matrix analysis.

## ✨ Key Highlights

| Feature | Description |
|---|---|
| 🧠 Three architectures | Perceptron, ANN and CNN implementations |
| 🖼️ Image processing | Preprocessing of 28 × 28 grayscale images |
| ⚙️ Model training | TensorFlow and Keras-based neural networks |
| 📈 Learning analysis | Training and validation accuracy and loss curves |
| 🔍 Prediction comparison | Compare predictions across all three models |
| 🎯 Error analysis | CNN confusion matrix |
| 📊 Performance evaluation | Test accuracy comparison |
| 🖥️ Interactive interface | Streamlit application for digit classification |

## 📦 Dataset: MNIST Handwritten Digits

The MNIST dataset is a collection of handwritten digit images representing ten classes, from 0 to 9.

| Property | Description |
|---|---|
| Image dimensions | 28 × 28 pixels |
| Image channels | 1 (Grayscale) |
| Number of classes | 10 |
| Input features | 784 pixel values |
| Pixel range | 0–255 |
| Classification type | Multi-class classification |

**Dataset files used:**
- `mnist_train.csv`
- `mnist_test.csv`

These files must be available in the expected working directory before running the notebook or training the application.

## 🏗️ Model Architectures

This project compares three approaches to handwritten digit recognition.

### 1. Perceptron — Neural Network Baseline

A simple baseline model that learns a direct mapping from flattened image pixels to ten digit classes.

**Architecture**

```text
28 × 28 Image
      ↓
   Flatten
      ↓
 Dense (10)
      ↓
   Softmax
      ↓
Digit Prediction (0–9)
```

- Flatten layer
- Dense output layer with 10 neurons
- Softmax activation
- SGD optimizer

### 2. Artificial Neural Network (ANN)

A fully connected neural network that learns nonlinear relationships between pixel values through multiple hidden layers.

**Architecture**

```text
Input (784)
     ↓
Dense (128) + ReLU
     ↓
Dense (64) + ReLU
     ↓
Dense (10) + Softmax
     ↓
Digit Prediction
```

- Flatten layer
- Hidden layer with 128 neurons
- Hidden layer with 64 neurons
- ReLU activation
- Softmax output layer
- Adam optimizer

### 3. Convolutional Neural Network (CNN)

A CNN learns spatial patterns and visual features from image data using convolution and pooling operations.

**Architecture**

```text
Input (28 × 28 × 1)
        ↓
Conv2D (32) + ReLU
        ↓
  MaxPooling2D
        ↓
Conv2D (64) + ReLU
        ↓
  MaxPooling2D
        ↓
      Flatten
        ↓
Dense (128) + ReLU
        ↓
   Dropout (0.5)
        ↓
Dense (10) + Softmax
        ↓
  Digit Prediction
```

- Two convolutional layers
- Two max-pooling layers
- Dense layer with 128 neurons
- Dropout regularization (0.5)
- Softmax output for 10 classes
- Adam optimizer

## ⚙️ Data Preprocessing Pipeline

The following preprocessing operations are performed:

1. Separate input pixel values and digit labels.
2. Convert pixel values to `float32`.
3. Normalize pixel intensities from 0–255 to 0–1.
4. Reshape images into 28 × 28 arrays.
5. Add a channel dimension for CNN input.
6. Convert labels into one-hot encoded vectors.

## 📊 Model Evaluation & Comparison

All three architectures are evaluated to understand their classification performance.

**Evaluation techniques:**

- **Test Accuracy:** Measures correctly classified digits.
- **Training Accuracy:** Tracks model learning during training.
- **Validation Accuracy:** Evaluates generalization during training.
- **Loss Curves:** Compares training and validation loss.
- **Prediction Comparison:** Examines predictions from all three models.
- **Confusion Matrix:** Analyzes CNN classification errors.

### Model Performance

| Model | Test Accuracy |
|---|---:|
| Perceptron | Add measured result |
| ANN | Add measured result |
| CNN | Add measured result |

*Replace the placeholders with your actual notebook results.*

## 🖥️ Streamlit Application

The project also includes an interactive Streamlit interface that brings the three models together.

**Application capabilities:**

- Train all three neural network models.
- Predict digits using an uploaded image.
- Test predictions using random samples.
- Compare predictions across different architectures.
- Visualize the CNN confusion matrix.
- Reuse trained models saved in `saved_models/`.

### Run the application

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Application workflow:**

1. Place `mnist_train.csv` and `mnist_test.csv` in the project folder.
2. Launch the Streamlit application.
3. Select **Train all 3 models** from the sidebar.
4. Explore the Predict, Compare Models, and Confusion Matrix tabs.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning Utilities | Scikit-learn |
| Interactive UI | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |

## 🚀 Getting Started

### Prerequisites

- Python installed
- Jupyter Notebook
- Required project dependencies
- MNIST CSV dataset files

### 1. Clone the repository

```bash
git clone https://github.com/tejuhnk/CNN_Digit_Classification.git

cd CNN_Digit_Classification
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Ensure the following files are available in the project directory:

```text
mnist_train.csv
mnist_test.csv
```

### 4. Run the Jupyter Notebook

```bash
jupyter notebook
```

Open `CNN.ipynb` and execute the cells in order.

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
CNN_Digit_Classification/
│
├── CNN.ipynb              # Model implementation and comparison
├── app.py                 # Interactive Streamlit application
├── Readme.txt             # Project documentation
├── requirements.txt       # Python dependencies
├── .gitignore             # Git ignored files
│
├── mnist_train.csv        # Training dataset (required)
├── mnist_test.csv         # Testing dataset (required)
│
└── saved_models/          # Saved trained models (generated)
```

*Dataset files and saved models may be excluded from GitHub. Make sure to provide access to the dataset separately if they are not included.*

## 🔮 Future Improvements

- Experiment with deeper CNN architectures.
- Optimize hyperparameters such as learning rate and batch size.
- Compare precision, recall and F1-score across models.
- Analyze individual misclassified digit images.
- Implement model persistence and faster model loading.
- Explore data augmentation to improve generalization.

## 🎓 Learning Outcomes

Through this project, I explored:

- Differences between linear classification and deep neural networks.
- How ANN hidden layers learn nonlinear patterns.
- How CNNs extract spatial features from image data.
- Image normalization and reshaping for neural network input.
- The role of convolution, pooling and dropout.
- Model training, validation and generalization.
- Performance evaluation using accuracy and confusion matrices.

---

## 👨‍💻 Author

**Tejas Kulkarni**  
Artificial Intelligence & Data Science

[GitHub Profile](https://github.com/tejuhnk) · [Project Repository](https://github.com/tejuhnk/CNN_Digit_Classification)

<p align="center">
  <i>Exploring Deep Learning, One Digit at a Time.</i>
</p>