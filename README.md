![MNIST DigitVision Banner](assets/banner.png)

# 🧠 MNIST DigitVision — Handwritten Digit Classification

### Comparing Perceptron, Artificial Neural Networks (ANN), and Convolutional Neural Networks (CNN)

**Python** · **TensorFlow/Keras** · **Streamlit** · **Deep Learning** · **MNIST**

[📂 GitHub Repository](https://github.com/tejuhnk/CNN_Digit_Classification) · [🧠 Model Architectures](#-models-implemented) · [⚙️ How It Works](#️-how-it-works) · [💻 Run Locally](#-run-locally)

---

## 🧠 About

How can a computer recognize handwritten digits?

**MNIST DigitVision** explores this through a comparative study of three neural network architectures: Perceptron, Artificial Neural Network (ANN), and Convolutional Neural Network (CNN).

Using the MNIST handwritten digit dataset, the project trains and evaluates each model to understand how different architectures learn patterns from image data.

The project also includes an interactive Streamlit application for digit prediction and model comparison.

## ✨ Features

| Feature | What you can do |
|---|---|
| 🔢 Digit classification | Recognize handwritten digits from 0 to 9 |
| 🧠 Model comparison | Compare Perceptron, ANN, and CNN |
| 📊 Performance analysis | Evaluate model accuracy and loss |
| 🖼️ Image prediction | Upload an image and get a digit prediction |
| 🎲 Random samples | Test models using random MNIST samples |
| 📈 Confusion matrix | Visualize classification performance |
| 💾 Model saving | Save trained models for later use |

## 📦 Dataset

The project uses the **MNIST handwritten digit dataset**.

| Property | Details |
|---|---|
| Dataset | MNIST |
| Training images | 60,000 |
| Testing images | 10,000 |
| Image dimensions | 28 × 28 pixels |
| Image format | Grayscale |
| Classes | 10 (digits 0–9) |
| Features | 784 pixels per flattened image |

Each image contains a handwritten digit represented by pixel intensity values.

## ⚙️ How It Works

| Step | Details |
|---|---|
| Data loading | Load training and testing data from CSV files |
| Normalization | Convert pixel values from 0–255 to 0–1 |
| Reshaping | Reshape images into 28 × 28 dimensions |
| CNN preprocessing | Add a channel dimension for convolutional layers |
| Label encoding | Convert labels into categorical format using one-hot encoding |
| Model training | Train three different neural network architectures |
| Evaluation | Compare accuracy, loss, predictions, and confusion matrix |

## 🧠 Models Implemented

### 1. Perceptron

A simple neural network model that uses flattened image pixels to classify handwritten digits.

**Architecture:**

```text
Input (784 Features)
        ↓
Flatten
        ↓
Dense (10 Neurons)
        ↓
Softmax
        ↓
Digit Prediction (0–9)
```

**Optimizer:** SGD

### 2. Artificial Neural Network (ANN)

A fully connected neural network that learns more complex patterns through multiple hidden layers.

**Architecture:**

```text
Input (784 Features)
        ↓
Dense (128) + ReLU
        ↓
Dense (64) + ReLU
        ↓
Dense (10) + Softmax
        ↓
Digit Prediction (0–9)
```

**Optimizer:** Adam

### 3. Convolutional Neural Network (CNN)

A CNN extracts spatial features from handwritten digit images using convolution and pooling operations.

**Architecture:**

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
Digit Prediction (0–9)
```

**Optimizer:** Adam

## 🏆 Model Evaluation

The three models are evaluated using:

- Training and validation accuracy
- Training and validation loss
- Test accuracy
- Predicted digit labels
- CNN confusion matrix

| Model | Architecture | Test Accuracy |
|---|---|---|
| Perceptron | Single Dense Layer | Add measured result |
| ANN | Fully Connected Layers | Add measured result |
| CNN | Convolutional Layers | Add measured result |

*Replace the placeholders with the actual test results from your notebook.*

## 💻 Streamlit Application

The project includes an interactive Streamlit dashboard where users can:

- Train and compare all three models.
- Upload a handwritten digit image for prediction.
- Test predictions using random MNIST samples.
- View model performance comparisons.
- Explore the CNN confusion matrix.
- Save trained models in the `saved_models/` directory.

## 🚀 Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/tejuhnk/CNN_Digit_Classification.git
```

**2. Navigate to the project directory**

```bash
cd CNN_Digit_Classification
```

**3. Create a virtual environment (optional)**

```bash
python -m venv venv
```

**4. Activate the environment**

Windows:

```bash
venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Launch the Streamlit application**

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
CNN_Digit_Classification/
│
├── assets/
│   └── banner.png
│
├── CNN.ipynb
├── app.py
├── requirements.txt
├── README.md
│
├── mnist_train.csv
├── mnist_test.csv
│
└── saved_models/
```

## 🔭 Future Scope

- Experiment with deeper CNN architectures.
- Apply data augmentation to improve generalization.
- Explore batch normalization and different optimizers.
- Deploy the application as a web-based digit recognition system.
- Experiment with additional handwritten character datasets.

## 🎯 Learning Outcomes

- Understanding the fundamentals of neural networks.
- Comparing traditional perceptron models with ANN and CNN.
- Learning image preprocessing and normalization.
- Understanding convolution and pooling operations.
- Evaluating classification models using performance metrics.
- Building interactive machine learning applications with Streamlit.

---

## 👨‍💻 Author

**Tejas Kulkarni**  
Artificial Intelligence & Data Science

[GitHub Profile](https://github.com/tejuhnk)