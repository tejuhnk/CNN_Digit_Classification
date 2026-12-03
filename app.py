import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.utils import to_categorical

st.set_page_config(page_title="MNIST: Perceptron vs ANN vs CNN", page_icon="🔢", layout="wide")

MODEL_DIR = "saved_models"
META_FILE = os.path.join(MODEL_DIR, "meta.json")
NAMES = ["Perceptron", "ANN", "CNN"]


# ---------- Models (same architectures as the notebook) ----------
def build_models():
    perceptron = Sequential([
        Input(shape=(28, 28)),
        Flatten(),
        Dense(10, activation="softmax"),
    ])
    perceptron.compile(optimizer="sgd", loss="categorical_crossentropy", metrics=["accuracy"])

    ann = Sequential([
        Input(shape=(28, 28)),
        Flatten(),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(10, activation="softmax"),
    ])
    ann.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    cnn = Sequential([
        Input(shape=(28, 28, 1)),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(10, activation="softmax"),
    ])
    cnn.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return {"Perceptron": perceptron, "ANN": ann, "CNN": cnn}


def model_input(name, img28):
    """img28: (28, 28) float array in [0, 1]. CNN needs a channel axis."""
    x = img28.reshape(1, 28, 28)
    return x.reshape(1, 28, 28, 1) if name == "CNN" else x


# ---------- Data ----------
@st.cache_data(show_spinner=False)
def load_csv(path):
    df = pd.read_csv(path)
    X = df.drop("label", axis=1).values.astype("float32") / 255.0
    return X.reshape(-1, 28, 28), df["label"].values


# ---------- Training / loading ----------
def train_all(train_path, test_path, epochs, batch_size):
    X_train, y_train = load_csv(train_path)
    X_test, y_test = load_csv(test_path)
    y_train_cat, y_test_cat = to_categorical(y_train, 10), to_categorical(y_test, 10)

    os.makedirs(MODEL_DIR, exist_ok=True)
    models, meta = build_models(), {}
    bar = st.progress(0.0, text="Starting...")
    for i, (name, model) in enumerate(models.items()):
        bar.progress(i / 3, text=f"Training {name}...")
        Xtr, Xte = (X_train[..., None], X_test[..., None]) if name == "CNN" else (X_train, X_test)
        hist = model.fit(Xtr, y_train_cat, epochs=epochs, batch_size=batch_size,
                         validation_data=(Xte, y_test_cat), verbose=0)
        acc = float(model.evaluate(Xte, y_test_cat, verbose=0)[1])
        cm = confusion_matrix(y_test, np.argmax(model.predict(Xte, verbose=0), axis=1))
        meta[name] = {"history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
                      "test_acc": acc, "cm": cm.tolist()}
        model.save(os.path.join(MODEL_DIR, f"{name}.keras"))
    with open(META_FILE, "w") as f:
        json.dump(meta, f)
    bar.progress(1.0, text="Done")
    return models, meta


def load_saved():
    if not os.path.exists(META_FILE):
        return None
    try:
        models = {n: load_model(os.path.join(MODEL_DIR, f"{n}.keras")) for n in NAMES}
        with open(META_FILE) as f:
            return models, json.load(f)
    except Exception:
        return None


if "bundle" not in st.session_state:
    st.session_state.bundle = load_saved()


# ---------- Sidebar ----------
st.sidebar.header("Training")
train_path = st.sidebar.text_input("Train CSV", "mnist_train.csv")
test_path = st.sidebar.text_input("Test CSV", "mnist_test.csv")
epochs = st.sidebar.slider("Epochs", 1, 15, 5)
batch_size = st.sidebar.select_slider("Batch size", [16, 32, 64, 128], value=32)

if st.sidebar.button("Train all 3 models", type="primary"):
    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        st.sidebar.error("CSV file(s) not found. Check the paths.")
    else:
        st.session_state.bundle = train_all(train_path, test_path, epochs, batch_size)
        st.sidebar.success("Models trained and saved.")

st.title("🔢 MNIST digit classifier")
st.caption("Perceptron vs ANN vs CNN, the three models from the notebook.")

bundle = st.session_state.bundle
if bundle is None:
    st.info("No trained models yet. Set the CSV paths in the sidebar and click **Train all 3 models**.")
    st.stop()
models, meta = bundle

tab_pred, tab_cmp, tab_cm = st.tabs(["Predict", "Compare models", "Confusion matrix"])

# ---------- Predict ----------
with tab_pred:
    left, right = st.columns([1, 2])
    with left:
        source = st.radio("Input", ["Upload an image", "Random MNIST test sample"])
        img28, true_label = None, None

        if source == "Upload an image":
            up = st.file_uploader("Image of a single digit", type=["png", "jpg", "jpeg"])
            invert = st.checkbox("Invert colours (dark digit on light background)", value=True)
            if up:
                img = ImageOps.grayscale(Image.open(up))
                if invert:
                    img = ImageOps.invert(img)
                img28 = np.asarray(img.resize((28, 28), Image.LANCZOS), dtype="float32") / 255.0
        else:
            if not os.path.exists(test_path):
                st.warning("Test CSV not found.")
            else:
                X_test, y_test = load_csv(test_path)
                if st.button("Pick another sample") or "idx" not in st.session_state:
                    st.session_state.idx = int(np.random.randint(len(X_test)))
                img28, true_label = X_test[st.session_state.idx], int(y_test[st.session_state.idx])

        if img28 is not None:
            st.image(img28, caption="Model input (28×28)" + (f" · true label: {true_label}" if true_label is not None else ""),
                     width=200, clamp=True)

    with right:
        if img28 is None:
            st.write("Provide an input to see predictions.")
        else:
            cols = st.columns(3)
            for col, name in zip(cols, NAMES):
                probs = models[name].predict(model_input(name, img28), verbose=0)[0]
                col.metric(name, f"Digit {int(np.argmax(probs))}", f"{probs.max() * 100:.1f}% confidence")
                col.bar_chart(pd.Series(probs, index=range(10)), height=180)

# ---------- Compare ----------
with tab_cmp:
    acc_df = pd.DataFrame({"Test accuracy (%)": [meta[n]["test_acc"] * 100 for n in NAMES]}, index=NAMES)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Final test accuracy")
        st.bar_chart(acc_df)
        st.dataframe(acc_df.style.format("{:.2f}"))
    with c2:
        st.subheader("Validation accuracy per epoch")
        st.line_chart(pd.DataFrame({n: meta[n]["history"]["val_accuracy"] for n in NAMES}))

    choice = st.selectbox("Training curves for", NAMES, index=2)
    h = meta[choice]["history"]
    a, b = st.columns(2)
    a.line_chart(pd.DataFrame({"Train": h["accuracy"], "Val": h["val_accuracy"]}))
    a.caption(f"{choice} accuracy")
    b.line_chart(pd.DataFrame({"Train": h["loss"], "Val": h["val_loss"]}))
    b.caption(f"{choice} loss")

# ---------- Confusion matrix ----------
with tab_cm:
    which = st.selectbox("Model", NAMES, index=2, key="cm_model")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(np.array(meta[which]["cm"]), annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{which} confusion matrix")
    st.pyplot(fig)
