# 😴 NeendAlert
### 🚗 Driver Sleep Detection System

<p align="center">
  <b>Detecting Closed Eyes Through Deep Learning</b>
</p>

---

## 🌟 About the Project

**NeendAlert** is a deep learning-based system designed to detect whether a driver may be falling asleep. Drowsy driving can cause serious road accidents, and drivers may not realise in time that their eyes are closing.

The project trains a Convolutional Neural Network (CNN) in PyTorch to classify an eye image as **open** or **closed**. A webcam application then uses the model to sound an alarm if both eyes stay closed for 2 seconds.

Our goal is to show the complete deep learning workflow, from preparing image data to training, tuning, tracking, saving and using a model.

---

## 🎯 Project Objectives

- 📊 Explore and prepare the eye image dataset.
- 🧪 Split the data by person into training, validation and test sets.
- 🤖 Build and train a CNN from scratch in PyTorch.
- 🎛️ Tune hyperparameters with Optuna.
- 📒 Track every experiment, metric and model with MLflow.
- 📈 Evaluate the best model on unseen test data.
- 🎥 Build a webcam application that sounds an alarm.

---

## 📂 Dataset

The project uses the **MRL Eye Dataset** from Kaggle, which contains infrared eye images.

**Dataset source:**  
[MRL Eye Dataset](https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset)

The dataset is downloaded with KaggleHub. Each image file name carries information about the person and the eye state.

### 🔍 Information Used

| Information | Description |
|---|---|
| Person ID | The first part of the file name, used to split the data by person |
| Eye state | The fifth part of the file name (0 = closed, 1 = open) |
| Image | The eye picture, converted to grayscale and resized to 64 × 64 |

**🎯 Target Variable:** Eye state (open or closed)

### 🧪 Data Split

The people are split, not the images, so the test set contains people the model has never seen.

| Set | Share of people | Images used |
|---|---|---|
| Training | 70% | 3,500 closed + 3,500 open |
| Validation | 15% | 750 closed + 750 open |
| Test | 15% | 750 closed + 750 open |

---

## 🛠️ Technologies & Tools

| Technology | Purpose |
|---|---|
| 🐍 Python | Main programming language |
| 🔥 PyTorch | Building and training the CNN |
| 🖼️ Torchvision | Image transforms and augmentation |
| 🎛️ Optuna | Hyperparameter tuning |
| 📒 MLflow | Experiment tracking and model logging |
| 🐼 Pandas | Reading the split file |
| 🤖 Scikit-learn | Precision, recall, F1 and confusion matrix |
| 📊 Matplotlib | Charts and loss curves |
| 🖼️ Pillow | Opening image files |
| 🔁 ONNX | Exporting the model for the browser |
| 👁️ MediaPipe | Finding the face and eyes in the webcam image |
| 📥 KaggleHub | Dataset downloading |

---

## 🧠 Deep Learning Approach

The project follows a structured workflow:

1. **Data Loading:** Download the eye dataset.
2. **Exploratory Data Analysis (EDA):** Save class count and sample image charts.
3. **Data Preparation:** Split by person into training, validation and test sets.
4. **Data Pipeline:** Use a custom `Dataset` and a `DataLoader`, with augmentation for training images.
5. **Model Training:** Train a CNN with cross-entropy loss and the Adam optimizer.
6. **Model Tuning:** Use Optuna to try different learning rates, batch sizes and dropout values.
7. **Experiment Tracking:** Log parameters, metrics, loss curves and models with MLflow.
8. **Model Evaluation:** Test the best model once on unseen people.
9. **Deployment:** Export the model to ONNX and use it in a webcam application.

### 🤖 Model Used

A small CNN trained from scratch (not a pretrained model):

```text
Input                    1 x 64 x 64
Conv + ReLU + MaxPool    16 x 32 x 32
Conv + ReLU + MaxPool    32 x 16 x 16
Conv + ReLU + MaxPool    64 x 8 x 8
Flatten                  4096
Dropout + Linear         2  (closed, open)
```

### 🎛️ Tuned Hyperparameters

| Hyperparameter | Range |
|---|---|
| Learning rate | 0.0001 to 0.01 |
| Batch size | 32 or 64 |
| Dropout | 0.2 to 0.5 |

Optuna runs 6 trials, and the trial with the lowest validation loss is selected.

---

## 📁 Project Structure

```text
NeendAlert/
│
├── 📄 load.py
├── 📄 prepare_data.py
├── 📄 train.py
├── 📄 evaluate.py
├── 📄 predict.py
├── 📄 requirements.txt
├── 📄 README.md
│
└── 📂 web/
    ├── index.html
    ├── script.js
    └── model.onnx
```

Files created when you run the project:

```text
data/               downloaded images and splits.csv
mlflow.db           MLflow runs, parameters and metrics
mlruns/             MLflow models and plots
best_model.txt      address of the best model
class_counts.png    data exploration chart
samples.png         sample eye images
```

---

## 🚀 Getting Started

Follow these steps to run NeendAlert on your computer.

### 1️⃣ Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2️⃣ Open the Project Folder

```bash
cd NeendAlert
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Download the Dataset

```bash
python load.py
```

### 5️⃣ Prepare the Data

```bash
python prepare_data.py
```

This splits the people into training, validation and test sets and saves `data/splits.csv`, `class_counts.png` and `samples.png`.

### 6️⃣ Train the Model

```bash
python train.py
```

This runs the Optuna trials and logs every run in MLflow. It can take about 40 minutes on a laptop CPU.

### 7️⃣ Evaluate the Best Model

```bash
python evaluate.py
```

This prints the test scores, logs them in MLflow and saves `web/model.onnx`.

### 8️⃣ Predict One Image

```bash
python predict.py "path/to/eye_image.png"
```

### 9️⃣ View the MLflow Runs

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open `http://localhost:5000`, click **Model training**, then **NeendAlert**.

### 🔟 Run the Web Application

```bash
python -m http.server 8000 -d web
```

Open `http://localhost:8000`, click **Start camera** and allow camera access. The page needs an internet connection to load the face detection tools.

### 🌐 Deploy on Vercel

Import the GitHub repository in Vercel and set the **Root Directory** to `web`.

---

## 📊 Model Evaluation

The best model is evaluated once on the test set using:

- **Accuracy:** The fraction of all predictions that are correct.
- **Precision:** Of the eyes predicted as closed, the fraction that really are closed.
- **Recall:** Of the eyes that really are closed, the fraction the model finds.
- **F1-score:** One score that combines precision and recall.
- **Confusion Matrix:** A table of correct and wrong predictions for each class.

The final scores and the confusion matrix are logged in the `final_test` run in MLflow. The loss curve of every trial is saved as `loss_curve.png`, and it shows where overfitting starts.

---

## 🎥 Application

The webcam application works in these steps:

1. MediaPipe finds the face and the corners of each eye.
2. Each eye is cropped, converted to grayscale and resized to 64 × 64.
3. The ONNX model predicts open or closed for each eye.
4. If both eyes stay closed for 2 seconds, an alarm sounds and the page turns red.

The 2-second rule is a demo threshold set in `script.js` (`ALARM_SECONDS`).

---

## ⚠️ Limitations and Disclaimer

- The training images are infrared eye close-ups, while a webcam gives ordinary images, so accuracy can drop.
- Glasses, reflections and poor lighting can cause mistakes.
- The system detects closed eyes, not real sleepiness.

NeendAlert is an educational project and is not a certified safety device. It should not be relied on to prevent accidents.

---

## 👩‍💻 Academic Project

**Project Name:** NeendAlert – Driver Sleep Detection

**Course Project:** Programming for AI, Project 3 (PyTorch + MLflow)

**Domain:** Artificial Intelligence & Deep Learning

**Project Type:** Supervised Deep Learning – Image Classification

---

<p align="center">
  ⭐ <b>NeendAlert</b> — Helping Drivers Stay Awake! 😴🚗
</p>
