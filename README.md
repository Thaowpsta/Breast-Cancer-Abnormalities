# Multi-Class Classification of Breast Cancer Abnormalities Using Ensemble Deep CNN

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)
![Accuracy](https://img.shields.io/badge/Accuracy-98.52%25-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

An end-to-end Deep Learning pipeline and interactive Desktop Application for multi-class classification of breast cancer abnormalities (**Benign**, **Malignant**, and **Normal**) using a Deep Convolutional Neural Network (CNN) Ensemble architecture. 

---

## 📌 Overview

Early detection of breast cancer abnormalities significantly improves patient survival rates. This project implements a high-performance computer vision model capable of categorizing medical breast images into three diagnostic categories:
- **Benign**: Non-cancerous tissue or lesions.
- **Malignant**: Cancerous tumors requiring immediate medical intervention.
- **Normal**: Healthy breast tissue without detectable abnormalities.

By applying **OpenCV-based image preprocessing**, **real-time data augmentation**, and an **Ensemble of Deep CNNs**, the system achieves an outstanding **98.52% classification accuracy** and a **macro F1-score of 0.9855**.

---

## ✨ Key Features

- 📸 **Advanced Image Preprocessing**: BGR color scale conversion, image resizing, and pixel normalization.
- 🔄 **CNN Data Augmentation**: Real-time augmentation including rotation, shifting, shearing, zooming, and horizontal flipping to prevent overfitting and improve generalization.
- 🧬 **Ensemble CNN Learning**: Combines predictions from multiple independently trained Deep CNN models via soft-voting (probability averaging) for maximum accuracy and robustness.
- 📊 **Comprehensive Model Evaluation**: Includes evaluation metrics such as Accuracy, Precision, Recall, Macro F1-Score, Confusion Matrix, and ROC/AUC curves.
- 🖥️ **Interactive Tkinter Desktop GUI**: A user-friendly desktop application built with Python Tkinter and PIL, enabling clinicians or researchers to upload image files (`.jpg`, `.png`, `.jpeg`), display thumbnails, and receive instant diagnostic predictions.

---

## 🏗️ Model Architecture & Training Strategy

### CNN Model Architecture
Each individual model in the ensemble consists of the following sequential layers:

| Layer (Type) | Output Shape / Filter Specs | Activation | Regularization |
| :--- | :--- | :--- | :--- |
| **Conv2D** | 32 filters, (3, 3) kernel | ReLU | — |
| **MaxPooling2D** | Pool size (2, 2) | — | — |
| **Conv2D** | 64 filters, (3, 3) kernel | ReLU | — |
| **MaxPooling2D** | Pool size (2, 2) | — | — |
| **Conv2D** | 96 filters, (3, 3) kernel | ReLU | — |
| **MaxPooling2D** | Pool size (2, 2) | — | — |
| **Flatten** | 1D Feature Vector | — | — |
| **Dense (FC)** | 128 units | ReLU | Dropout (0.3) |
| **Dense (FC)** | 64 units | ReLU | Dropout (0.3) |
| **Dense (Output)**| 3 units (Classes) | Softmax | — |

### Training Parameters
- **Optimizer**: Adam (`learning_rate = 0.0001`)
- **Loss Function**: Sparse Categorical Crossentropy / Categorical Crossentropy
- **Batch Size**: 32
- **Epochs**: 150
- **Ensemble Count**: 3 CNN Models
- **Data Splitting**: Stratified 60% Train, 20% Validation, 20% Test split

---

## 📈 Performance & Results

The ensemble model demonstrated exceptional reliability across all evaluation metrics:

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **98.52%** |
| **Macro F1-Score** | **0.9855** |
| **Macro Precision** | **0.9854** |
| **Macro Recall** | **0.9857** |
| **Average Test Loss** | **0.0904** |

### Confusion Matrix

```
                Predicted Benign   Predicted Malignant   Predicted Normal
Actual Benign         347                 9                    1
Actual Malignant        5               332                    0
Actual Normal           0                 0                  319
```

---

## 📁 Project Directory Structure

```text
Breast-Cancer-Abnormalities/
├── final.ipynb                         # Jupyter Notebook with full pipeline (Preprocessing, Ensemble Training, Metrics, GUI)
├── model.h5                             # Saved trained Keras model
├── Documentation.pdf                    # Detailed project technical documentation
├── Presentation on the selected paper .pptx # Project presentation slides
└── README.md                            # Project overview & usage guide
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- Recommended environment: Anaconda or Virtualenv

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/Breast-Cancer-Abnormalities.git
cd Breast-Cancer-Abnormalities
```

### 2. Install Dependencies
```bash
pip install tensorflow keras opencv-python scikit-learn matplotlib seaborn pandas pillow
```

*Note: Tkinter comes pre-installed with standard Python distributions on Windows/macOS. For Linux users:*
```bash
sudo apt-get install python3-tk
```

---

## 🚀 Usage

### 1. Running the Jupyter Notebook
To inspect the code, re-train the ensemble models, or view generated charts (Training Loss/Accuracy, Confusion Matrix, ROC-AUC):

```bash
jupyter notebook final.ipynb
```

### 2. Running the Tkinter GUI Application
Execute the GUI section within `final.ipynb` or run the GUI script to open the Desktop GUI:
1. Click **"Upload Images"**.
2. Select one or multiple breast mammogram/ultrasound images (`.jpg`, `.png`, `.jpeg`).
3. View the rendered image thumbnails along with instant predicted diagnostic labels (**benign**, **malignant**, or **normal**).

---

## 🔬 Experimental Workflow

1. **Preprocessing**: Images are loaded in BGR scale using OpenCV, resized to uniform target dimensions, and normalized (`[0, 1]` scale).
2. **Data Augmentation**: `ImageDataGenerator` applies random rotations ($10^\circ$), height/width shifts ($10\%$), shear transformation ($10\%$), zoom ($10\%$), and horizontal flips.
3. **Ensemble Aggregation**: During inference, test samples pass through all 3 trained models. Output class probabilities are averaged to compute final class predictions.

---

## 📜 License & Acknowledgments

This project is open-source under the [MIT License](LICENSE). 

Special thanks to the medical imaging research community for making open datasets accessible for deep learning applications in healthcare.
