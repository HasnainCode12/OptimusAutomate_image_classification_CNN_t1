# 🧠 Neural Vision AI - CNN Image Classifier

A modern, production-style web application for image classification using Convolutional Neural Networks (CNN). Built with **TensorFlow/Keras** for the deep learning backend and **Streamlit** for a sleek, interactive frontend.

## ✨ Features

- **Robust CNN Architecture:** 3-block Convolutional Neural Network with Batch Normalization.
- **Advanced Regularization:** On-the-fly Data Augmentation, Spatial Dropout, Early Stopping, and Learning Rate Scheduling.
- **Interactive Dashboard:** Beautiful, real-time visualizations for Accuracy, Loss, Confusion Matrix, and Classification Reports.
- **Live Inference:** Upload any image and watch the AI classify it in real-time with probability distributions.
- **Modern UI:** Dark-mode, gradient-rich interface built with custom CSS.

## 📦 Dataset

The model is trained on the **CIFAR-10** dataset, which consists of 60,000 32x32 color images distributed across 10 classes:
*Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck.*

## 🛠️ Installation & Setup

1. **Navigate to the project folder**:
   Open your terminal or command prompt in the `cnn-image-classifier` directory.

2. **Create a virtual environment** (Recommended):
   ```bash
   python -m venv venv