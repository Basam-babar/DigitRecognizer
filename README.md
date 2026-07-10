# Handwritten Digit Recognizer

A convolutional neural network trained on the MNIST dataset to recognize handwritten digits, deployed as an interactive web app.

**🔗 Live app:** https://digit-recognizer-basam.streamlit.app/

## Overview

This project compares six machine learning approaches to digit classification and deploys the best-performing model (a CNN, 98.8% validation accuracy) behind a Streamlit web interface.

| Model | Validation Accuracy |
|---|---|
| Logistic Regression | 91.9% |
| Random Forest | 96.3% |
| KNN | 96.5% |
| SVM | 97.3% |
| MLP | 97.5% |
| **CNN (deployed)** | **98.8%** |

## Project Structure

DigitRecognizer/
├── data/
├── models/
├── notebooks/
├── src/
│   └── predict.py
├── app.py
├── requirements.txt
└── README.md

## Running Locally
git clone https://github.com/Basam-babar/DigitRecognizer.git
cd DigitRecognizer
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py

## Tech Stack

Python, TensorFlow/Keras, scikit-learn, Streamlit