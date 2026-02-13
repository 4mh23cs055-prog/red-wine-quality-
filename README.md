---
title: Red Wine Quality Predictor
emoji: 🍷
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
---

# 🍷 Red Wine Quality Predictor

An end-to-end machine learning application that predicts the quality of red wine based on physicochemical tests. This model was built using the **Wine Quality Dataset** and deployed via Hugging Face Spaces.

## 🚀 Live Demo
You can interact with the model directly to see how different chemical compositions affect the perceived quality (scored between 3 and 8).

## 📊 Model Information
- **Algorithm:** Random Forest Regressor
- **Features:** 11 physicochemical properties (Fixed Acidity, Volatile Acidity, Citric Acid, Alcohol, etc.)
- **Performance:**
  - **Mean Absolute Error (MAE):** 0.42
  - **R-squared:** 0.54

## 🛠️ Project Structure
- `app.py`: Gradio web interface for deployment.
- `train.py`: Training pipeline and model generation.
- `predict.py`: CLI tool for individual predictions.
- `wine_quality_analysis.ipynb`: Detailed Exploratory Data Analysis (EDA).
- `artifacts/`: Saved model, scaler, and performance visualizations.

## 📦 Installation
If you wish to run this locally:
```bash
pip install -r requirements.txt
python app.py
```

## 📝 License
This project is for educational purposes using the UCI Machine Learning Repository wine quality dataset.
