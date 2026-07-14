# 🍽️ NutriVision AI

<div align="center">

## Smart Food Recognition & Nutrition Analysis using Artificial Intelligence

**An AI-powered food recognition system that identifies food from an image and estimates its nutritional values using Deep Learning.**

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b?logo=streamlit)
![SQLite](https://img.shields.io/badge/SQLite-Database-blue?logo=sqlite)
![Status](https://img.shields.io/badge/Status-Completed-success)

</div>

---

#  Project Overview

NutriVision AI is an Artificial Intelligence based food recognition system developed as an academic project.

The application allows users to upload a food image, after which an EfficientNet V2-S deep learning model predicts the food item and estimates its nutritional information such as calories, protein, carbohydrates, and fat.

The project demonstrates the practical application of Computer Vision, Deep Learning, and Python Web Development in the healthcare and nutrition domain.

---

#  Features

- AI-based Food Recognition
- EfficientNet V2-S Deep Learning Model
- Nutrition Information
- Confidence Score
- Top-5 Predictions
- Macronutrient Breakdown
- Modern Streamlit Dashboard
- Modular Project Architecture
- SQLite Integration (In Progress)

---

# 🖥 Dashboard Screenshots

## Dashboard

![Dashboard](assets/Dashboard1.png)

---

## Nutrition Analysis

![Nutrition](assets/Dashboard2.png)

---

## Top-5 Predictions

![Top 5 Predictions](assets/Dashboard3.png)

---

## Additional Dashboard View

![Dashboard](assets/Dashboard4.png)

---

## Sidebar Layout

![Sidebar](assets/Dashboard5.png)

---

## Nutrition Dataset

![Nutrition CSV](assets/nutrition.png)

---

#  AI Model

| Property | Value |
|----------|-------|
| Model | EfficientNet V2-S |
| Framework | PyTorch |
| Image Size | 224 × 224 |
| Optimizer | AdamW |
| Loss Function | CrossEntropyLoss |
| Mixed Precision | Enabled |
| Scheduler | ReduceLROnPlateau |
| Early Stopping | Yes |

---

#  Model Performance

| Metric | Value |
|--------|------:|
| Test Accuracy | **91.78%** |
| Precision | **0.9179** |
| Recall | **0.9178** |
| F1 Score | **0.9177** |

---

# Supported Food Classes

The model has been trained on 20 food categories selected from the Food-101 dataset.

- Apple Pie
- Caesar Salad
- Cheesecake
- Chicken Curry
- Club Sandwich
- Donuts
- Fish and Chips
- French Fries
- Fried Rice
- Garlic Bread
- Grilled Cheese Sandwich
- Hamburger
- Hot Dog
- Ice Cream
- Omelette
- Pancakes
- Pizza
- Ramen
- Spaghetti Bolognese
- Steak

---

# Nutrition Information

For every prediction the application provides:

- Calories
- Protein
- Carbohydrates
- Fat
- Serving Size
- Confidence Level
- Prediction Status

---

#  Project Structure

```text
NutriVisionAI/
│
├── assets/
├── database/
├── dataset/
├── frontend/
│   ├── components/
│   ├── database/
│   ├── pages/
│   ├── services/
│   ├── styles/
│   └── utils/
│
├── models/
├── nutrition/
├── sample_images/
├── tests/
│
├── app.py
├── requirements.txt
└── README.md
```

---

#  Technologies Used

### Programming Language

- Python

### Deep Learning

- PyTorch
- TorchVision

### Web Framework

- Streamlit

### Database

- SQLite

### Data Processing

- NumPy
- Pandas

### Image Processing

- Pillow
- OpenCV

---

#  Installation

Clone the repository

```bash
git clone https://github.com/Aditya-bhagat/NutriVisionAI.git
```

Move into the project folder

```bash
cd NutriVisionAI
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

# ⚠ Model Weights

The trained model weights (`best_model.pth` and `last_model.pth`) are **not included** in this repository because they exceed GitHub's maximum file size limit.

To run the project locally, place the trained model inside:

```text
models/checkpoints/
```

---

#  Future Enhancements

- Meal History using SQLite
- Daily Nutrition Dashboard
- Weekly Analytics
- Water Intake Tracker
- BMI Calculator
- PDF Nutrition Report
- Larger Food Dataset
- Cloud Deployment

---

#  Author

**Aditya Bhagat**

Bachelor of Technology (CSE – Data Science)

SSTC, Bhilai

Academic AI Project (2026)

---

#  License

This project has been developed for educational and academic purposes.

---

<div align="center">

### ⭐ If you like this project, consider giving it a star!

**NutriVision AI © 2026**

</div>