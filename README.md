# SmartLivestock

### An Intelligent Multi-Species Disease Prediction and Health Management Platform

## 1. Project Overview

SmartLivestock is an academic livestock disease prediction and health management platform developed using Machine Learning and Deep Learning.

The project aims to support disease identification through two approaches:

- Image-Based Disease Prediction using Convolutional Neural Networks (CNN).
- Symptom-Based Disease Prediction using Machine Learning algorithms.

The platform aims to support multiple livestock species, including cows, buffaloes, goats, sheep, chickens and pigs.

## 2. Current Implementation

The initial cattle image classification model supports three categories:

- Healthy
- Lumpy Skin Disease
- Foot-and-Mouth Disease

The model uses MobileNetV2 transfer learning.

**Current test accuracy: 88.30%**

This result is based on a held-out test dataset and does not represent clinical validation.

## 3. Technologies Used

- Python
- TensorFlow and Keras
- Scikit-learn
- Streamlit
- NumPy
- Pandas
- Pillow
- Matplotlib

## 4. Project Structure

```text
SmartLivestock/
|
|-- application/
|   |-- image_prediction.py
|
|-- datasets/
|
|-- models/
|   |-- image_model/
|       |-- smartlivestock_best.keras
|
|-- outputs/
|   |-- class_names.json
|   |-- training_accuracy.png
|   |-- image_quality_report.csv
|
|-- preprocessing/
|   |-- image/
|   |-- analyze_disease_distribution.py
|   |-- inspect_main_dataset.py
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## 5. Dataset

The initial cattle image dataset was obtained from Kaggle.

**Dataset source:**

https://www.kaggle.com/datasets/devang03mgr/cattle-diseases-datasets

Dataset files are excluded from this repository because of their size. Users should refer to the original dataset source and its licence before downloading or using the data.

## 6. Running the Application

### Step 1: Clone the Repository

```bash
git clone https://github.com/kasyapchandran35-eng/SmartLivestock-mca.git
```

### Step 2: Open the Project Folder

```bash
cd SmartLivestock-mca
```

### Step 3: Install the Required Packages

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run application/image_prediction.py
```

The application will open in your default web browser.

## 7. Project Objectives

- Develop an intelligent livestock disease prediction platform.
- Implement image-based disease classification using