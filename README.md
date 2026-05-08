# NeuroTwin-PD

### Explainable Multi-Modal Digital Twin System for Parkinson’s Disease Progression Forecasting Using Cross-Sensor Deep Learning

---

## Overview

NeuroTwin-PD is an AI-powered healthcare analytics system designed to forecast Parkinson’s disease progression using multiple patient data modalities. The framework combines voice recordings, gait sensor signals, handwriting spiral images, and clinical data to create a patient-specific digital twin capable of predicting disease severity and future progression.

The project integrates deep learning, explainable AI, and real-time clinical analytics into a unified diagnostic and forecasting pipeline.

---

## Key Features

* Multi-modal Parkinson’s disease analysis
* Voice biomarker extraction
* Gait sequence temporal modeling
* Handwriting tremor analysis
* Clinical data integration
* Disease severity prediction
* Future progression forecasting
* Explainable AI using SHAP
* Interactive healthcare dashboard
* Real-time patient analytics

---

## Problem Statement

Traditional Parkinson’s disease diagnosis and monitoring methods often rely on isolated clinical observations and lack continuous progression forecasting. Existing systems typically fail to integrate heterogeneous patient modalities effectively.

NeuroTwin-PD addresses this limitation by building a unified explainable digital twin framework that:

* Combines multiple medical data sources
* Learns disease progression patterns
* Forecasts future severity
* Supports interpretable clinical decision-making

---

## System Architecture

The framework processes four major modalities:

### 1. Voice Analysis

* Voice recordings converted into spectrogram representations
* CNN models extract speech biomarkers
* Features analyzed:

  * Jitter
  * Shimmer
  * HNR
  * PPE
  * DFA

### 2. Gait Analysis

* Wearable sensor gait sequences analyzed using LSTM networks
* Temporal dependencies captured for movement analysis
* Features analyzed:

  * Tremor amplitude
  * Walking stability
  * Center drift
  * Movement smoothness

### 3. Handwriting Analysis

* Spiral handwriting images processed using CNN models
* Detects fine motor impairment and tremor severity
* OpenCV preprocessing includes:

  * Grayscale conversion
  * Thresholding
  * Noise reduction
  * Contour extraction

### 4. Clinical Data Analysis

* Patient metadata integrated into the prediction pipeline
* Includes:

  * Age
  * Gender
  * Disease duration
  * Medication status
  * Motor UPDRS score

---

## Deep Learning Pipeline

### CNN Models

Used for:

* Voice spectrogram feature extraction
* Handwriting image analysis

### LSTM Networks

Used for:

* Sequential gait pattern learning
* Temporal progression modeling

### Fusion Network

Outputs from all modalities are fused into a dense neural network that:

* Learns cross-modal relationships
* Generates patient digital twin representation
* Predicts disease progression trajectory

---

## Explainable AI

The framework integrates SHAP (SHapley Additive exPlanations) to improve model interpretability.

SHAP helps:

* Explain model predictions
* Identify dominant disease biomarkers
* Visualize feature importance
* Support clinician trust and transparency

---

## Forecasting Outputs

The system predicts:

* Motor UPDRS score
* Total UPDRS score
* Disease severity class
* Progression risk level
* Future progression trends
* Forecast scores for:

  * 3 months
  * 6 months
  * 12 months

---

## Tech Stack

### Programming Languages

* Python

### Frameworks & Libraries

* TensorFlow
* Keras
* OpenCV
* NumPy
* Pandas
* Scikit-learn
* Matplotlib
* SHAP
* Flask

### Deep Learning Models

* CNN
* LSTM
* Dense Neural Networks

### Deployment

* Flask Web Application
* Interactive Dashboard

---

## Folder Structure

```bash
NeuroTwin-PD/
│
├── app.py
├── requirements.txt
├── models/
├── preprocessing/
├── training/
├── explainability/
├── recommendation/
├── routes/
├── templates/
├── static/
├── utils/
└── uploads/
```

## Workflow

1. Data collection from multiple modalities
2. Preprocessing and normalization
3. Feature extraction using CNN/LSTM
4. Cross-modal feature fusion
5. Disease severity prediction
6. Forecast generation
7. Explainability visualization
8. Real-time dashboard analytics

---

## Research Contribution

NeuroTwin-PD contributes to:

* Explainable healthcare AI
* Multi-modal disease forecasting
* Digital twin healthcare systems
* Personalized neurological monitoring
* AI-assisted clinical decision support

---

## Future Enhancements

* Real-time wearable sensor integration
* Cloud deployment
* Federated healthcare learning
* Advanced transformer-based fusion models
* Continuous patient monitoring
* Clinical hospital integration

---

## Results

* Robust multi-modal disease modeling
* Accurate progression forecasting
* Explainable AI-supported predictions
* Improved interpretability for clinicians
* Real-time healthcare analytics support

---

## Authors

* Riti Matangi
* Royce Mark
* Mukesh

Department of Data Science and Business Systems
SRM Institute of Science and Technology
Chennai, India

---

## Conference Publication

Paper Title:

**“NeuroTwin-PD: An Explainable Multi-Modal Digital Twin System for Parkinson’s Disease Trajectory Forecasting Using Cross-Sensor Deep Learning”**

Accepted for presentation and publication at an international conference.

---

## License

This project is developed for academic and research purposes.
