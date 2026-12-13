# 🌿 Zar3y — Crop Disease Detection & Explainable Diagnosis

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20%7C%20TFLite-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Demo](https://img.shields.io/badge/🎥%20Demo%20Video-Google%20Drive-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1TIgPDJ4Y9W9dAEayYNU9Xcf7ihdyGp1J/view?usp=sharing)

> **An end-to-end mobile-ready crop disease detection system built with MobileNetV3-Small, TFLite quantization, Grad-CAM explainability, FastAPI, and Streamlit.**

🎥 **Watch the Demo Video:** [Zar3y Demo (Google Drive)](https://drive.google.com/file/d/1TIgPDJ4Y9W9dAEayYNU9Xcf7ihdyGp1J/view?usp=sharing)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Dataset & Target Classes](#-dataset--target-classes)
- [Model Training & Pipeline](#-model-training--pipeline)
- [Evaluation Results](#-evaluation-results)
- [Explainability & OOD Analysis](#-explainability--ood-analysis)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [API Overview](#-api-overview)
- [Quantization & Runtime Notes](#-quantization--runtime-notes)

---

## 📌 Overview

**Zar3y** detects plant leaf diseases from smartphone photos across **10 crop/disease classes** (Corn, Bell Pepper, Potato, and Tomato) from the PlantVillage dataset. Beyond returning a predicted label and confidence tier, Zar3y provides **plain-language symptom descriptions**, **recommended next-step actions**, and **Grad-CAM visual explanations** alongside an honest **out-of-distribution (OOD)** field-photo benchmark.

---

## ✨ Features

- **Instant Leaf Diagnosis**: Upload a leaf image or capture one live via webcam/mobile camera in the Streamlit UI (`app.py`).
- **Confidence Tiering**: Categorizes predictions into High (`≥ 80%`), Medium (`60–79%`), and Low (`< 60%`) confidence badges.
- **Actionable Agronomic Guidance**: Returns tailored symptoms and treatment recommendations for each of the 10 classes (`backend/main.py`).
- **Lightweight Edge Model**: Two-phase transfer-learned `MobileNetV3Small` exported to Keras (`.keras` / `.h5`) and TFLite (`models/model_dynamic.tflite`).
- **Visual Explainability**: Grad-CAM heatmaps (`src/grad_cam.py`) highlighting the infected leaf regions driving model predictions, plus failure-case visual audits on real field photos.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    User["User<br/>(Upload / Camera)"] --> UI["Streamlit Frontend<br/>(app.py :8501)"]
    UI -->|POST /predict<br/>multipart image| API["FastAPI Backend<br/>(backend/main.py :8000)"]
    API --> Inf["Inference Engine<br/>(src/inference.py)"]
    Inf --> Model["TFLite / Keras Model<br/>(MobileNetV3Small 224×224)"]
    API --> Guide["DISEASE_INFO Lookup<br/>(Symptoms + Action)"]
    API -->|JSON: class, confidence,<br/>description, action| UI
```

---

## 🌱 Dataset & Target Classes

- **Source**: Kaggle PlantVillage subset filtered to **10 locked classes** (`11,271` total images).
- **Splitting**: Stratified `70% / 15% / 15%` split with seed `42` (`data/splits/`).
- **Imbalance Handling**: `Potato___healthy` contains only `106` training images (`< 500`), so **class-weighted loss** (`data/splits/class_weights.json`) is applied during training.

| Class ID | Class Label | Train | Val | Test | Total |
|---:|---|---:|---:|---:|---:|
| 0 | `Corn_(maize)___Common_rust_` | 834 | 179 | 179 | 1,192 |
| 1 | `Pepper,_bell___Bacterial_spot` | 698 | 149 | 150 | 997 |
| 2 | `Pepper,_bell___healthy` | 1,035 | 222 | 221 | 1,478 |
| 3 | `Potato___Early_blight` | 700 | 150 | 150 | 1,000 |
| 4 | `Potato___Late_blight` | 700 | 150 | 150 | 1,000 |
| 5 | `Potato___healthy` | 106 | 23 | 23 | 152 |
| 6 | `Tomato___Early_blight` | 700 | 150 | 150 | 1,000 |
| 7 | `Tomato___Late_blight` | 1,336 | 286 | 287 | 1,909 |
| 8 | `Tomato___Leaf_Mold` | 666 | 143 | 143 | 952 |
| 9 | `Tomato___healthy` | 1,114 | 239 | 238 | 1,591 |

---

## 🧠 Model Training & Pipeline

Defined in `src/train.py` using **MobileNetV3-Small** (ImageNet pretrained, `224×224×3` RGB input) followed by `GlobalAveragePooling2D`, `Dropout(0.2)`, and a 10-class `Softmax` head:

- **Phase 1 — Feature Extraction**: Frozen backbone · `10` epochs · `Adam(lr=1e-3)` · batch size `32`
- **Phase 2 — Fine-Tuning**: Unfreeze last `30` layers · `10` epochs · `Adam(lr=1e-4)` · Early stopping (`patience=3`)

---

## 📊 Evaluation Results

### Held-Out Test Split (`n = 1,691` samples, `outputs/eval_report.json`)

| Overall Metric | Score |
|---|---:|
| **Accuracy** | **95.92%** |
| **Macro F1** | **95.00%** |
| **Macro Precision** | **94.52%** |
| **Macro Recall** | **96.03%** |

<details>
<summary><strong>Per-Class Test Metrics (Click to expand)</strong></summary>

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Corn — Common Rust | 1.000 | 1.000 | 1.000 | 179 |
| Pepper — Bacterial Spot | 0.962 | 1.000 | 0.980 | 150 |
| Pepper — Healthy | 0.991 | 0.982 | 0.986 | 221 |
| Potato — Early Blight | 0.987 | 1.000 | 0.993 | 150 |
| Potato — Late Blight | 0.905 | 0.953 | 0.929 | 150 |
| Potato — Healthy | 0.793 | 1.000 | 0.885 | 23 |
| Tomato — Early Blight | 0.974 | 0.760 | 0.854 | 150 |
| Tomato — Late Blight | 0.948 | 0.944 | 0.946 | 287 |
| Tomato — Leaf Mold | 0.933 | 0.972 | 0.952 | 143 |
| Tomato — Healthy | 0.959 | 0.992 | 0.975 | 238 |

</details>

| Training Curves | Confusion Matrix |
| :---: | :---: |
| ![Training Curves](outputs/training_curves.png) | ![Confusion Matrix](outputs/confusion_matrix.png) |

---

## 🔬 Explainability & OOD Analysis

- **Out-of-Distribution (OOD) Field-Photo Benchmark (`outputs/ood_report.json`)**:
  Evaluated on **40 real-world field photos** (`data/field_photos/`), achieving **21/40 correct (`52.5%` top-1 accuracy)**. This gap is intentionally reported to highlight the domain shift between controlled PlantVillage lab backgrounds and cluttered real-world field photos.
- **Grad-CAM & Failure Analysis**:
  Per-class Grad-CAM visualizations are saved under `outputs/grad_cam_examples/`, and misclassified field-photo case studies are documented in `outputs/failure_cases/`.

---

## 📂 Project Structure

```text
Zar3y/
├── app.py                      # Streamlit frontend UI (Upload & Camera tabs)
├── backend/
│   └── main.py                 # FastAPI service (/health, /predict + DISEASE_INFO)
├── src/
│   ├── data_prep.py            # Stratified 70/15/15 split & class weights calculation
│   ├── train.py                # 2-phase MobileNetV3Small transfer learning
│   ├── evaluate.py             # Test split evaluation & confusion matrix generation
│   ├── grad_cam.py             # Grad-CAM heatmaps & OOD failure-case visualization
│   ├── inference.py            # TFLite inference module
│   └── quantize_tflite.py      # INT8 TFLite quantization script
├── notebooks/                  # Training, evaluation & OOD Grad-CAM notebooks
├── models/                     # Trained weights (.keras, .h5, .tflite) & label2id.json
├── outputs/                    # Reports (eval_report.json, ood_report.json) & plots
├── data/                       # plant_village/, field_photos/ & CSV splits
└── requirements.txt
```

---

## ⚙️ Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/ayasabry36/Zar3y.git
cd Zar3y
```

### 2. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install fastapi uvicorn streamlit pillow requests python-multipart
```

### 3. Run the Demo
**Terminal 1 — Start FastAPI Backend:**
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Start Streamlit Frontend:**
```bash
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```
Open **`http://127.0.0.1:8501`** in your browser.

### 4. Training, Evaluation & Explainability (Optional)
```bash
python src/data_prep.py
python src/train.py --data_dir data/plant_village --splits_dir data/splits
python src/evaluate.py
python src/grad_cam.py
```

---

## 🌐 API Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check (`{"status": "ok"}`) |
| `POST` | `/predict` | Accepts an image file (`multipart/form-data`) and returns `class`, `confidence` (%), `description`, and `action` |

---

## 📦 Quantization & Runtime Notes

- The repository includes `models/model_dynamic.tflite` alongside `models/best_model.keras` and `models/best_model.h5`.
- On some **Windows + Python 3.12** TensorFlow/TFLite runtimes, `model_dynamic.tflite` may raise a `FULLY_CONNECTED version 12` opcode error. If you encounter this locally, use **Python 3.10 or 3.11** (matching `src/quantize_tflite.py`) or load `models/best_model.keras` for inference and Grad-CAM.
