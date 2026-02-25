# 🦷 YOLO Dental Caries Detection

##  Overview

This project demonstrates an AI-based approach for detecting dental caries in dental radiographs using the YOLOv8 object detection model (Transfer Learning). It highlights lesion localization with confidence scores and provides easy-to-understand explanations (Google Gemini (via SDK and client API)). The system is deployed as an interactive web application using Streamlit.

⚠️ Disclaimer: This project is for educational purposes only and not intended for clinical diagnosis.

---

##  Features

- Detects dental caries in radiographs using YOLOv8

- Bounding box visualization with confidence scores

- AI-generated explanations using Gemini

- Streamlit web app for real-time inference

- Ground truth vs prediction comparison

---

##  Tech Stack

Object Detection: Ultralytics YOLOv8 (YOLOv8s)

Generative AI: Google DeepMind Gemini API

Deployment: Streamlit

Libraries: OpenCV, Matplotlib, NumPy, Python

---

##  Project Structure

dc_data/
 ├── train/
 │   ├── images/
 │   └── labels/
 ├── valid/
 ├── test/
 └── data.yaml

runs/
 └── dental_caries_yolo/
     └── weights/
         └── best.pt

app.py
requirements.txt
README.md

## Dataset

Dental radiograph dataset with YOLO-format annotations

Contains labeled caries regions with bounding boxes

Used for training, validation, and testing

## ⚙️ Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/nikithasreek/Dental-Caries-Detection-System.git
cd Dental-Caries-Detection-System
```

### 2️⃣ Create Virtual Environment

```cmd
python -m venv venv311
```

### 3️⃣ Activate Environment

**Windows**

```cmd
venv311\Scripts\activate
```

**Mac/Linux**

```bash
source venv311/bin/activate
```

### 4️⃣ Install Requirements

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Run Detection

```bash
python src/detect.py
```

### Run Streamlit App

```bash
streamlit run yolo_dc_deploy.py
```

## 📊 Sample Output

* Bounding boxes around caries
* Confidence score
* AI explanation of dental condition

---

## 🎯 Future Improvements

Expand dataset size to improve model generalization and detection accuracy.

Use higher-resolution images to enhance feature learning and localization of small lesions.

Apply data augmentation techniques (rotation, flipping, brightness adjustment) to increase dataset diversity and reduce overfitting.

Perform GPU-based training with larger YOLO variants, optimized image sizes, batch sizes, and worker settings (e.g., using Google Colab) to improve performance and training efficiency.

Address class imbalance using resampling, weighted loss, or targeted augmentation to improve caries detection recall.

Add severity classification to categorize caries into mild, moderate, and severe stages for enhanced clinical relevance.

Enhance deployment by hosting the Streamlit web application on cloud platforms for broader accessibility.

Implement Retrieval-Augmented Generation (RAG) to provide evidence-based explanations using trusted dental knowledge sources.

---

## 👩‍💻 Author

**Nikitha Sree**
AI & ML Enthusiast

## ⭐ If you like this project

Give it a star on GitHub!
