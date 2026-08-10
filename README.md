# 🧠 MedVision MRI - Patient-Centric MRI Scan & Diagnostic Insights

MedVision MRI is an advanced, medical-grade MRI scan analysis platform designed specifically for patients, family members, and non-medical users. It bridges the gap between complex radiological data (*"T2 hyperintensity"*, *"sulcal effacement"*, *"L4-L5 disc protrusion"*, *"meniscal tears"*) and clear, compassionate patient understanding.

---

## 🌟 Key Features

1. **🔬 Interactive MRI Visualizer & Anomaly Detector**:
   - Dynamic controls: Brightness (-100 to 100), Contrast (0.5x to 3.0x), and Colormaps (`Grayscale`, `Thermal JET`, `Bone`, `Hot Fire`, `Ocean`).
   - Automated Region-of-Interest (ROI) segmentation & anomaly contour bounding boxes.
   - Real-time intensity metrics & signal spectrum histogram analysis.

2. **📊 Dual Radiological & Patient Diagnostic Report**:
   - **"In Simple Terms" Executive Summary**: Clear, comforting plain-language explanations of scan findings.
   - **Radiological Findings Table**: Anatomical breakdown (Cerebral Cortex, Ventricles, Spinal Discs, Ligaments) with status indicators.
   - **Urgency Meter**: Visual rating badge (`NORMAL`, `INCIDENTAL FINDING`, `CLINICAL FOLLOW-UP ADVISED`, `URGENT EVALUATION RECOMMENDED`).

3. **📖 Medical Jargon Translator & Glossary**:
   - Interactive glossary translating complex medical terms (*hyperintensity*, *effusion*, *herniation*, *mass effect*, *edema*) into plain English.

4. **🧪 Pre-Loaded Clinical Sample MRI Dataset**:
   - Instant access to realistic MRI scans:
     - **Normal Brain MRI** (T2/FLAIR)
     - **Brain Tumor / High-Grade Glioma**
     - **Lumbar Spine Disc Herniation (L4-L5)**
     - **Knee ACL Ligament Tear**
     - **Acute MCA Ischemic Stroke**

5. **💬 "Ask MRI Assistant" AI Chat**:
   - Interactive conversational assistant to answer follow-up questions, explain medical findings, and guide appointment preparation.

6. **📄 Downloadable Patient Summary Report**:
   - One-click `.txt` report export featuring findings, simplified summaries, medical glossary, and tailored questions to ask your physician.

---

## 🛠 Project Architecture

```
MRI_scan/
├── backend/
│   ├── main.py            # FastAPI Web Server & API Routes
│   ├── mri_analyzer.py    # OpenCV Computer Vision & Diagnostic Reasoning Engine
│   └── sample_scans.py    # Synthetic Medical MRI Presets Generator
├── frontend/
│   └── streamlit_app.py   # Streamlit UI with Modern Medical Dark Glassmorphism Theme
└── requirements.txt       # Python Dependencies
```

---

## 🚀 Quick Start Guide

### 1. Activate Virtual Environment & Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start FastAPI Backend Server
```bash
uvicorn backend.main:app --reload --port 8000
```
Backend API will be available at `http://127.0.0.1:8000`.

### 3. Launch Streamlit Frontend Application
In a separate terminal window:
```bash
streamlit run frontend/streamlit_app.py
```
Open `http://localhost:8501` in your browser.

---

## ⚠️ Disclaimer
MedVision MRI is intended for patient education, visual exploration, and physician consultation preparation only. It does not provide a formal clinical diagnosis and should not replace evaluation by a qualified medical professional.
