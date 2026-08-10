import streamlit as st
import requests
import base64
import io
from PIL import Image
import numpy as np
import json

# Page Configuration
st.set_page_config(
    page_title="MedVision MRI - Patient Scan & Diagnostic Insights",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BACKEND_URL = "http://127.0.0.1:8000"

# Inject Custom Modern Medical Dark Theme CSS
st.markdown("""
<style>
    /* Global Page Styling */
    .stApp {
        background: linear-gradient(135deg, #0b132b 0%, #1c2541 50%, #0b132b 100%);
        color: #f8fafc;
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }

    /* Headings & Text */
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    p, span, label {
        color: #cbd5e1 !important;
    }

    /* Cards & Glassmorphism Containers */
    .med-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(12px);
    }
    .med-card-highlight {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.15) 0%, rgba(15, 23, 42, 0.8) 100%);
        border: 1px solid rgba(14, 165, 233, 0.4);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
    }

    /* Urgency Badges */
    .badge-green {
        background-color: rgba(16, 185, 129, 0.2);
        color: #10b981 !important;
        border: 1px solid #10b981;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 16px;
        display: inline-block;
    }
    .badge-orange {
        background-color: rgba(245, 158, 11, 0.2);
        color: #f59e0b !important;
        border: 1px solid #f59e0b;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 16px;
        display: inline-block;
    }
    .badge-red {
        background-color: rgba(239, 68, 68, 0.2);
        color: #ef4444 !important;
        border: 1px solid #ef4444;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 16px;
        display: inline-block;
    }

    /* Interactive Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        color: #ffffff !important;
        border: none;
        border-radius: 10px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.3);
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #0369a1 0%, #075985 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(2, 132, 199, 0.4);
    }

    /* Input elements */
    .stSelectbox>div>div, .stTextInput>div>div>input {
        background-color: #1e293b !important;
        color: #ffffff !important;
        border: 1px solid #334155 !important;
        border-radius: 8px;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.6);
        padding: 8px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94a3b8 !important;
        font-weight: 600;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0284c7 !important;
        color: #ffffff !important;
    }

    /* Disclaimer box */
    .disclaimer-box {
        background-color: rgba(245, 158, 11, 0.1);
        border-left: 4px solid #f59e0b;
        padding: 14px 20px;
        border-radius: 8px;
        margin-bottom: 24px;
    }

    /* Metric pill */
    .metric-pill {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 14px;
        border-radius: 12px;
        text-align: center;
    }
    .metric-value {
        font-size: 24px;
        font-weight: 700;
        color: #38bdf8 !important;
    }
    .metric-label {
        font-size: 13px;
        color: #94a3b8 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions for Backend Communication
@st.cache_data(show_spinner=False)
def fetch_samples():
    try:
        res = requests.get(f"{BACKEND_URL}/api/samples", timeout=5)
        if res.status_code == 200:
            return res.json().get("samples", [])
    except Exception:
        pass
    return []

def run_analysis(image_b64=None, sample_id=None, region="Brain", sequence="T2"):
    payload = {
        "image_b64": image_b64,
        "sample_id": sample_id,
        "region": region,
        "sequence": sequence
    }
    try:
        res = requests.post(f"{BACKEND_URL}/api/analyze", json=payload, timeout=8)
        if res.status_code == 200:
            return res.json()
    except Exception as e:
        st.error(f"⚠️ Error contacting analysis engine: {e}")
    return None

def run_visualization(image_b64=None, sample_id=None, contrast=1.0, brightness=0, colormap="grayscale", show_roi=True):
    payload = {
        "image_b64": image_b64,
        "sample_id": sample_id,
        "contrast": contrast,
        "brightness": brightness,
        "colormap": colormap,
        "show_roi": show_roi
    }
    try:
        res = requests.post(f"{BACKEND_URL}/api/visualize", json=payload, timeout=8)
        if res.status_code == 200:
            return res.json()
    except Exception as e:
        st.error(f"⚠️ Error generating visualizer output: {e}")
    return None

def send_chat_message(message, report_context=None, api_key=None):
    payload = {
        "message": message,
        "report_context": report_context,
        "openai_api_key": api_key
    }
    try:
        res = requests.post(f"{BACKEND_URL}/api/chat", json=payload, timeout=10)
        if res.status_code == 200:
            return res.json().get("reply", "")
    except Exception as e:
        st.error(f"⚠️ Chat assistant error: {e}")
    return "I'm having trouble connecting to the medical chat service right now."


# Session State Initialization
if "current_image_b64" not in st.session_state:
    st.session_state.current_image_b64 = None
if "current_sample_id" not in st.session_state:
    st.session_state.current_sample_id = "brain_tumor" # Default demo sample
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": "Hello! I'm your MedVision MRI Assistant. You can ask me questions about your MRI report findings, medical terms, or questions to prepare for your doctor visit."}
    ]


# App Header
col_logo, col_title = st.columns([0.1, 0.9])
with col_logo:
    st.markdown("<h1 style='font-size: 48px; margin: 0;'>🧠</h1>", unsafe_allow_html=True)
with col_title:
    st.markdown("<h1 style='margin: 0; padding-top: 5px;'>MedVision MRI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 16px; margin: 0; color: #38bdf8 !important;'>Patient-Centric MRI Scan & Diagnostic Insights Platform</p>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Medical Disclaimer Banner
st.markdown("""
<div class="disclaimer-box">
    <strong>⚠️ Medical Disclaimer & Educational Purpose:</strong> MedVision MRI is designed for patient education, visual exploration, and appointment preparation. 
    It translates complex radiological findings into accessible language. <em>It does not replace a clinical examination or a formal diagnosis by a licensed radiologist or physician.</em>
</div>
""", unsafe_allow_html=True)


# Sidebar Configuration & Input Selector
with st.sidebar:
    st.markdown("### 📥 MRI Input Hub")
    input_mode = st.radio("Select Scan Input Mode:", ["Clinical Sample Presets", "Upload Custom MRI File"], index=0)
    
    samples = fetch_samples()
    sample_dict = {s["id"]: s for s in samples}
    
    if input_mode == "Clinical Sample Presets":
        sample_options = list(sample_dict.keys())
        if sample_options:
            selected_sample_id = st.selectbox(
                "Choose Sample MRI Preset:",
                sample_options,
                format_func=lambda x: sample_dict[x]["title"]
            )
            st.session_state.current_sample_id = selected_sample_id
            st.session_state.current_image_b64 = None
            
            # Display info box for selected sample
            info = sample_dict[selected_sample_id]
            st.info(f"**Region:** {info['region']}\n\n**Sequence:** {info['sequence']}\n\n{info['description']}")
    else:
        uploaded_file = st.file_uploader("Upload MRI Photo (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            bytes_data = uploaded_file.getvalue()
            b64_str = base64.b64encode(bytes_data).decode("utf-8")
            st.session_state.current_image_b64 = f"data:image/png;base64,{b64_str}"
            st.session_state.current_sample_id = None
            st.success("✅ MRI Image Uploaded Successfully!")

    st.markdown("---")
    st.markdown("### ⚙️ Scan Parameters")
    scan_region = st.selectbox("Anatomical Region:", ["Brain", "Spine", "Knee", "Abdomen"], index=0)
    scan_sequence = st.selectbox("MRI Sequence:", ["T2 / FLAIR", "T1-Weighted", "Contrast Enhanced", "DWI"], index=0)
    
    st.markdown("---")
    with st.expander("🔑 OpenAI API Key (Optional)", expanded=False):
        api_key = st.text_input("Enter OpenAI Key for enhanced AI chat:", type="password", placeholder="sk-...")
        if api_key:
            st.success("✅ Enhanced AI Model Enabled!")


# Fetch current diagnostic analysis & visualizer metrics from Backend
analysis_res = run_analysis(
    image_b64=st.session_state.current_image_b64,
    sample_id=st.session_state.current_sample_id,
    region=scan_region,
    sequence=scan_sequence
)

# Render main app interface tabs
tab_viewer, tab_report, tab_chat, tab_export, tab_guide = st.tabs([
    "🔬 Interactive MRI Viewer",
    "📊 Diagnostic Breakdown & Patient Report",
    "💬 Ask MRI Assistant",
    "📄 Export Patient Summary",
    "📚 Educational MRI Guide"
])


# ==========================================
# TAB 1: INTERACTIVE MRI VIEWER
# ==========================================
with tab_viewer:
    st.markdown("### 🔬 Interactive Scan Visualizer & Anomaly Detector")
    st.markdown("Adjust dynamic image controls to highlight tissue signal intensity, colormaps, and region-of-interest (ROI) contours.")
    
    v_col1, v_col2 = st.columns([1, 2])
    
    with v_col1:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### 🎛 Visual Controls")
        
        contrast_val = st.slider("Contrast Level", min_value=0.5, max_value=3.0, value=1.2, step=0.1)
        brightness_val = st.slider("Brightness Offset", min_value=-100, max_value=100, value=10, step=5)
        colormap_choice = st.selectbox("Color Map Palette", ["Grayscale", "JET", "Bone", "Hot", "Ocean"], index=1)
        show_roi_overlay = st.checkbox("Highlight ROI Anomaly Boundaries", value=True)
        
        st.markdown('</div>', unsafe_allow_html=True)

    # Fetch processed visualization from backend
    vis_res = run_visualization(
        image_b64=st.session_state.current_image_b64,
        sample_id=st.session_state.current_sample_id,
        contrast=contrast_val,
        brightness=brightness_val,
        colormap=colormap_choice.lower(),
        show_roi=show_roi_overlay
    )
    
    with v_col2:
        if vis_res:
            processed_b64 = vis_res["processed_image_b64"]
            metrics = vis_res["metrics"]
            
            # Display processed image
            st.image(processed_b64, caption=f"Processed Scan ({colormap_choice} Palette | ROI Highlight: {'ON' if show_roi_overlay else 'OFF'})", use_column_width=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            # Image statistics metrics row
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f'<div class="metric-pill"><div class="metric-value">{metrics["mean_intensity"]}</div><div class="metric-label">Mean Signal Intensity</div></div>', unsafe_allow_html=True)
            with m2:
                st.markdown(f'<div class="metric-pill"><div class="metric-value">{metrics["max_intensity"]}</div><div class="metric-label">Max Signal Peak</div></div>', unsafe_allow_html=True)
            with m3:
                st.markdown(f'<div class="metric-pill"><div class="metric-value">{metrics["roi_count"]}</div><div class="metric-label">ROI Anomalies</div></div>', unsafe_allow_html=True)
            with m4:
                st.markdown(f'<div class="metric-pill"><div class="metric-value">{metrics["total_roi_area_px"]} px</div><div class="metric-label">Anomaly Area</div></div>', unsafe_allow_html=True)

            # Intensity Histogram Chart
            with st.expander("📊 View Signal Intensity Histogram Spectrum", expanded=False):
                st.bar_chart(metrics["histogram"])


# ==========================================
# TAB 2: DIAGNOSTIC BREAKDOWN & PATIENT REPORT
# ==========================================
with tab_report:
    if analysis_res:
        urgency_txt = analysis_res["urgency_level"]
        urgency_badge = analysis_res["urgency_badge"]
        
        st.markdown('<div class="med-card-highlight">', unsafe_allow_html=True)
        r_c1, r_c2 = st.columns([0.7, 0.3])
        with r_c1:
            st.markdown("## 📊 Diagnostic Executive Summary")
            st.markdown(f"**Target Region:** {analysis_res['region']} | **Sequence:** {analysis_res['sequence']}")
        with r_c2:
            st.markdown("<br>", unsafe_allow_html=True)
            if urgency_badge == "green":
                st.markdown(f'<div class="badge-green">🟢 {urgency_txt}</div>', unsafe_allow_html=True)
            elif urgency_badge == "orange":
                st.markdown(f'<div class="badge-orange">🟠 {urgency_txt}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="badge-red">🔴 {urgency_txt}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # "In Simple Terms" Plain English Summary
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("### 💬 In Simple Terms (What This Scan Means)")
        st.markdown(f"_{analysis_res['patient_summary']}_")
        st.markdown('</div>', unsafe_allow_html=True)

        # Radiological Findings Table
        st.markdown("### 🩺 Detailed Radiological Findings")
        findings = analysis_res["radiological_findings"]
        
        # Render clean Markdown table
        table_md = "| Anatomical Region | Clinical Observation | Status |\n| :--- | :--- | :--- |\n"
        for f in findings:
            table_md += f"| **{f['region']}** | {f['observation']} | `{f['status']}` |\n"
        st.markdown(table_md)

        st.markdown("<br>", unsafe_allow_html=True)

        # Medical Jargon Translator / Glossary
        st.markdown("### 📖 Medical Jargon Translator")
        st.markdown("Click on any term found in your scan report to see its plain English definition:")
        
        glossary = analysis_res["jargon_glossary"]
        if glossary:
            g_cols = st.columns(2)
            idx = 0
            for term, definition in glossary.items():
                with g_cols[idx % 2]:
                    with st.expander(f"📌 **{term.capitalize()}**", expanded=True):
                        st.write(definition)
                idx += 1
        else:
            st.info("No complex medical terms requiring translation detected in this scan report.")

        st.markdown("<br>", unsafe_allow_html=True)

        # Doctor Visit Question Preparation Guide
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("### 📋 Questions to Ask Your Doctor at Your Next Visit")
        questions = analysis_res["doctor_questions"]
        for q in questions:
            st.markdown(f"- ❓ **{q}**")
        st.markdown('</div>', unsafe_allow_html=True)


# ==========================================
# TAB 3: ASK MRI ASSISTANT CHAT
# ==========================================
with tab_chat:
    st.markdown("### 💬 Ask MRI Assistant")
    st.markdown("Have questions about your report, specific medical terms, or symptoms? Ask your AI assistant for friendly, plain-language answers.")
    
    # Preset question prompts
    st.markdown("**Quick Questions:**")
    qp1, qp2, qp3, qp4 = st.columns(4)
    with qp1:
        if st.button("What is a hyperintensity?"):
            st.session_state.preset_prompt = "What does hyperintensity mean on an MRI?"
    with qp2:
        if st.button("Is disc bulge treatable?"):
            st.session_state.preset_prompt = "Is disc herniation treatable without surgery?"
    with qp3:
        if st.button("What to ask my doctor?"):
            st.session_state.preset_prompt = "What essential questions should I ask my doctor?"
    with qp4:
        if st.button("How to prepare for MRI?"):
            st.session_state.preset_prompt = "How should a patient prepare for a follow-up MRI scan?"

    st.markdown("<br>", unsafe_allow_html=True)

    # Render Chat History
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Chat Input Box
    preset = st.session_state.get("preset_prompt", None)
    user_input = st.chat_input("Type your question here...")
    
    if preset and not user_input:
        user_input = preset
        st.session_state.preset_prompt = None

    if user_input:
        # Append User Message
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)

        # Get Assistant Response from Backend
        with st.spinner("MedVision Assistant is thinking..."):
            response_text = send_chat_message(
                message=user_input,
                report_context=analysis_res,
                api_key=api_key if 'api_key' in locals() else None
            )

        # Append Assistant Response
        st.session_state.chat_history.append({"role": "assistant", "content": response_text})
        with st.chat_message("assistant"):
            st.write(response_text)


# ==========================================
# TAB 4: EXPORT PATIENT SUMMARY REPORT
# ==========================================
with tab_export:
    st.markdown("### 📄 Export Patient Summary Report")
    st.markdown("Download a printable, clean summary of your scan analysis, plain-language findings, and questions for your doctor.")
    
    if analysis_res:
        report_text = f"""================================================================================
                    MEDVISION MRI PATIENT SUMMARY REPORT
================================================================================
Date: {st.session_state.get("date", "2026-08-10")}
Scan Region: {analysis_res['region']}
MRI Sequence: {analysis_res['sequence']}
Urgency Assessment: {analysis_res['urgency_level']}

--------------------------------------------------------------------------------
1. IN SIMPLE TERMS (PATIENT SUMMARY)
--------------------------------------------------------------------------------
{analysis_res['patient_summary']}

--------------------------------------------------------------------------------
2. DETAILED RADIOLOGICAL FINDINGS
--------------------------------------------------------------------------------
"""
        for f in analysis_res["radiological_findings"]:
            report_text += f"- [{f['region']}] {f['observation']} (Status: {f['status']})\n"

        report_text += """
--------------------------------------------------------------------------------
3. MEDICAL JARGON GLOSSARY
--------------------------------------------------------------------------------
"""
        for term, defn in analysis_res["jargon_glossary"].items():
            report_text += f"* {term.upper()}: {defn}\n"

        report_text += """
--------------------------------------------------------------------------------
4. QUESTIONS TO ASK YOUR PHYSICIAN
--------------------------------------------------------------------------------
"""
        for q in analysis_res["doctor_questions"]:
            report_text += f"- {q}\n"

        report_text += """
================================================================================
DISCLAIMER: This report is generated by MedVision MRI for educational and doctor 
visit preparation purposes only. Always consult a qualified medical professional.
================================================================================
"""

        st.text_area("Report Preview:", report_text, height=350)
        
        st.download_button(
            label="📥 Download Patient Summary (.txt)",
            data=report_text,
            file_name=f"MedVision_MRI_Report_{analysis_res['region']}.txt",
            mime="text/plain"
        )


# ==========================================
# TAB 5: EDUCATIONAL MRI GUIDE
# ==========================================
with tab_guide:
    st.markdown("### 📚 Educational MRI Patient Guide")
    st.markdown("Learn how Magnetic Resonance Imaging works, how different MRI sequences reveal tissue details, and how to read medical scan reports.")
    
    eg1, eg2 = st.columns(2)
    
    with eg1:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### 🧲 How MRI Scans Work")
        st.markdown("""
        Magnetic Resonance Imaging (MRI) uses powerful magnetic fields and radio waves to generate detailed cross-sectional 3D photos of soft tissues, organs, ligaments, and nerves without radiation.
        
        - **Protons align**: Your body's water molecules temporarily align with the magnet.
        - **Radio Pulses**: Harmless radio pulses knock protons slightly out of alignment.
        - **Signal Recording**: As protons snap back into alignment, they release radio signals measured by sensors to construct precise anatomical images.
        """)
        st.markdown('</div>', unsafe_allow_html=True)

    with eg2:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### 👁 MRI Pulse Sequences Explained")
        st.markdown("""
        Radiologists use different pulse timing sequences to highlight different tissues:
        
        - **T1-Weighted**: Great for anatomical structure. Fluid is dark, fat is bright.
        - **T2-Weighted**: Great for detecting swelling/inflammation. Fluid (CSF/edema) is bright.
        - **FLAIR (Fluid Attenuated Inversion Recovery)**: Suppresses dark normal brain fluid to make brain lesions and stroke edema stand out sharply.
        - **Contrast-Enhanced (Gadolinium)**: Highlights blood supply and active tissue growth.
        """)
        st.markdown('</div>', unsafe_allow_html=True)