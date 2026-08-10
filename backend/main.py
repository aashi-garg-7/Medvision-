from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any, Optional
from PIL import Image
import io
import base64
import numpy as np

from backend.sample_scans import get_sample_scans_dict, image_to_base64
from backend.mri_analyzer import MRIAnalyzer

app = FastAPI(
    title="MedVision MRI Diagnostic API",
    description="Medical-grade MRI scan analysis & patient-friendly diagnostic engine",
    version="2.0.0"
)

# Enable CORS for Streamlit / Web Clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer = MRIAnalyzer()

# Request & Response Models
class AnalyzeRequest(BaseModel):
    image_b64: Optional[str] = None
    sample_id: Optional[str] = None
    region: str = Field(default="Brain")
    sequence: str = Field(default="T2")

class VisualizeRequest(BaseModel):
    image_b64: Optional[str] = None
    sample_id: Optional[str] = None
    contrast: float = Field(default=1.0, ge=0.2, le=3.0)
    brightness: int = Field(default=0, ge=-100, le=100)
    colormap: str = Field(default="grayscale")
    show_roi: bool = Field(default=True)

class TranslateRequest(BaseModel):
    term: str

class ChatRequest(BaseModel):
    message: str
    report_context: Optional[Dict[str, Any]] = None
    openai_api_key: Optional[str] = None


def decode_image(image_b64: Optional[str], sample_id: Optional[str]) -> Image.Image:
    """Helper to decode base64 or fetch sample scan image"""
    if sample_id:
        samples = get_sample_scans_dict()
        if sample_id in samples:
            return samples[sample_id]["generator"]()
        else:
            raise HTTPException(status_code=404, detail=f"Sample scan '{sample_id}' not found.")
    elif image_b64:
        try:
            # Strip data header if present (e.g. data:image/png;base64,...)
            if "," in image_b64:
                image_b64 = image_b64.split(",")[1]
            img_data = base64.b64decode(image_b64)
            return Image.open(io.BytesIO(img_data)).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image base64 data: {str(e)}")
    else:
        # Default to brain normal sample if neither provided
        samples = get_sample_scans_dict()
        return samples["brain_normal"]["generator"]()


@app.get("/")
def root():
    return {
        "status": "online",
        "service": "MedVision MRI Diagnostic API",
        "version": "2.0.0",
        "description": "Patient-centric MRI analysis and diagnostic platform"
    }


@app.get("/api/samples")
def get_sample_scans():
    """Return all available pre-loaded sample MRI scans with base64 thumbnails"""
    samples = get_sample_scans_dict()
    result = []
    for s_id, s_info in samples.items():
        img = s_info["generator"]()
        b64_img = image_to_base64(img)
        result.append({
            "id": s_info["id"],
            "title": s_info["title"],
            "region": s_info["region"],
            "sequence": s_info["sequence"],
            "description": s_info["description"],
            "image_b64": f"data:image/png;base64,{b64_img}"
        })
    return {"samples": result}


@app.post("/api/analyze")
def analyze_scan(req: AnalyzeRequest):
    """Perform diagnostic analysis on MRI scan"""
    pil_img = decode_image(req.image_b64, req.sample_id)
    cv_img = analyzer.pil_to_cv2(pil_img)
    
    analysis_result = analyzer.analyze_scan(
        cv_img=cv_img,
        region=req.region,
        sequence=req.sequence,
        sample_id=req.sample_id
    )
    return analysis_result


@app.post("/api/visualize")
def process_visualization(req: VisualizeRequest):
    """Process MRI image with interactive visual controls & heatmaps"""
    pil_img = decode_image(req.image_b64, req.sample_id)
    cv_img = analyzer.pil_to_cv2(pil_img)
    
    processed_cv, b64_str, metrics = analyzer.process_visualization(
        cv_img=cv_img,
        contrast=req.contrast,
        brightness=req.brightness,
        colormap_name=req.colormap,
        show_roi=req.show_roi
    )
    
    return {
        "processed_image_b64": f"data:image/png;base64,{b64_str}",
        "metrics": metrics
    }


@app.post("/api/translate")
def translate_medical_term(req: TranslateRequest):
    """Translate complex medical radiological term into plain English"""
    term_lower = req.term.strip().lower()
    definition = analyzer.jargon_db.get(
        term_lower,
        f"'{req.term}' is a specialized radiological term. In general terms, it describes anatomical or signal characteristics observed on the MRI scan."
    )
    return {
        "term": req.term,
        "definition": definition
    }


@app.post("/api/chat")
def mri_assistant_chat(req: ChatRequest):
    """
    Interactive Q&A assistant for patients to ask follow-up questions regarding scan findings.
    Uses OpenAI if API key provided, otherwise uses intelligent medical response generator.
    """
    user_msg = req.message.strip()
    context = req.report_context or {}
    
    # Check if OpenAI key is supplied
    if req.openai_api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=req.openai_api_key)
            
            system_prompt = (
                "You are MedVision AI Assistant, a compassionate, highly knowledgeable medical communication specialist. "
                "Your role is to explain MRI scan findings in simple, clear, reassuring terms for patients and non-medical users. "
                "Always maintain an empathetic tone, avoid excessive medical jargon, and include appropriate reminders that final diagnosis belongs to their treating doctor. "
                f"Current Patient Scan Context: {context}"
            )
            
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg}
                ],
                max_tokens=400,
                temperature=0.6
            )
            
            reply = response.choices[0].message.content
            return {"reply": reply, "source": "openai"}
        except Exception as e:
            # Fallback to local intelligent assistant if API call fails
            pass

    # Intelligent local fallback medical assistant response logic
    user_lower = user_msg.lower()
    
    if "hyperintensity" in user_lower or "bright" in user_lower:
        reply = (
            "**What a 'Bright Spot' or Hyperintensity Means:**\n\n"
            "On MRI scans, different tissues reflect signal differently. A 'hyperintensity' simply means an area that looks brighter "
            "than the surrounding tissue on a specific MRI view (like T2 or FLAIR). In many cases, brightness indicates fluid accumulation, "
            "minor inflammation, or normal anatomical variation. Your doctor will look at the exact shape and location to determine its significance."
        )
    elif "tumor" in user_lower or "cancer" in user_lower or "lesion" in user_lower:
        reply = (
            "**Understanding Lesions and Mass Findings:**\n\n"
            "Hearing words like 'lesion' or 'mass' can sound frightening, but in radiology, 'lesion' is a broad term used for any spot that looks different from normal tissue. "
            "This can include benign (non-cancerous) cysts, old scar tissue, fluid spots, or cell growths. "
            "A formal radiologist review with contrast imaging will help your physician confirm the exact nature of the tissue."
        )
    elif "herniation" in user_lower or "disc" in user_lower or "spine" in user_lower:
        reply = (
            "**Understanding Spine Disc Herniation:**\n\n"
            "Intervertebral discs act as rubbery cushions between your spine bones. A herniation occurs when part of the inner gel pushes outward through a small tear in the outer ring. "
            "If the disc touches a nerve root, it can cause leg pain or tingling (sciatica). Many disc bulges respond very well to physical therapy, exercise, and anti-inflammatory care without needing surgery."
        )
    elif "stroke" in user_lower or "infarct" in user_lower:
        reply = (
            "**Understanding Acute Infarct & Stroke Signs:**\n\n"
            "An infarct occurs when a small region of brain tissue experiences reduced blood supply. "
            "If your scan indicates an acute stroke pattern, immediate medical attention by a neurologist or emergency team is vital to restore blood flow, preserve brain health, and initiate preventative medications."
        )
    elif "doctor" in user_lower or "ask" in user_lower or "questions" in user_lower:
        reply = (
            "**Key Questions to Ask Your Doctor:**\n\n"
            "1. *What does the main finding in my report mean for my daily symptoms?*\n"
            "2. *Do I need additional imaging (like contrast MRI, CT, or X-ray)?*\n"
            "3. *What are the non-surgical management options available?*\n"
            "4. *Are there specific warning signs I should watch out for at home?*"
        )
    else:
        reply = (
            f"Thank you for asking about '{user_msg}'. "
            "MedVision AI is designed to help translate MRI concepts into plain language. "
            "In general, MRI scans evaluate tissue density, fluid movement, and anatomical structural alignment. "
            "Feel free to ask about specific terms in your report (such as 'hyperintensity', 'effusion', 'herniation', or 'edema') "
            "or click on any term in the Diagnostic Breakdown tab!"
        )

    return {"reply": reply, "source": "knowledge_engine"}
