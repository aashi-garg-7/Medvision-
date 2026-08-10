import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import io
import base64

def generate_brain_normal(width=512, height=512):
    """Generate a realistic normal axial brain MRI image (T2/FLAIR style)"""
    img = np.zeros((height, width), dtype=np.uint8)
    cy, cx = height // 2, width // 2
    
    # Skull outline (elliptical background shape)
    y, x = np.ogrid[:height, :width]
    skull_mask = ((x - cx)**2 / (190**2) + (y - cy)**2 / (220**2)) <= 1.0
    brain_mask = ((x - cx)**2 / (175**2) + (y - cy)**2 / (205**2)) <= 1.0
    
    img[skull_mask] = 180  # Skull / scalp intensity
    img[brain_mask] = 85   # Cortex / Parenchyma background
    
    # Convert to PIL for anti-aliased drawing of structures
    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)
    
    # White matter tracts / deeper structures (lighter grey)
    draw.ellipse([cx - 110, cy - 140, cx + 110, cy + 140], fill=110)
    
    # Ventricles (CSF - dark on FLAIR / bright on T2, let's do T2 style where CSF is bright/white)
    # Lateral ventricles
    draw.polygon([(cx - 15, cy - 50), (cx - 35, cy - 10), (cx - 10, cy + 30), (cx - 5, cy - 30)], fill=240)
    draw.polygon([(cx + 15, cy - 50), (cx + 35, cy - 10), (cx + 10, cy + 30), (cx + 5, cy - 30)], fill=240)
    # Third ventricle
    draw.line([(cx, cy - 20), (cx, cy + 30)], fill=230, width=4)
    
    # Cortical sulci folds (subtle dark fissures)
    for angle in np.linspace(0, 2*np.pi, 28, endpoint=False):
        r1 = 120 + 20 * np.sin(angle * 5)
        r2 = 175
        x1, y1 = cx + r1 * np.cos(angle), cy + r1 * np.sin(angle)
        x2, y2 = cx + r2 * np.cos(angle), cy + r2 * np.sin(angle)
        draw.line([(x1, y1), (x2, y2)], fill=45, width=3)
        
    # Interhemispheric fissure (midline)
    draw.line([(cx, cy - 190), (cx, cy + 190)], fill=35, width=3)

    # Apply Gaussian blur for smooth MRI texture
    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=2.5))
    
    # Add subtle Rician-like noise for authentic MRI noise profile
    arr = np.array(pil_img, dtype=np.float32)
    noise = np.random.normal(0, 4.0, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(arr)

def generate_brain_tumor(width=512, height=512):
    """Generate brain MRI with high-grade glioma in right temporal-parietal region"""
    base = generate_brain_normal(width, height)
    draw = ImageDraw.Draw(base)
    
    cy, cx = height // 2, width // 2
    # Tumor center in right hemisphere (screen left/right flipped medical convention)
    tx, ty = cx + 70, cy + 20
    
    # Peritumoral vasogenic edema (hyperintense spread on T2/FLAIR)
    draw.ellipse([tx - 65, ty - 65, tx + 65, ty + 65], fill=210)
    draw.ellipse([tx - 50, ty - 45, tx + 55, ty + 50], fill=235)
    
    # Tumor core (heterogeneous, necrotic central region with hyperintense contrast ring)
    draw.ellipse([tx - 35, ty - 35, tx + 35, ty + 35], fill=255) # Enhancing rim
    draw.ellipse([tx - 22, ty - 22, tx + 22, ty + 22], fill=90)  # Central necrosis
    
    # Mass effect: compression on ipsilateral ventricle
    # Darken and shift the right ventricle to show midline shift
    draw.polygon([(cx + 5, cy - 40), (cx + 15, cy - 10), (cx + 8, cy + 20)], fill=60)
    
    base = base.filter(ImageFilter.GaussianBlur(radius=1.8))
    
    arr = np.array(base, dtype=np.float32)
    noise = np.random.normal(0, 3.5, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def generate_lumbar_spine(width=512, height=512):
    """Generate Sagittal Lumbar Spine MRI with L4-L5 disc herniation"""
    img = np.zeros((height, width), dtype=np.uint8) + 30
    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)
    
    # Vertebral bodies (L1 through L5) - rectangles with rounded edges
    v_widths = 100
    v_heights = 55
    start_x = 180
    start_y = 60
    gap = 22
    
    vertebrae_y = []
    for i in range(5):
        y_pos = start_y + i * (v_heights + gap)
        vertebrae_y.append(y_pos)
        # Vertebral bone body (grey)
        draw.rectangle([start_x, y_pos, start_x + v_widths, y_pos + v_heights], fill=150, outline=200, width=2)
        # Trabecular bone center
        draw.rectangle([start_x + 10, y_pos + 8, start_x + v_widths - 10, y_pos + v_heights - 8], fill=110)
        
        # Intervertebral discs (between vertebrae)
        if i < 4:
            disc_y = y_pos + v_heights
            disc_h = gap
            if i == 3: # L4-L5 disc herniation!
                # Herniated disc protruding posteriorly into spinal canal (towards right side of screen)
                draw.polygon([
                    (start_x, disc_y),
                    (start_x + v_widths + 32, disc_y + 3), # Focal protrusion
                    (start_x + v_widths + 28, disc_y + disc_h - 2),
                    (start_x, disc_y + disc_h)
                ], fill=240)
            else:
                # Normal disc (bright T2 hydrated disc nucleus)
                draw.rectangle([start_x + 5, disc_y + 2, start_x + v_widths - 5, disc_y + disc_h - 2], fill=190)

    # Spinal cord / CSF canal (thecal sac behind vertebrae, on right side)
    sac_x = start_x + v_widths + 10
    draw.rectangle([sac_x, 30, sac_x + 35, 480], fill=220) # Bright T2 CSF
    draw.line([(sac_x + 18, 30), (sac_x + 18, 480)], fill=60, width=5) # Cauda equina nerve roots
    
    # Indentation of CSF space at L4-L5 due to herniation
    h_y = vertebrae_y[3] + v_heights
    draw.ellipse([sac_x - 10, h_y - 5, sac_x + 20, h_y + gap + 5], fill=140)

    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=2.0))
    arr = np.array(pil_img, dtype=np.float32)
    noise = np.random.normal(0, 4.0, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def generate_knee_acl(width=512, height=512):
    """Generate Sagittal Knee MRI with complete ACL Tear"""
    img = np.zeros((height, width), dtype=np.uint8) + 40
    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)
    
    # Femoral condyle (top bone)
    draw.polygon([(140, 40), (360, 40), (350, 210), (280, 240), (160, 220)], fill=160, outline=220, width=3)
    # Tibial plateau (bottom bone)
    draw.polygon([(130, 310), (370, 310), (360, 470), (140, 470)], fill=150, outline=210, width=3)
    
    # Joint cartilage & menisci
    draw.polygon([(170, 225), (230, 245), (180, 300)], fill=70) # Posterior horn meniscus
    draw.polygon([(300, 240), (350, 230), (330, 300)], fill=70) # Anterior horn meniscus
    
    # ACL path (normally runs diagonally from femur to tibia)
    # ACL Tear: disruption in midsubstance with fluid edema (bright T2 signal)
    draw.line([(310, 190), (280, 230)], fill=40, width=8) # Proximal ACL stub
    draw.line([(240, 270), (200, 305)], fill=40, width=7) # Distal ACL stub
    # Focal hyperintense tear gap with joint effusion (bright fluid)
    draw.ellipse([250, 225, 295, 275], fill=245)
    
    # Suprapatellar joint effusion (fluid bright spot)
    draw.polygon([(340, 110), (390, 140), (360, 180)], fill=230)

    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=2.0))
    arr = np.array(pil_img, dtype=np.float32)
    noise = np.random.normal(0, 4.0, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def generate_brain_stroke(width=512, height=512):
    """Generate Brain FLAIR MRI with acute right MCA ischemic stroke"""
    base = generate_brain_normal(width, height)
    draw = ImageDraw.Draw(base)
    
    cy, cx = height // 2, width // 2
    # MCA Territory hyperintense cortical/subcortical region (left side of image = right brain)
    sx, sy = cx - 75, cy - 30
    
    # Ischemic territory cytotoxic edema (wedge-shaped cortical hyperintensity)
    draw.polygon([
        (cx - 30, cy - 60),
        (cx - 130, cy - 80),
        (cx - 150, cy + 20),
        (cx - 100, cy + 60),
        (cx - 40, cy + 20)
    ], fill=230)
    
    # Core infarct (brightest region)
    draw.ellipse([sx - 35, sy - 25, sx + 25, sy + 35], fill=250)

    base = base.filter(ImageFilter.GaussianBlur(radius=2.2))
    arr = np.array(base, dtype=np.float32)
    noise = np.random.normal(0, 3.5, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def get_sample_scans_dict():
    """Return dictionary of sample scan metadata and base64 images"""
    scans = {
        "brain_normal": {
            "id": "brain_normal",
            "title": "Normal Brain MRI (T2/FLAIR)",
            "region": "Brain",
            "sequence": "T2 / FLAIR",
            "description": "Standard axial brain slice showing normal symmetrical cerebral hemispheres, clear ventricles, intact white matter, and uncompromised sulci.",
            "generator": generate_brain_normal
        },
        "brain_tumor": {
            "id": "brain_tumor",
            "title": "Brain MRI - High-Grade Glioma / Tumor",
            "region": "Brain",
            "sequence": "T2 / Contrast Enhanced",
            "description": "Axial slice displaying a focal hyperintense mass in the temporal-parietal region with peritumoral vasogenic edema, necrotic core, and subfalcine mass effect.",
            "generator": generate_brain_tumor
        },
        "lumbar_spine": {
            "id": "lumbar_spine",
            "title": "Lumbar Spine MRI - L4-L5 Disc Herniation",
            "region": "Spine",
            "sequence": "T2 Sagittal",
            "description": "Sagittal spine view demonstrating L1-L5 lumbar vertebrae with posterior disc protrusion at L4-L5 compressing the anterior CSF thecal sac.",
            "generator": generate_lumbar_spine
        },
        "knee_acl": {
            "id": "knee_acl",
            "title": "Knee MRI - Complete ACL Ligament Tear",
            "region": "Knee",
            "sequence": "T2 Fat-Suppressed",
            "description": "Sagittal knee joint view showing midsubstance disruption of the anterior cruciate ligament with fluid signal hyperintensity and suprapatellar joint effusion.",
            "generator": generate_knee_acl
        },
        "brain_stroke": {
            "id": "brain_stroke",
            "title": "Brain MRI - Acute MCA Ischemic Infarct",
            "region": "Brain",
            "sequence": "DWI / FLAIR",
            "description": "Axial brain view showing wedge-shaped area of hyperintense signal restricted diffusion in the Middle Cerebral Artery (MCA) vascular territory.",
            "generator": generate_brain_stroke
        }
    }
    return scans

def image_to_base64(img: Image.Image, format="PNG") -> str:
    buffered = io.BytesIO()
    img.save(buffered, format=format)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")
