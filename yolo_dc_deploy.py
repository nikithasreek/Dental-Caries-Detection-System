import streamlit as st
import tempfile
import cv2
import os
from ultralytics import YOLO
from google import genai

# ------------------ CONFIG ------------------
MODEL_PATH = r"C:\Users\nmnni\OneDrive\Desktop\DLPROJECT\YOLOPROJECT\runs\dental_caries_yolo\weights\best.pt"

# Gemini client (API key must be set in environment)
genai_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY2"))
# Initializes Gemini client
# Reads API key from environment variable
# Prevents leaking secrets in code

# Load YOLO model ONCE
model = YOLO(MODEL_PATH)

# ------------------ FUNCTIONS ------------------
def explain_caries(caries_info):
    if len(caries_info) == 0:
        return "No severe dental caries were detected in this radiograph."

    prompt = f"""
You are a dental clinical assistant.

YOLO has detected dental caries in a panoramic oral radiograph.

Detection summary:
Number of carious lesions: {len(caries_info)}
Lesion details (relative size & position): {caries_info}

Tasks:
1. Explain what dental caries are .
2. Infer severity (mild / moderate / severe) based on lesion size, count and confidence score.
3. Describe possible symptoms comparing confidence score.
4. Explain common causes.
5. Suggest standard treatment options comparing confidence score.
6. Provide oral hygiene instructions to prevent caries.

Rules:
- Educational explanation only
- No diagnosis
- Patient-friendly language
"""

    response = genai_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text

# ------------------ STREAMLIT UI ------------------
st.set_page_config(page_title="Dental Caries Detection", layout="wide")
st.title("Dental Caries Detection System")

uploaded_file = st.file_uploader(
    "Upload Dental X-ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    # Save uploaded image with correct extension
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.read())
        img_path = temp_file.name

    # Run YOLO prediction
    results = model(img_path, conf=0.15)

    boxes = results[0].boxes
    names = results[0].names

    # Load image in BGR
    img_bgr = cv2.imread(img_path)

    # Convert to grayscale (clinical radiograph view)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Convert grayscale → RGB for colored annotations
    img_display = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)

    caries_info = []

    # Draw bounding boxes ONLY for caries
    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            label = names[cls_id]

            if label == "caries":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                caries_info.append({
                    "confidence": round(conf, 2),
                    "width_px": int(x2 - x1),
                    "height_px": int(y2 - y1),
                    "position": "localized lesion"
                })

                # Draw RED bounding box
                cv2.rectangle(
                    img_display,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),  # RED (RGB)
                    2
                )

                # Draw label
                cv2.putText(
                    img_display,
                    f"Caries ({conf:.2f})",
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2
                )

    # Display annotated grayscale radiograph
    st.subheader("Detection Result")
    st.image(
        img_display,
        caption="Dental Radiograph with Detected Caries",
        use_column_width=True
    )

    # Gemini explanation
    with st.spinner("Analyzing dental findings..."):
        explanation = explain_caries(caries_info)

    st.subheader("AI Explanation")
    st.write(explanation)

# cd "C:\Users\nmnni\OneDrive\Desktop\DLPROJECT\YOLOPROJECT"

# streamlit run yolo_dc_deploy.py

# https://github.com/nikithasreek/Dental-Caries-Detection-System.git
