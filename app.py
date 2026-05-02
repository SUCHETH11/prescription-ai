import streamlit as st
from PIL import Image
import pytesseract
import cv2
import numpy as np
import re
from datetime import datetime

# ─────────────────────────────────────────────
# Page setup
# ─────────────────────────────────────────────
st.set_page_config(page_title="AI Prescription Validator", layout="centered")
st.title("💊 AI Prescription Verification System")
st.markdown("### 🔍 OCR + Intelligent Validation")

# ─────────────────────────────────────────────
# DOCTOR DATABASE
# ─────────────────────────────────────────────
DOCTOR_DATABASE = {
    "dr. swayam hiremath": {
        "name": "Dr. Swayam Hiremath",
        "specialization": "General Physician",
        "registration_no": "MCI-2024-SW-4892",
        "clinic": "Hiremath Medical Centre",
        "valid": True,
    },
    # Add more doctors here in future
}

def find_doctor_in_text(text_lower):
    """
    Scan extracted text for any known doctor name from the database.
    Returns (matched_db_key, display_name) or (None, None).
    """
    for db_key, info in DOCTOR_DATABASE.items():
        # Build all name variants to search for
        name_variants = [
            db_key,                                        # "dr. swayam hiremath"
            info["name"].lower(),                          # "Dr. Swayam Hiremath" → lower
            db_key.replace("dr. ", "dr "),                 # "dr swayam hiremath"
            db_key.replace("dr. ", ""),                    # "swayam hiremath"
        ]
        for variant in name_variants:
            if variant in text_lower:
                return db_key, info
    return None, None

# ─────────────────────────────────────────────
# MEDICINE DATABASE (extended)
# ─────────────────────────────────────────────
VALID_MEDICINES = {
    "paracetamol": "Analgesic / Antipyretic",
    "crocin":      "Analgesic / Antipyretic",
    "dolo":        "Analgesic / Antipyretic",
    "aspirin":     "Analgesic / Anti-inflammatory",
    "ibuprofen":   "NSAID / Anti-inflammatory",
    "azithromycin":"Antibiotic",
    "amoxicillin": "Antibiotic",
    "cetirizine":  "Antihistamine",
    "pantoprazole":"Proton Pump Inhibitor",
    "metformin":   "Antidiabetic",
    "atorvastatin":"Statin / Cholesterol",
    "omeprazole":  "Proton Pump Inhibitor",
    "losartan":    "Antihypertensive",
    "amlodipine":  "Calcium Channel Blocker",
    "ciprofloxacin":"Antibiotic",
}

# ─────────────────────────────────────────────
# SUSPICIOUS KEYWORD FLAGS
# ─────────────────────────────────────────────
SUSPICIOUS_KEYWORDS = [
    "photocopy", "duplicate", "copy of", "not valid", "sample", "specimen"
]

# ─────────────────────────────────────────────
# DATE EXTRACTION HELPER
# ─────────────────────────────────────────────
def extract_date(text):
    """Try to find a date pattern in the OCR text."""
    patterns = [
        r'\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\b',
        r'\b(\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{2,4})\b',
    ]
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None

# ─────────────────────────────────────────────
# IMAGE UPLOAD
# ─────────────────────────────────────────────
uploaded = st.file_uploader("Upload Prescription Image", type=["jpg", "png", "jpeg"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="📸 Uploaded Prescription", use_column_width=True)

    # ── Preprocessing ──────────────────────────
    img_cv = np.array(img)

    # Handle RGBA images (e.g., PNG with transparency)
    if img_cv.shape[-1] == 4:
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGBA2RGB)

    gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 3)

    # Adaptive threshold gives better results on varied lighting
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )

    st.image(thresh, caption="🧪 Processed Image (Adaptive Threshold)")

    # ── OCR ────────────────────────────────────
    custom_config = r'--oem 3 --psm 6'
    text = pytesseract.image_to_string(thresh, config=custom_config)

    st.subheader("📄 Extracted Text")
    st.code(text if text.strip() else "(No text extracted — try a clearer image)")

    # Editable text
    edited_text = st.text_area("✏️ Edit extracted text if needed", text, height=200)
    text_lower = edited_text.lower()

    st.markdown("---")

    # ─────────────────────────────────────────
    # 🔒 DOCTOR DATABASE VERIFICATION  ← NEW
    # ─────────────────────────────────────────
    st.subheader("🔒 Doctor Database Verification")

    db_key, doctor_info = find_doctor_in_text(text_lower)
    doctor_verified = False

    if doctor_info:
        doctor_verified = doctor_info["valid"]
        st.success(f"✅ **Doctor Found in Database**")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"👨‍⚕️ **Name:** {doctor_info['name']}")
            st.write(f"🏥 **Clinic:** {doctor_info['clinic']}")
        with col2:
            st.write(f"🩺 **Specialization:** {doctor_info['specialization']}")
            st.write(f"🪪 **Reg. No:** {doctor_info['registration_no']}")
    else:
        # Check if ANY doctor-like text was found (even if not in DB)
        generic_doctor = any(kw in text_lower for kw in ["dr.", "doctor", "mbbs", "md", "physician"])
        if generic_doctor:
            st.error("❌ **Doctor name found in prescription but NOT registered in our database.**")
            st.warning("⚠️ This prescription cannot be verified. The issuing doctor is not recognized.")
        else:
            st.error("❌ **No doctor information detected in this prescription.**")

    st.markdown("---")

    # ─────────────────────────────────────────
    # 💊 MEDICINE DETECTION
    # ─────────────────────────────────────────
    st.subheader("💊 Detected Medicines")
    found_meds = {
        med: category
        for med, category in VALID_MEDICINES.items()
        if med in text_lower
    }

    if found_meds:
        for med, category in found_meds.items():
            st.write(f"✅ **{med.capitalize()}** — *{category}*")
        st.info(f"💊 Total Medicines Detected: **{len(found_meds)}**")
    else:
        st.warning("❌ No known medicines detected")

    st.markdown("---")

    # ─────────────────────────────────────────
    # 📅 DATE EXTRACTION  ← NEW
    # ─────────────────────────────────────────
    st.subheader("📅 Prescription Date")
    found_date = extract_date(text_lower)
    if found_date:
        st.write(f"📆 Date found: **{found_date}**")
    else:
        st.warning("⚠️ No date detected in the prescription")

    st.markdown("---")

    # ─────────────────────────────────────────
    # 🚩 SUSPICIOUS CONTENT CHECK  ← NEW
    # ─────────────────────────────────────────
    st.subheader("🚩 Suspicious Content Check")
    flags = [kw for kw in SUSPICIOUS_KEYWORDS if kw in text_lower]
    if flags:
        st.error(f"🚨 Suspicious keywords found: **{', '.join(flags)}**")
    else:
        st.success("✅ No suspicious keywords detected")

    st.markdown("---")

    # ─────────────────────────────────────────
    # 📊 CONFIDENCE SCORE
    # ─────────────────────────────────────────
    score = 0

    if doctor_verified:
        score += 45          # Verified doctor = highest weight
    elif db_key:
        score += 20          # In DB but flagged invalid

    if found_meds:
        score += 30

    if len(text_lower) > 50:
        score += 10

    if found_date:
        score += 10          # Bonus for having a date

    if flags:
        score = max(0, score - 30)  # Penalty for suspicious content

    score = min(score, 100)  # Cap at 100

    st.subheader("📈 Confidence Score")
    # Visual progress bar
    st.progress(score / 100)
    st.write(f"**{score}%**")

    st.markdown("---")

    # ─────────────────────────────────────────
    # 🧠 FINAL DECISION
    # ─────────────────────────────────────────
    st.subheader("🧠 Final Analysis")

    if not doctor_verified:
        st.error("🚫 **INVALID** — Prescription rejected: Doctor not found in verified database.")
        final_status = "REJECTED — Unverified Doctor"
    elif score >= 70:
        st.success("✅ **Prescription Looks Valid**")
        final_status = "Valid"
    elif score >= 40:
        st.warning("⚠️ **Needs Manual Review**")
        final_status = "Needs Review"
    else:
        st.error("❌ **Likely Fake / Incomplete**")
        final_status = "Invalid"

    # Extra warnings
    if len(text_lower) < 30:
        st.warning("⚠️ Very little text extracted — image may be blurry or low resolution")
    if not found_meds:
        st.warning("⚠️ No valid medicines detected")

    st.markdown("---")

    # ─────────────────────────────────────────
    # 📋 FINAL REPORT SUMMARY
    # ─────────────────────────────────────────
    st.markdown("## 📊 Final Report Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.write("🔒 **Doctor Verified:**", "✅ Yes" if doctor_verified else "❌ No")
        st.write("👨‍⚕️ **Doctor Name:**", doctor_info["name"] if doctor_info else "Not Found")
        st.write("📅 **Date Found:**", found_date or "Not Found")
    with col2:
        st.write("💊 **Medicines Found:**", len(found_meds))
        st.write("🚩 **Suspicious Flags:**", len(flags))
        st.write("📊 **Confidence Score:**", f"{score}%")

    st.write("🧠 **Final Status:**", final_status)

    # ─────────────────────────────────────────
    # 📥 DOWNLOAD REPORT
    # ─────────────────────────────────────────
    report = f"""
==============================================
   AI PRESCRIPTION ANALYSIS REPORT
   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
==============================================

DOCTOR VERIFICATION
-------------------
Doctor Verified    : {'YES' if doctor_verified else 'NO'}
Doctor Name        : {doctor_info['name'] if doctor_info else 'Not Found'}
Registration No.   : {doctor_info['registration_no'] if doctor_info else 'N/A'}
Clinic             : {doctor_info['clinic'] if doctor_info else 'N/A'}
Specialization     : {doctor_info['specialization'] if doctor_info else 'N/A'}

PRESCRIPTION DETAILS
---------------------
Date Found         : {found_date or 'Not Detected'}
Medicines Found    : {', '.join(found_meds.keys()) if found_meds else 'None'}
Total Medicines    : {len(found_meds)}
Suspicious Flags   : {', '.join(flags) if flags else 'None'}

SCORING
-------
Confidence Score   : {score}%
Final Status       : {final_status}

RAW OCR TEXT
------------
{edited_text}
==============================================
"""
    st.download_button(
        "📥 Download Full Report",
        report,
        file_name=f"prescription_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain"
    )
