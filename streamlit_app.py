from __future__ import annotations

import streamlit as st

from src.config import CHECKPOINTS_DIR
from src.inference.predictor import PhishingInferencePipeline
from src.security.attachments import MAX_FILE_BYTES, extract_attachment_text


st.set_page_config(page_title="MailShield", page_icon="🛡️", layout="centered")
st.markdown("""
<style>
.stApp {background: radial-gradient(ellipse at top, #202b56 0, #0b1221 48%, #080d18 100%); color:#edf4ff}
[data-testid="stHeader"] {background:transparent}
.hero {padding:1.2rem 0 .6rem}
.hero h1 {font-size:2.5rem;letter-spacing:-.04em;margin:0}
.hero p {color:#a8b8d0;font-size:1rem;line-height:1.55}
div[data-testid="stFileUploader"] {background:#121f35;border:1px dashed #42d8d0;border-radius:16px;padding:1rem}
</style>
<div class="hero"><h1>🛡️ MailShield</h1><p>Check an email for scams and phishing. Upload a PDF or screenshot to get a verdict with clear reasons.</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline() -> PhishingInferencePipeline:
    return PhishingInferencePipeline(checkpoint_path=str(CHECKPOINTS_DIR / "hybrid_best.pt"))


uploaded = st.file_uploader("Upload email PDF or screenshot", type=["pdf", "png", "jpg", "jpeg", "webp"], help="Maximum file size: 10 MB")
check = st.button("Check email", type="primary", use_container_width=True, disabled=uploaded is None)

if check and uploaded:
    raw = uploaded.getvalue()
    if len(raw) > MAX_FILE_BYTES:
        st.error("This file is larger than the 10 MB limit.")
    else:
        with st.spinner("Reading the email and checking its signals…"):
            extracted = extract_attachment_text(uploaded.name, uploaded.type or "", raw)
            if not extracted.text.strip():
                st.error(extracted.error or "No readable email text was found in this file.")
            else:
                result = load_pipeline().predict(message=extracted.text).to_dict()
                verdict = result["classification"]
                label, color = {
                    "SPAM": ("LIKELY SPAM", "#ef4444"),
                    "NOT_SPAM": ("LIKELY NOT SPAM", "#10b981"),
                    "REVIEW": ("NEEDS REVIEW", "#f59e0b"),
                }.get(verdict, ("NEEDS REVIEW", "#f59e0b"))
                st.markdown(f"<div style='padding:20px;border-radius:16px;background:#121f35;border:1px solid {color};color:{color};font-size:1.7rem;font-weight:800'>{label}</div>", unsafe_allow_html=True)
                st.metric("Model risk score", f"{result['phishing_probability']:.1%}")
                st.subheader(f"Why {label.lower()}?")
                for reason in result.get("risk_summary", []):
                    st.markdown(f"- {reason}")
                st.caption(f"Read {len(extracted.text)} characters from {uploaded.name}. Assessment uses readable email content and available public URL reputation data.")

st.caption("A PDF or screenshot does not include original delivery headers, so sender authentication (SPF/DKIM) cannot be conclusively verified from the attachment alone.")
