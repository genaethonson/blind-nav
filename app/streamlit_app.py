"""Streamlit front-end: upload a photo or use the camera, call the API, see detections.

Run:  streamlit run app/streamlit_app.py     (API must be running; set API_URL if not localhost)
"""
import os

import requests
import streamlit as st
from PIL import Image, ImageDraw

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="BlindNav demo", layout="wide")
st.title("BlindNav: indoor spatial awareness")
st.caption("Detects indoor objects and tells you which direction they are in. "
           "Prototype only. Not a replacement for a cane or guide dog.")

with st.sidebar:
    st.header("Settings")
    hfov = st.slider("Camera horizontal field of view (degrees)", 40, 120, 65)
    source = st.radio("Image source", ["Upload a photo", "Use camera"])
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success(f"API online. Model: {health.get('model')}")
    except requests.RequestException:
        st.error(f"API not reachable at {API_URL}")

picture = (st.file_uploader("Photo", type=["jpg", "jpeg", "png"])
           if source == "Upload a photo" else st.camera_input("Take a photo"))

if picture is not None:
    data = picture.getvalue()
    try:
        resp = requests.post(
            f"{API_URL}/predict",
            files={"file": (picture.name or "frame.jpg", data, picture.type or "image/jpeg")},
            params={"hfov_deg": hfov},
            timeout=30,
        )
        resp.raise_for_status()
        result = resp.json()
    except requests.HTTPError as exc:
        st.error(f"API error: {exc.response.text}")
        st.stop()
    except requests.RequestException as exc:
        st.error(f"Could not reach the API: {exc}")
        st.stop()

    image = Image.open(picture).convert("RGB")
    draw = ImageDraw.Draw(image)
    for det in result["detections"]:
        x1, y1, x2, y2 = det["box"]
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=4)
        draw.text((x1 + 4, y1 + 4), f"{det['spoken_label']} {det['confidence']:.2f}", fill=(255, 255, 0))

    left, right = st.columns([3, 2])
    left.image(image, use_container_width=True)
    with right:
        st.metric("Inference latency", f"{result['latency_ms']:.0f} ms")
        if result["detections"]:
            st.subheader("What the assistant would say")
            for det in sorted(result["detections"], key=lambda d: -d["confidence"]):
                st.write(f"{det['spoken_label']}, {det['direction']}")
            st.dataframe(result["detections"], use_container_width=True)
        else:
            st.info("Nothing detected.")
