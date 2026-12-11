import os
import tempfile

import streamlit as st
from PIL import Image
from ultralytics import YOLO
st.set_page_config(
    page_title="Fasal Doctor - Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Fasal Doctor")
st.subheader("Plant Disease Detection using YOLOv11")
st.write("Upload a clear leaf image to receive an AI-based prediction.")

MODEL_PATH = "best.pt"

DISEASE_INFO = {
    "Apple rust leaf": {
        "description": "The model has predicted an apple rust-like class. Confirm the result before taking action.",
        "symptoms": ["Yellow or orange spots may appear on leaves.", "Affected areas may become more noticeable over time."],
        "causes": ["Rust diseases are commonly associated with fungal pathogens and suitable moisture conditions."],
        "prevention": ["Remove fallen infected plant material where appropriate.", "Keep good airflow around plants."],
        "care": ["Ask a local agriculture expert to confirm the disease and recommend locally approved care."]
    },
    "Tomato Septoria leaf spot": {
        "description": "The model has predicted a Septoria leaf spot-like class on tomato.",
        "symptoms": ["Small dark spots may appear on leaves.", "Older leaves may show more visible spotting and yellowing."],
        "causes": ["Septoria leaf spot is a fungal disease that can spread in wet conditions."],
        "prevention": ["Avoid overhead watering where possible.", "Remove heavily affected fallen leaves and improve airflow."],
        "care": ["Confirm the disease with an agriculture expert before using any plant-protection product."]
    },
    "Tomato leaf late blight": {
        "description": "The model has predicted a late blight-like class on tomato.",
        "symptoms": ["Irregular dark areas may appear on leaves.", "In humid conditions, affected areas may spread quickly."],
        "causes": ["Late blight is associated with a pathogen that spreads readily in cool, wet conditions."],
        "prevention": ["Avoid keeping foliage wet for long periods.", "Monitor plants regularly and remove affected material appropriately."],
        "care": ["Seek local agricultural advice promptly; use only products approved for the crop and area."]
    },
    "Potato leaf late blight": {
        "description": "The model has predicted a late blight-like class on potato.",
        "symptoms": ["Dark, irregular leaf lesions may develop.", "Affected foliage may deteriorate, especially in wet weather."],
        "causes": ["Late blight is associated with a pathogen favored by cool, humid conditions."],
        "prevention": ["Monitor the crop frequently.", "Avoid prolonged leaf wetness and manage affected plant material with local guidance."],
        "care": ["Consult an agriculture extension expert for confirmation and locally suitable management."]
    }
}

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("Model file best.pt was not found. Keep best.pt in the same folder as app.py.")
    st.stop()

try:
    model = load_model()
    st.success("Fasal Doctor model loaded successfully.")
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Detect Disease", type="primary"):
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
                image.save(temp_file, format="JPEG")
                temp_path = temp_file.name

            results = model.predict(source=temp_path, conf=0.20, verbose=False)
            result = results[0]

            st.subheader("Detection result")
            annotated_image = result.plot()
            st.image(annotated_image[:, :, ::-1], caption="Detected image", use_container_width=True)

            detections = result.boxes
            if detections is not None and len(detections) > 0:
                best_index = int(detections.conf.argmax().item())
                class_id = int(detections.cls[best_index].item())
                confidence = float(detections.conf[best_index].item()) * 100
                disease = model.names[class_id]

                st.subheader("Prediction")
                st.success(f"Predicted class: {disease}")
                st.metric("Model confidence", f"{confidence:.2f}%")

                if confidence < 50:
                    st.warning("Low confidence: this prediction may be unreliable. Try a clear, well-lit photo showing the leaf.")
                elif confidence < 70:
                    st.warning("Moderate confidence: compare the symptoms and confirm with an agriculture expert.")
                else:
                    st.info("A higher confidence score is still only a model prediction, not proof of a confirmed disease.")

                st.subheader("Disease information")
                info = DISEASE_INFO.get(disease)
                if info:
                    st.write(info["description"])
                    for heading, key in [
                        ("Symptoms", "symptoms"),
                        ("Possible causes", "causes"),
                        ("Prevention", "prevention"),
                        ("Care and treatment guidance", "care")
                    ]:
                        with st.expander(heading, expanded=(key == "symptoms")):
                            for item in info[key]:
                                st.write(f"• {item}")
                else:
                    st.info("A detailed verified profile for this model class has not yet been added.")
                    st.write("Please compare the result with a trusted crop-disease guide and ask a local agriculture expert.")

                st.caption("Important: Fasal Doctor provides an AI-based prediction, not a confirmed diagnosis. Do not apply pesticides or other treatments based only on this result.")
            else:
                st.warning("No disease class was detected. Try another clear photo with the leaf fully visible.")

        except Exception as e:
            st.error(f"Prediction error: {e}")
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

st.divider()
st.caption("Fasal Doctor | Plant Disease Detection using YOLOv11")
