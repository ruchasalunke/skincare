import streamlit as st
import requests

# Point this to your running FastAPI server
BACKEND_URL = "http://127.0.0.1:8000"

# Configure the page design
st.set_page_config(page_title="Skincare AI Engine", page_icon="🧪", layout="centered")

st.title("🧪 Skincare Compatibility AI")
st.markdown("Upload a product label to instantly extract ingredients and get a personalized dermatological safety report grounded in zero-party data.")

st.divider()

# User Inputs
skin_profile = st.text_input(
    "Enter your skin profile:", 
    placeholder="e.g., Sensitive, acne-prone with redness"
)

uploaded_image = st.file_uploader(
    "Upload a product ingredient label...", 
    type=["jpg", "jpeg", "png"]
)

# The Execution Button
if st.button("Analyze Product Compatibility", type="primary"):
    if not skin_profile:
        st.warning("Please enter your skin profile.")
    elif not uploaded_image:
        st.warning("Please upload an image of the ingredient label.")
    else:
        # Step A: Hit the Vision OCR Endpoint
        with st.spinner("Vision AI reading label text..."):
            files = {"image": (uploaded_image.name, uploaded_image.getvalue(), uploaded_image.type)}
            ocr_response = requests.post(f"{BACKEND_URL}/extract-ingredients", files=files)
            
            if ocr_response.status_code == 200:
                ocr_data = ocr_response.json()
                ingredients = ocr_data.get("extracted_ingredients", "")
                
                st.success("Ingredients Extracted!")
                st.info(f"**Detected:** {ingredients}")
                
                # Step B: Hit the RAG Generation Endpoint
                with st.spinner("Searching vector database & generating report..."):
                    payload = {
                        "skin_type": skin_profile,
                        "ingredient_text": ingredients
                    }
                    report_response = requests.post(f"{BACKEND_URL}/generate-compatibility-report", json=payload)
                    
                    if report_response.status_code == 200:
                        report_data = report_response.json()
                        
                        st.divider()
                        st.subheader("📊 AI Compatibility Report")
                        # Render the Markdown response directly on the web page
                        st.markdown(report_data.get("ai_compatibility_report", "No report generated."))
                    else:
                        st.error("Failed to generate the compatibility report.")
            else:
                st.error("Failed to read the image label. Check your backend server.")