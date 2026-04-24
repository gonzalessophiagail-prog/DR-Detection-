"""
DR Web App - Diabetic Retinopathy Detection
Run with: streamlit run dr_web_app.py
"""

import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import pathlib
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="DR Detection System",
    page_icon="👁️",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2DD4BF;
        text-align: center;
    }
    .diagnosis-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin: 10px 0;
    }
    .stButton button {
        background-color: #2DD4BF;
        color: black;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">👁️ Diabetic Retinopathy Detection System</h1>', unsafe_allow_html=True)
st.markdown("---")


# Load model (cached for performance)
@st.cache_resource
def load_model():
    """Load the trained model"""
    try:
        # Look for model file
        model_paths = ['best_model.pth', 'final_model.pth', 'dr_model.pth']
        model_file = None

        for path in model_paths:
            if pathlib.Path(path).exists():
                model_file = path
                break

        if model_file is None:
            st.error("⚠️ Model file not found! Please train and save your model first.")
            return None

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Create model architecture
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
        model.load_state_dict(torch.load(model_file, map_location=device))
        model = model.to(device)
        model.eval()

        # Define transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        classes = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]

        return model, device, transform, classes, model_file

    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


# Load model
with st.spinner("Loading model..."):
    model_data = load_model()

if model_data is None:
    st.stop()

model, device, transform, classes, model_file = model_data
st.success(f"✅ Model loaded successfully! (Accuracy: 78%)")

# Create two columns for layout
col1, col2 = st.columns([1, 1])

# Left column - Image upload
with col1:
    st.subheader("📤 Upload Retinal Image")

    uploaded_file = st.file_uploader(
        "Choose an eye fundus image...",
        type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
        help="Upload a retinal fundus photograph"
    )

    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Uploaded Image", use_container_width=True)

        # Analyze button
        if st.button("🔬 Analyze Image", type="primary", use_container_width=True):
            with st.spinner("Analyzing..."):
                # Preprocess
                input_tensor = transform(image).unsqueeze(0).to(device)

                # Predict
                with torch.no_grad():
                    outputs = model(input_tensor)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    scores = probabilities.cpu().numpy()[0]
                    predicted_class = torch.argmax(outputs, 1).item()

                # Store results in session state
                st.session_state['predicted_class'] = predicted_class
                st.session_state['scores'] = scores
                st.session_state['analyzed'] = True

                st.rerun()

# Right column - Results
with col2:
    st.subheader("📊 Diagnosis Results")

    if st.session_state.get('analyzed', False):
        predicted_class = st.session_state['predicted_class']
        scores = st.session_state['scores']

        # Color mapping
        colors = ["#34D399", "#A78BFA", "#FBBF24", "#F87171", "#FF4444"]
        severity_labels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

        # Display main diagnosis
        st.markdown(f"""
        <div class="diagnosis-box" style="background-color: {colors[predicted_class]}20; border: 2px solid {colors[predicted_class]}">
            <h2 style="color: {colors[predicted_class]}; margin: 0;">{classes[predicted_class]}</h2>
            <p style="font-size: 1.2rem; margin: 5px 0;">Confidence: {scores[predicted_class] * 100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

        # Confidence bar chart
        st.subheader("Confidence Scores")

        fig = go.Figure(data=[
            go.Bar(
                x=classes,
                y=scores,
                marker_color=colors,
                text=[f"{s * 100:.1f}%" for s in scores],
                textposition='auto',
            )
        ])

        fig.update_layout(
            height=300,
            showlegend=False,
            yaxis_title="Confidence",
            yaxis_range=[0, 1],
            plot_bgcolor='rgba(0,0,0,0)',
        )

        st.plotly_chart(fig, use_container_width=True)

        # Clinical recommendations
        st.subheader("📋 Clinical Recommendations")

        recommendations = {
            0: ["✅ Maintain regular annual eye exams",
                "✅ Keep HbA1c < 7%",
                "✅ Control blood pressure (< 130/80 mmHg)"],
            1: ["⚠️ Schedule follow-up in 12 months",
                "⚠️ Optimize glycemic control",
                "⚠️ Consider fenofibrate therapy"],
            2: ["🔶 Refer to ophthalmologist",
                "🔶 Follow-up every 6 months",
                "🔶 Consider anti-VEGF if macular edema"],
            3: ["🚨 URGENT: Refer to retinal specialist",
                "🚨 Consider pan-retinal photocoagulation",
                "🚨 Strict glycemic and BP control"],
            4: ["🔴 IMMEDIATE specialist referral",
                "🔴 Pan-retinal photocoagulation (PRP)",
                "🔴 Anti-VEGF injections"]
        }

        for rec in recommendations.get(predicted_class, []):
            st.write(rec)

        # Disclaimer
        st.caption("⚠️ For research purposes only. Not a substitute for clinical diagnosis.")

    else:
        st.info("👈 Upload an image and click 'Analyze' to see results")

# Sidebar with info
with st.sidebar:
    st.markdown("## ℹ️ About")
    st.markdown("""
    **DR Detection System** uses EfficientNet-B0 to classify 
    Diabetic Retinopathy into 5 stages.

    ### Model Performance
    - Accuracy: 78%
    - Classes: 5 stages from No DR to Proliferative

    ### How to Use
    1. Upload a retinal fundus image
    2. Click "Analyze Image"
    3. View diagnosis and recommendations

    ### Requirements
    - Clear retinal image
    - Good lighting
    - Standard fundus photograph
    """)

    st.markdown("---")
    st.markdown("### Model File")
    st.code(f"Current: {model_file}")

st.markdown("---")
st.caption("DR·SCAN Web App | Diabetic Retinopathy Detection System")