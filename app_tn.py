import streamlit as st
import pandas as pd
import pickle
import numpy as np
import os
import base64

# --- 1. CONFIG & PAGE SETUP ---
st.set_page_config(
    page_title="AgriSense TN Dashboard", 
    page_icon="🌴", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- 2. HELPER: CONVERT VIDEO TO BASE64 ---
def get_base64_video(file_path):
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode()
    return ""

# --- 3. UI INJECTION (Video & Styles) ---
def apply_custom_ui():
    video_path = "assets/agri_bg.mp4"
    v_base64 = get_base64_video(video_path)
    
    st.markdown(
        f"""
        <style>
        #MainMenu, footer, header {{visibility: hidden;}}
        [data-testid="stHeader"] {{background: rgba(0,0,0,0);}}

        #myVideo {{
            position: fixed;
            right: 0; bottom: 0;
            min-width: 100%; min-height: 100%;
            z-index: -2;
            filter: brightness(0.35) blur(1px);
            object-fit: cover;
        }}

        .glass-card {{
            background: rgba(10, 25, 10, 0.75); 
            backdrop-filter: blur(20px);
            padding: 30px;
            border-radius: 25px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            box-shadow: 0 15px 35px rgba(0,0,0,0.5);
            margin-bottom: 25px;
            color: white;
        }}

        h1 {{
            color: #FFFFFF !important;
            text-align: center;
            font-size: 3.5rem !important;
            font-weight: 800 !important;
            text-shadow: 2px 2px 10px rgba(0,0,0,0.9);
        }}
        
        h3 {{
            color: #94D2BD !important;
            font-weight: 700 !important;
            border-bottom: 1px solid #40916C;
            margin-bottom: 15px;
        }}
        </style>

        <video autoplay muted loop id="myVideo">
            <source src="data:video/mp4;base64,{v_base64}" type="video/mp4">
        </video>
        """,
        unsafe_allow_html=True
    )

apply_custom_ui()

# --- 4. ASSET LOADING (Pickles & CSV) ---
@st.cache_resource
def load_model_assets():
    lookup = pd.read_csv('tn_climate_lookup.csv')
    with open('tn_dl_model.pkl', 'rb') as f: model = pickle.load(f)
    with open('tn_scaler.pkl', 'rb') as f: sc = pickle.load(f)
    with open('tn_encoder.pkl', 'rb') as f: enc = pickle.load(f)
    return lookup, model, sc, enc

lookup_df, dnn_model, scaler, encoders = load_model_assets()

# --- 5. HEADER SECTION ---
logo_path = "assets/logo.png"
if os.path.exists(logo_path):
    # Centering logo using columns
    _, center_col, _ = st.columns([4, 1, 4])
    with center_col:
        st.image(logo_path, width=150)

st.markdown("<h1>AGRISENSE: TAMIL NADU AI</h1>", unsafe_allow_html=True)

# --- 6. DASHBOARD COLUMNS ---
col_left, col_right = st.columns([1, 1.4], gap="large")

with col_left:
    # PREDICTION CARD
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("⚙️ Prediction Engine")
    dist = st.selectbox("📍 Select District", sorted(lookup_df['District'].unique()))
    crop = st.selectbox("🌾 Select Crop", encoders['Crop_Type'].classes_)
    month = st.slider("📅 Month", 1, 12, 6)
    
    local_data = lookup_df[(lookup_df['District'] == dist) & (lookup_df['Month'] == month)].iloc[0]
    
    if st.button("RUN DEEP LEARNING ANALYSIS 🚀", use_container_width=True):
        d_enc = encoders['District'].transform([dist])[0]
        soil_enc = encoders['Soil_Type'].transform([local_data['Soil_Type']])[0]
        c_enc = encoders['Crop_Type'].transform([crop])[0]
        
        feat = np.array([[d_enc, month, local_data['Temperature'], local_data['Humidity'], local_data['Rainfall'], soil_enc, c_enc]])
        feat_scaled = scaler.transform(feat)
        pred = dnn_model.predict(feat_scaled)[0]
        
        st.success(f"Predicted Requirement: {pred:.2f} L/sq.m.")
        st.balloons()
    st.markdown('</div>', unsafe_allow_html=True)

    # ARCHITECTURE CARD
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🧠 Behind the Science")
    nn_path = "assets/nn_architecture.png"
    if os.path.exists(nn_path):
        st.image(nn_path, caption="4-Layer Deep Neural Network Architecture", use_container_width=True)
    else:
        st.error("File 'assets/nn_architecture.png' not found!")
    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    # TRENDS CARD
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📈 Regional Climate Trends")
    trend_data = lookup_df[lookup_df['District'] == dist].sort_values('Month')
    st.line_chart(trend_data.set_index('Month')[['Temperature', 'Rainfall']])
    st.markdown('</div>', unsafe_allow_html=True)

    # TECH STACK CARD
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🛠️ Project Tech Stack")
    tech_path = "assets/tech_icons.png"
    if os.path.exists(tech_path):
        st.image(tech_path, use_container_width=True)
    else:
        st.error("File 'assets/tech_icons.png' not found!")
    st.markdown('</div>', unsafe_allow_html=True)