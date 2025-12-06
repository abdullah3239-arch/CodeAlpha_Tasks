import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    h1 {
        color: #FF69B4;
        text-align: center;
        padding: 20px 0;
    }
    h2 {
        color: #FF1493;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin: 20px 0;
    }
    .benign {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #28a745;
    }
    .malignant {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #dc3545;
    }
    .feature-card {
        background-color: white;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Load the model
@st.cache_resource
def load_model():
    try:
        model = joblib.load(r"C:\Users\HANZALAH\OneDrive\Desktop\Cancer_detection\cancer_classification.pkl")
        return model
    except FileNotFoundError:
        st.error("Model file 'cancer.pkl' not found. Please ensure it's in the same directory.")
        return None

model = load_model()

# Feature information with ranges
FEATURE_INFO = {
    'area_worst': {
        'name': 'Area (Worst)',
        'description': 'Largest area of the tumor',
        'range': (185.2, 4254.0),
        'unit': 'μm²'
    },
    'concave points_worst': {
        'name': 'Concave Points (Worst)',
        'description': 'Severity of concave portions',
        'range': (0.0, 0.291),
        'unit': ''
    },
    'concave points_mean': {
        'name': 'Concave Points (Mean)',
        'description': 'Average concave portions',
        'range': (0.0, 0.201),
        'unit': ''
    },
    'radius_worst': {
        'name': 'Radius (Worst)',
        'description': 'Largest radius measurement',
        'range': (7.93, 36.04),
        'unit': 'μm'
    },
    'concavity_mean': {
        'name': 'Concavity (Mean)',
        'description': 'Average severity of concave portions',
        'range': (0.0, 0.427),
        'unit': ''
    },
    'perimeter_worst': {
        'name': 'Perimeter (Worst)',
        'description': 'Largest perimeter measurement',
        'range': (50.41, 251.2),
        'unit': 'μm'
    },
    'perimeter_mean': {
        'name': 'Perimeter (Mean)',
        'description': 'Average perimeter of tumor',
        'range': (43.79, 188.5),
        'unit': 'μm'
    },
    'radius_mean': {
        'name': 'Radius (Mean)',
        'description': 'Average radius of tumor',
        'range': (6.981, 28.11),
        'unit': 'μm'
    },
    'area_mean': {
        'name': 'Area (Mean)',
        'description': 'Average area of tumor',
        'range': (143.5, 2501.0),
        'unit': 'μm²'
    }
}

# Top 9 features in order
TOP_FEATURES = [
    'area_worst', 'concave points_worst', 'concave points_mean',
    'radius_worst', 'concavity_mean', 'perimeter_worst',
    'perimeter_mean', 'radius_mean', 'area_mean'
]

# Title and description
st.markdown("<h1>🎗️ Breast Cancer Prediction System</h1>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; padding: 10px; background-color: white; border-radius: 10px; margin-bottom: 20px;'>
    <p style='font-size: 18px; color: #555;'>
        AI-powered tool for breast tumor classification using machine learning.<br>
        Enter the tumor measurements below to get an instant prediction.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 📊 About This App")
    st.info("""
    This application uses a **Random Forest Classifier** trained on the Breast Cancer Wisconsin Dataset.
    
    **Model Accuracy:** 97.36%
    
    **Features Used:** Top 9 most important features selected through feature importance analysis.
    """)
    
    st.markdown("### ⚠️ Important Note")
    st.warning("""
    This tool is for educational purposes only. 
    Always consult healthcare professionals for medical diagnosis.
    """)
    
    st.markdown("### 🎗️ Breast Cancer Facts")
    st.info("""
    - Early detection improves survival rates
    - Regular screening is important
    - 1 in 8 women will be diagnosed
    - Early detection saves lives
    """)

# Main content
tab1, tab2, tab3 = st.tabs(["🔬 Prediction", "📈 Feature Information", "ℹ️ About"])

with tab1:
    st.markdown("### Enter Tumor Measurements")
    
    if model is None:
        st.error("Cannot make predictions without the model. Please check the model file.")
    else:
        # Create input form
        col1, col2, col3 = st.columns(3)
        
        input_data = {}
        
        # Distribute inputs across columns
        for idx, feature in enumerate(TOP_FEATURES):
            info = FEATURE_INFO[feature]
            col = [col1, col2, col3][idx % 3]
            
            with col:
                st.markdown(f"**{info['name']}** {info['unit']}")
                input_data[feature] = st.number_input(
                    label=info['description'],
                    min_value=float(info['range'][0]),
                    max_value=float(info['range'][1]),
                    value=float(np.mean(info['range'])),
                    step=(info['range'][1] - info['range'][0]) / 100,
                    key=feature,
                    label_visibility="collapsed"
                )
                st.caption(f"Range: {info['range'][0]} - {info['range'][1]}")
        
        st.markdown("---")
        
        # Prediction button
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
        with col_btn2:
            predict_button = st.button("🔍 Predict", use_container_width=True, type="primary")
        
        if predict_button:
            # Prepare input data
            input_df = pd.DataFrame([input_data])
            
            # Make prediction
            prediction = model.predict(input_df)[0]
            prediction_proba = model.predict_proba(input_df)[0]
            
            # Display results
            st.markdown("### 📋 Prediction Results")
            
            if prediction == 0:
                st.markdown("""
                <div class='prediction-box benign'>
                    ✅ BENIGN (Non-Cancerous)
                </div>
                """, unsafe_allow_html=True)
                st.success("The tumor is predicted to be benign (non-cancerous).")
            else:
                st.markdown("""
                <div class='prediction-box malignant'>
                    ⚠️ MALIGNANT (Cancerous)
                </div>
                """, unsafe_allow_html=True)
                st.error("The tumor is predicted to be malignant (cancerous). Please consult a healthcare professional immediately.")
            
            # Probability gauge
            st.markdown("### 📊 Prediction Confidence")
            col_gauge1, col_gauge2 = st.columns(2)
            
            with col_gauge1:
                fig1 = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=prediction_proba[0] * 100,
                    title={'text': "Benign Probability"},
                    delta={'reference': 50},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#28a745"},
                        'steps': [
                            {'range': [0, 50], 'color': "#ffe6e6"},
                            {'range': [50, 100], 'color': "#e6ffe6"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                fig1.update_layout(height=300)
                st.plotly_chart(fig1, use_container_width=True)
            
            with col_gauge2:
                fig2 = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=prediction_proba[1] * 100,
                    title={'text': "Malignant Probability"},
                    delta={'reference': 50},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#dc3545"},
                        'steps': [
                            {'range': [0, 50], 'color': "#e6ffe6"},
                            {'range': [50, 100], 'color': "#ffe6e6"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                fig2.update_layout(height=300)
                st.plotly_chart(fig2, use_container_width=True)
            
            # Feature importance for this prediction
            st.markdown("### 🎯 Feature Impact Analysis")
            feature_values = list(input_data.values())
            feature_names = [FEATURE_INFO[f]['name'] for f in TOP_FEATURES]
            
            fig3 = go.Figure(data=[
                go.Bar(
                    x=feature_values,
                    y=feature_names,
                    orientation='h',
                    marker=dict(
                        color=feature_values,
                        colorscale='RdYlGn',
                        showscale=True
                    )
                )
            ])
            fig3.update_layout(
                title="Input Feature Values",
                xaxis_title="Value",
                yaxis_title="Feature",
                height=400
            )
            st.plotly_chart(fig3, use_container_width=True)

with tab2:
    st.markdown("### 📊 Feature Information")
    st.markdown("""
    The model uses the following 9 most important features for prediction. 
    These features were selected based on their contribution to the model's accuracy.
    """)
    
    for idx, feature in enumerate(TOP_FEATURES, 1):
        info = FEATURE_INFO[feature]
        with st.expander(f"{idx}. {info['name']} {info['unit']}"):
            st.markdown(f"""
            **Description:** {info['description']}
            
            **Normal Range:** {info['range'][0]} - {info['range'][1]} {info['unit']}
            
            **Importance Rank:** #{idx}
            """)
    
    # Feature importance visualization
    st.markdown("### 🏆 Feature Importance Ranking")
    importance_fig = go.Figure(data=[
        go.Bar(
            x=list(range(1, 10)),
            y=[FEATURE_INFO[f]['name'] for f in TOP_FEATURES],
            orientation='h',
            marker=dict(
                color=list(range(9, 0, -1)),
                colorscale='Viridis'
            )
        )
    ])
    importance_fig.update_layout(
        title="Top 9 Features by Importance",
        xaxis_title="Rank",
        yaxis_title="Feature",
        height=400
    )
    st.plotly_chart(importance_fig, use_container_width=True)

with tab3:
    st.markdown("### ℹ️ About This Project")
    
    col_about1, col_about2 = st.columns(2)
    
    with col_about1:
        st.markdown("""
        #### 🎯 Project Overview
        This breast cancer prediction system uses machine learning to classify tumors as benign or malignant 
        based on tumor measurements from fine needle aspirate (FNA) images.
        
        #### 🔬 Dataset
        - **Source:** Breast Cancer Wisconsin Dataset
        - **Samples:** 569 cases
        - **Classes:** Benign (357) and Malignant (212)
        
        #### 🤖 Model Details
        - **Algorithm:** Random Forest Classifier
        - **Features:** Top 9 most important features
        - **Train Accuracy:** 96.70%
        - **Test Accuracy:** 97.37%
        - **False Negatives:** 1 (very low!)
        """)
    
    with col_about2:
        st.markdown("""
        #### 📈 Performance Metrics
        - **Precision:** High accuracy in positive predictions
        - **Recall:** Excellent at detecting malignant cases
        - **AUC Score:** 0.99+ (near perfect classification)
        
        #### 🛠️ Technology Stack
        - Python, Scikit-learn
        - Random Forest Algorithm
        - SMOTE for class balancing
        - Feature importance analysis
        
        #### ⚠️ Disclaimer
        This tool is for educational and research purposes only. 
        It should NOT be used as a substitute for professional medical diagnosis. 
        Always consult qualified healthcare professionals for medical advice.
        """)
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 20px;'>
        <p style='color: #666;'>
            Made with ❤️ using Streamlit | Model trained with scikit-learn
        </p>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 10px;'>
    <small>
        🎗️ Supporting Breast Cancer Awareness | Early Detection Saves Lives
    </small>
</div>
""", unsafe_allow_html=True)
