import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

# Page configuration
st.set_page_config(
    page_title="MNIST Digit Recognition",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        margin: 20px 0;
    }
    .canvas-container {
        background: white;
        padding: 20px;
        border-radius: 20px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    .info-box {
        background: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border-radius: 12px;
        padding: 12px;
        font-size: 18px;
        border: none;
        transition: transform 0.2s;
    }
    .stButton>button:hover {
        transform: scale(1.05);
    }
    h1 {
        color: #667eea;
        text-align: center;
        font-size: 3em;
        margin-bottom: 10px;
    }
    h2, h3 {
        color: #667eea;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model(model_path):
    """Load the trained model"""
    try:
        model = tf.keras.models.load_model(r"C:\Users\HANZALAH\OneDrive\Desktop\Text_Classifier\handwritten_digit_model.keras")
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

def preprocess_image(image_data):
    """Preprocess the canvas image to match MNIST format"""
    # Convert to grayscale
    grayscale = np.mean(image_data[:, :, :3], axis=2)
    
    # Invert colors (MNIST has white digits on black background)
    inverted = 255 - grayscale
    
    # Resize to 28x28
    img_pil = Image.fromarray(inverted.astype('uint8'))
    img_resized = img_pil.resize((28, 28), Image.LANCZOS)
    img_array = np.array(img_resized)
    
    # Normalize (0-255 to 0-1)
    normalized = img_array / 255.0
    
    # Reshape for model input
    final = normalized.reshape(1, 28, 28, 1)
    
    return final, img_array

def main():
    # Header
    st.markdown("# 🔢 MNIST Digit Recognition")
    st.markdown("<p style='text-align: center; color: #666; font-size: 1.2em;'>Draw a digit and watch AI recognize it instantly!</p>", unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        model_path = st.text_input(
            "Model Path", 
            value="handwritten_digit_model.keras",
            help="Path to your trained model file (.keras or .h5)"
        )
        
        st.markdown("---")
        st.markdown("## 🎨 Canvas Settings")
        stroke_width = st.slider("Pen Size", 5, 50, 20, help="Adjust the thickness of your drawing")
        
        st.markdown("---")
        st.markdown("## 📖 Instructions")
        st.info("""
        1️⃣ Draw a digit (0-9) on the canvas
        
        2️⃣ Click **Predict** to see the result
        
        3️⃣ Click **Clear** to draw again
        
        💡 **Tip:** Draw clearly and center your digit for best results!
        """)
        
        st.markdown("---")
        st.markdown("## 🧠 About")
        st.success("""
        This app uses a **Convolutional Neural Network (CNN)** trained on 60,000 handwritten digits from the MNIST dataset.
        
        **Accuracy:** ~99%
        """)
    
    # Load model
    model = load_model(model_path)
    
    if model is None:
        st.error("⚠️ Please ensure your model file exists at the specified path!")
        st.stop()
    
    # Main content area
    col1, col2 = st.columns([1.2, 1], gap="large")
    
    with col1:
        st.markdown('<div class="canvas-container">', unsafe_allow_html=True)
        st.markdown("### ✏️ Draw Your Digit Here")
        
        # Create canvas
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 1)",
            stroke_width=stroke_width,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=350,
            width=350,
            drawing_mode="freedraw",
            key="canvas",
        )
        
        # Buttons
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            predict_button = st.button("🎯 Predict", use_container_width=True)
        with col_btn2:
            if st.button("🗑️ Clear Canvas", use_container_width=True):
                st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 🎯 Prediction Results")
        
        if predict_button and canvas_result.image_data is not None:
            img_data = canvas_result.image_data
            
            # Check if canvas is empty
            if np.sum(img_data[:, :, :3]) == img_data[:, :, :3].size * 255:
                st.warning("⚠️ Please draw a digit first!")
            else:
                # Preprocess image
                processed_img, display_img = preprocess_image(img_data)
                
                # Show preprocessed image
                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.markdown("#### 🔍 Preprocessed Image")
                st.image(display_img, caption="28x28 grayscale", width=120)
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Make prediction
                with st.spinner("🤔 Analyzing..."):
                    prediction = model.predict(processed_img, verbose=0)
                    predicted_digit = np.argmax(prediction[0])
                    confidence = np.max(prediction[0]) * 100
                
                # Display main prediction
                st.markdown(f"""
                <div class="prediction-card">
                    <h2 style='margin: 0; color: white;'>Predicted Digit</h2>
                    <h1 style='font-size: 100px; margin: 20px 0; color: white;'>{predicted_digit}</h1>
                    <h3 style='margin: 0; color: white;'>Confidence: {confidence:.1f}%</h3>
                </div>
                """, unsafe_allow_html=True)
                
                # Probability distribution
                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.markdown("#### 📊 Probability Distribution")
                
                # Create bar chart data
                prob_dict = {f'{i}': prediction[0][i] * 100 for i in range(10)}
                st.bar_chart(prob_dict)
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Detailed probabilities
                with st.expander("📋 View Detailed Probabilities"):
                    for i in range(10):
                        prob = prediction[0][i] * 100
                        col_a, col_b = st.columns([3, 1])
                        with col_a:
                            # Create a visual bar using markdown
                            bar_length = int(prob / 2)  # Scale to 50 chars max
                            bar = "█" * bar_length
                            st.markdown(f"**Digit {i}:** {bar}")
                        with col_b:
                            st.markdown(f"**{prob:.2f}%**")
        
        else:
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.info("👈 Draw a digit on the canvas and click **Predict** to see the magic!")
            
            st.markdown("#### 💡 Tips for Best Results:")
            st.markdown("""
            - Draw **large and centered**
            - Use **clear, bold strokes**
            - Make digits **recognizable**
            - Avoid extra marks or scribbles
            """)
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("<p style='text-align: center; color: #666;'>Built with ❤️ using Streamlit & TensorFlow</p>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()