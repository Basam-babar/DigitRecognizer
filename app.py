import streamlit as st
from PIL import Image
import numpy as np
from tensorflow import keras


st.set_page_config(
    page_title="Digit Recognizer",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.main {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
}

.hero {
    padding: 2.5rem 2rem;
    border-radius: 20px;
    background: linear-gradient(120deg, #6a11cb 0%, #2575fc 100%);
    text-align: center;
    margin-bottom: 2rem;
    animation: fadeInDown 0.8s ease-out;
    box-shadow: 0 10px 30px rgba(0,0,0,0.3);
}

.hero h1 {
    color: white;
    font-size: 2.6rem;
    font-weight: 700;
    margin-bottom: 0.4rem;
}

.hero p {
    color: rgba(255,255,255,0.85);
    font-size: 1.05rem;
    font-weight: 300;
}

.card {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 1.8rem;
    backdrop-filter: blur(10px);
    animation: fadeInUp 0.6s ease-out;
    margin-bottom: 1.2rem;
}

.result-digit {
    font-size: 5rem;
    font-weight: 700;
    text-align: center;
    background: linear-gradient(120deg, #f7971e, #ffd200);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: popIn 0.5s cubic-bezier(0.26, 1.36, 0.48, 1);
}

.result-label {
    text-align: center;
    color: rgba(255,255,255,0.7);
    font-size: 1rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: -0.5rem;
}

.prob-row {
    display: flex;
    align-items: center;
    margin-bottom: 6px;
    animation: slideIn 0.5s ease-out;
}

.prob-label {
    width: 24px;
    color: rgba(255,255,255,0.85);
    font-weight: 600;
}

.prob-track {
    flex-grow: 1;
    background: rgba(255,255,255,0.08);
    border-radius: 8px;
    height: 18px;
    margin: 0 10px;
    overflow: hidden;
}

.prob-fill {
    height: 100%;
    border-radius: 8px;
    background: linear-gradient(90deg, #2575fc, #6a11cb);
    transition: width 1s ease-in-out;
}

.prob-fill.top {
    background: linear-gradient(90deg, #f7971e, #ffd200);
}

.prob-value {
    width: 50px;
    color: rgba(255,255,255,0.7);
    font-size: 0.85rem;
    text-align: right;
}

@keyframes fadeInDown {
    from { opacity: 0; transform: translateY(-20px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes popIn {
    0% { opacity: 0; transform: scale(0.5); }
    100% { opacity: 1; transform: scale(1); }
}

@keyframes slideIn {
    from { opacity: 0; transform: translateX(-15px); }
    to { opacity: 1; transform: translateX(0); }
}

.stButton>button {
    background: linear-gradient(120deg, #6a11cb 0%, #2575fc 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-weight: 600;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(106, 17, 203, 0.4);
}

section[data-testid="stSidebar"] {
    background: rgba(15, 12, 41, 0.95);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return keras.models.load_model("models/digit_recognizer_cnn.keras")


def preprocess_image(uploaded_image):
    image = uploaded_image.convert("L")
    image = image.resize((28, 28))
    image_array = np.array(image)

    if image_array.mean() > 127:
        image_array = 255 - image_array

    image_array = image_array / 255.0
    image_array = image_array.reshape(1, 28, 28, 1)
    return image_array


def render_probability_bars(predictions):
    top_index = int(np.argmax(predictions))
    rows = ""
    for digit in range(10):
        probability = float(predictions[digit])
        percentage = probability * 100
        fill_class = "prob-fill top" if digit == top_index else "prob-fill"
        rows += f"""
        <div class="prob-row" style="animation-delay: {digit * 0.05}s">
            <div class="prob-label">{digit}</div>
            <div class="prob-track">
                <div class="{fill_class}" style="width: {percentage}%;"></div>
            </div>
            <div class="prob-value">{percentage:.1f}%</div>
        </div>
        """
    st.markdown(rows, unsafe_allow_html=True)


with st.sidebar:
    st.markdown("### 🧠 About This Project")
    st.write(
        "A convolutional neural network trained on the MNIST dataset "
        "to recognize handwritten digits from 0 to 9."
    )
    st.markdown("---")
    st.markdown("### 📊 Model Performance")
    st.metric("Validation Accuracy", "98.8%")
    st.markdown("---")
    st.markdown("### 🛠️ How It Works")
    st.write(
        "1. Upload an image of a handwritten digit\n"
        "2. The image is converted to grayscale and resized to 28x28\n"
        "3. The CNN analyzes pixel patterns\n"
        "4. You get a prediction with a confidence score for every digit"
    )

st.markdown(
    """
    <div class="hero">
        <h1>🔢 Handwritten Digit Recognizer</h1>
        <p>Upload a handwritten digit and watch a neural network read it in real time</p>
    </div>
    """,
    unsafe_allow_html=True
)

tab_predict, tab_about = st.tabs(["🔮 Predict", "📖 About the Model"])

with tab_predict:
    try:
        model = load_model()
        model_loaded = True
    except Exception as error:
        model_loaded = False
        st.error(f"Could not load the model: {error}")

    if model_loaded:
        col_upload, col_result = st.columns([1, 1], gap="large")

        with col_upload:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("#### Upload an Image")
            uploaded_file = st.file_uploader(
                "Choose a PNG or JPG file",
                type=["png", "jpg", "jpeg"],
                label_visibility="collapsed"
            )

            if uploaded_file is not None:
                try:
                    image = Image.open(uploaded_file)
                    st.image(image, caption="Uploaded image", width=220)
                    predict_clicked = st.button("Predict Digit", use_container_width=True)
                except Exception as error:
                    st.error(f"That file could not be read as an image: {error}")
                    predict_clicked = False
            else:
                st.info("Drop an image above to get started")
                predict_clicked = False

            st.markdown('</div>', unsafe_allow_html=True)

        with col_result:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("#### Prediction")

            if uploaded_file is not None and predict_clicked:
                try:
                    with st.spinner("Analyzing strokes and curves..."):
                        processed = preprocess_image(image)
                        predictions = model.predict(processed, verbose=0)[0]
                        predicted_digit = int(np.argmax(predictions))
                        confidence = float(np.max(predictions))

                    st.markdown('<p class="result-label">Predicted Digit</p>', unsafe_allow_html=True)
                    st.markdown(f'<p class="result-digit">{predicted_digit}</p>', unsafe_allow_html=True)
                    st.markdown(
                        f'<p style="text-align:center; color:rgba(255,255,255,0.7);">'
                        f'{confidence:.1%} confidence</p>',
                        unsafe_allow_html=True
                    )
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("##### Confidence Across All Digits")
                    render_probability_bars(predictions)

                except Exception as error:
                    st.error(f"Something went wrong during prediction: {error}")
            else:
                st.markdown(
                    '<p style="color:rgba(255,255,255,0.5); text-align:center; padding:3rem 0;">'
                    'Your prediction will appear here</p>',
                    unsafe_allow_html=True
                )

            st.markdown('</div>', unsafe_allow_html=True)

with tab_about:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### How This Model Was Built")
    st.write(
        "This project compares six different approaches to handwritten digit "
        "recognition, trained and evaluated on the MNIST dataset of 42,000 labeled images."
    )

    comparison_data = {
        "Model": ["Logistic Regression", "Random Forest", "KNN", "SVM", "MLP", "CNN (deployed)"],
        "Validation Accuracy": ["91.9%", "96.3%", "96.5%", "97.3%", "97.5%", "98.8%"]
    }
    st.table(comparison_data)

    st.write(
        "The convolutional neural network was ultimately selected because it "
        "explicitly accounts for spatial relationships between pixels, which "
        "classical models and simpler networks cannot capture as effectively."
    )
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown(
    """
    <p style="text-align:center; color:rgba(255,255,255,0.3); margin-top:2rem; font-size:0.85rem;">
        Built with TensorFlow, scikit-learn, and Streamlit
    </p>
    """,
    unsafe_allow_html=True
)