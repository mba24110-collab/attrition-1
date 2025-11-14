
import streamlit as st
import pickle, json, numpy as np, os

st.set_page_config(page_title='Prediction App', layout='centered')

st.title('Prediction App (Streamlit)')
st.markdown('This app loads `model.pkl` and `featurecolumn.json` and runs a prediction. '
            'If you previously had a Flask API, this Streamlit UI replaces it for Streamlit Cloud.')

MODEL_PATH = 'model.pkl'
FEATURES_PATH = 'featurecolumn.json'

# Load model
model = None
feature_columns = None

if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
    except Exception as e:
        st.error(f'Failed to load {MODEL_PATH}: {e}')
else:
    st.warning(f'{MODEL_PATH} not found. Upload or place your trained model in the app root.')

if os.path.exists(FEATURES_PATH):
    try:
        with open(FEATURES_PATH, 'r') as f:
            feature_columns = json.load(f)
    except Exception as e:
        st.error(f'Failed to load {FEATURES_PATH}: {e}')
else:
    st.warning(f'{FEATURES_PATH} not found. Upload a JSON list of feature column names.')

# Allow uploading replacements
st.sidebar.header("Uploads (optional)")
uploaded_model = st.sidebar.file_uploader("Upload model.pkl (pickle)", type=['pkl','pickle'])
uploaded_features = st.sidebar.file_uploader("Upload featurecolumn.json", type=['json'])

if uploaded_model is not None:
    try:
        model = pickle.load(uploaded_model)
        st.sidebar.success('Model loaded from upload.')
    except Exception as e:
        st.sidebar.error(f'Upload failed: {e}')

if uploaded_features is not None:
    try:
        feature_columns = json.load(uploaded_features)
        st.sidebar.success('Feature columns loaded from upload.')
    except Exception as e:
        st.sidebar.error(f'Upload failed: {e}')

if feature_columns is None:
    st.info('No feature columns available. Provide featurecolumn.json or upload one.')
    st.stop()

st.subheader('Input features')

user_inputs = {}
for feat in feature_columns:
    # Use number_input for numeric features; user can still paste numbers
    user_inputs[feat] = st.number_input(feat, value=0.0, format="%.5f")

if st.button('Predict'):
    if model is None:
        st.error('Model not loaded. Place model.pkl in the app root or upload one.')
    else:
        # Prepare data for prediction
        try:
            X = np.array([user_inputs[f] for f in feature_columns]).reshape(1, -1)
            # Try common predict methods
            if hasattr(model, 'predict'):
                pred = model.predict(X)
            elif isinstance(model, dict) and 'predict' in model:
                # support placeholder dict model created in demo
                pred = model['predict'](X)
            else:
                pred = f'Unsupported model object: {type(model)}'
            st.success('Prediction:')
            st.write(pred)
        except Exception as e:
            st.error(f'Prediction failed: {e}')

st.markdown('---')
st.write('Tips:')
st.write('- If your model expects scaled features, scale inputs before saving the model or include preprocessing in the model object.')
st.write('- For a production API (Flask/FastAPI), deploy to Render/Heroku/Railway instead of Streamlit Cloud.')
