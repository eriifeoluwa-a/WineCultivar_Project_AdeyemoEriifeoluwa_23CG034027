"""
Wine Cultivar Classification Web Application
===========================================

A Streamlit-based interactive prediction system for wine cultivar classification.

This application:
1. Loads a pre-trained logistic regression model
2. Accepts user input for 6 wine chemical properties
3. Applies the same standardization used during training
4. Provides cultivar classification with domain-specific insights

Author: Adeyemo Erifeoluwa (23CG034027)
Framework: Streamlit (Python web framework for ML applications)
Model: Logistic Regression (multi-class classification)
"""

import streamlit as st
import joblib
import numpy as np
import logging
from typing import Tuple, List
import os

# Configure logging for application monitoring
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
# MODEL ARTIFACT LOADING AND INITIALIZATION
# ═══════════════════════════════════════════════════════════════

def initialize_ml_pipeline() -> Tuple:
    """
    Load serialized machine learning model and preprocessing scaler.
    
    This function retrieves the trained Logistic Regression model and the 
    StandardScaler fitted on training features. Both are critical for making
    consistent predictions on new data.
    
    Returns:
        Tuple[object, object]: (trained_model, feature_scaler)
    
    Raises:
        FileNotFoundError: If model or scaler files are missing
    """
    model_directory = 'model'
    model_filepath = os.path.join(model_directory, 'wine_cultivar_model.pkl')
    scaler_filepath = os.path.join(model_directory, 'scaler.pkl')
    
    try:
        logger.info(f"Loading model from: {model_filepath}")
        trained_cultivar_model = joblib.load(model_filepath)
        
        logger.info(f"Loading scaler from: {scaler_filepath}")
        feature_standardizer = joblib.load(scaler_filepath)
        
        logger.info("✓ ML pipeline initialized successfully")
        return trained_cultivar_model, feature_standardizer
        
    except FileNotFoundError as e:
        error_message = (
            f"Critical Error: Required ML artifacts not found!\n\n"
            f"Expected locations:\n"
            f"  • Model: {model_filepath}\n"
            f"  • Scaler: {scaler_filepath}\n\n"
            f"Please ensure these files exist in the 'model/' directory.\n"
            f"Error: {str(e)}"
        )
        logger.error(error_message)
        st.error(error_message)
        st.stop()


# Initialize model and scaler once at app startup
try:
    cultivar_model, feature_scaler = initialize_ml_pipeline()
except Exception as e:
    st.error(f"Failed to initialize ML pipeline: {str(e)}")
    st.stop()



# ═══════════════════════════════════════════════════════════════
# USER INTERFACE CONFIGURATION
# ═══════════════════════════════════════════════════════════════

# Set page configuration for better visual presentation
st.set_page_config(
    page_title="Wine Cultivar Classifier",
    page_icon="🍷",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Application title and description
st.title("🍷 Wine Cultivar Classification Engine")
st.markdown("""
This intelligent system analyzes chemical properties of wine samples to 
predict their cultivar origin. The underlying model was trained using a 
Logistic Regression algorithm on 178 wine samples with carefully selected 
discriminative features.
""")

# ═══════════════════════════════════════════════════════════════
# FEATURE MANAGEMENT AND METADATA
# ═══════════════════════════════════════════════════════════════

# Define features with domain context
# CRITICAL: Order must match training data order exactly
WINE_CHEMICAL_FEATURES = {
    "Flavanoids": {
        "description": "Polyphenolic compound concentration",
        "unit": "mg/L",
        "typical_range": (0.3, 5.0),
        "role": "Contributes to color, taste, and antioxidant properties"
    },
    "Proline": {
        "description": "Amino acid concentration indicator",
        "unit": "mg/L",
        "typical_range": (300, 1700),
        "role": "Correlates with wine quality and cultivar distinction"
    },
    "OD280/OD315 of diluted wines": {
        "description": "UV absorption spectral ratio",
        "unit": "ratio",
        "typical_range": (1.2, 4.0),
        "role": "Indicates phenolic content and oxidation level"
    },
    "Color Intensity": {
        "description": "Chromatic saturation measurement",
        "unit": "absorbance",
        "typical_range": (1.0, 13.0),
        "role": "Direct indicator of pigment concentration"
    },
    "Alcohol": {
        "description": "Ethanol content by volume",
        "unit": "% ABV",
        "typical_range": (11.0, 15.0),
        "role": "Primary differentiator between cultivars"
    },
    "Malic Acid": {
        "description": "Organic acid affecting flavor",
        "unit": "g/L",
        "typical_range": (0.7, 5.8),
        "role": "Influences tartness and stability"
    }
}

feature_names_ordered = list(WINE_CHEMICAL_FEATURES.keys())
logger.info(f"Feature set: {feature_names_ordered}")

# Display feature information
with st.expander("📊 Feature Definitions", expanded=False):
    for feature, metadata in WINE_CHEMICAL_FEATURES.items():
        st.write(f"**{feature}**")
        st.write(f"- *Description*: {metadata['description']}")
        st.write(f"- *Unit*: {metadata['unit']}")
        st.write(f"- *Typical Range*: {metadata['typical_range']}")
        st.write(f"- *Role*: {metadata['role']}")
        st.write("")

# ═══════════════════════════════════════════════════════════════
# USER INPUT COLLECTION
# ═══════════════════════════════════════════════════════════════

st.markdown("### Step 1: Enter Wine Chemical Properties")
st.markdown("Provide measurements for all 6 features below:")

# Create organized input interface
input_container = st.container()
user_feature_values = []

with input_container:
    cols = st.columns(2)  # Two-column layout for better UX
    
    for idx, feature_name in enumerate(feature_names_ordered):
        feature_info = WINE_CHEMICAL_FEATURES[feature_name]
        col = cols[idx % 2]
        
        with col:
            st.write(f"**{feature_name}**")
            st.caption(f"{feature_info['description']} ({feature_info['unit']})")
            
            feature_value = st.number_input(
                label=f"{feature_name} value",
                label_visibility="collapsed",
                min_value=0.0,
                step=0.01,
                format="%.4f",
                help=(
                    f"Typical range: {feature_info['typical_range']}\n"
                    f"{feature_info['role']}"
                )
            )
            user_feature_values.append(feature_value)

logger.info(f"User inputs received: {user_feature_values}")


# ═══════════════════════════════════════════════════════════════
# PREDICTION LOGIC AND INFERENCE
# ═══════════════════════════════════════════════════════════════

def validate_user_inputs(feature_array: List[float]) -> bool:
    """
    Validate that user-provided feature values are reasonable.
    
    Checks:
    1. All 6 features are provided
    2. Not all values are zero (unrealistic scenario)
    3. Values are within reasonable bounds
    
    Args:
        feature_array: List of feature values from user input
    
    Returns:
        bool: True if valid, False otherwise
    """
    if len(feature_array) != 6:
        logger.warning("Invalid number of features provided")
        return False
    
    if all(val == 0 for val in feature_array):
        logger.warning("All feature values are zero")
        return False
    
    # Check for reasonable ranges (loose bounds)
    if any(val < 0 or val > 1000 for val in feature_array):
        logger.warning(f"Feature values outside expected range: {feature_array}")
        return False
    
    return True


def make_cultivar_prediction(raw_features: List[float]) -> dict:
    """
    Execute the complete prediction pipeline.
    
    Process:
    1. Receive raw feature values from user
    2. Apply feature standardization (using fitted scaler)
    3. Feed standardized features to trained model
    4. Extract prediction and confidence scores
    5. Return results
    
    Args:
        raw_features: Raw feature values as provided by user
    
    Returns:
        dict: Contains cultivar_class, confidence, probabilities, and interpretations
    """
    try:
        # Convert to numpy array with correct shape for sklearn
        feature_matrix = np.array([raw_features])  # shape (1, 6)
        logger.info(f"Feature matrix shape: {feature_matrix.shape}")
        
        # Apply standardization transformation (standardize to mean=0, std=1)
        standardized_features = feature_scaler.transform(feature_matrix)
        logger.info("Features standardized successfully")
        
        # Generate prediction using trained model
        predicted_class = cultivar_model.predict(standardized_features)[0]  # 0, 1, or 2
        
        # Get probability estimates for all classes
        class_probabilities = cultivar_model.predict_proba(standardized_features)[0]
        max_probability = np.max(class_probabilities)
        
        # Convert 0-indexed class to 1-indexed for user display
        displayed_cultivar = int(predicted_class) + 1
        
        logger.info(f"Prediction: Cultivar {displayed_cultivar}, Confidence: {max_probability:.4f}")
        
        return {
            'predicted_class': int(predicted_class),
            'display_cultivar': displayed_cultivar,
            'confidence': float(max_probability),
            'probabilities': {
                f'Cultivar {i+1}': float(prob) 
                for i, prob in enumerate(class_probabilities)
            },
            'success': True
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return {
            'success': False,
            'error': str(e)
        }


def get_cultivar_profile(cultivar_number: int) -> dict:
    """
    Return domain-specific profile information for predicted cultivar.
    
    Provides helpful context to users about wine characteristics
    based on the predicted cultivar classification.
    
    Args:
        cultivar_number: Predicted cultivar (1, 2, or 3)
    
    Returns:
        dict: Profile information including profile_name and description
    """
    cultivar_profiles = {
        1: {
            'profile_name': 'Bold & Structured',
            'description': 'This cultivar typically exhibits strong tannin structure, deep color intensity, and higher alcohol content. Characteristics align with full-bodied red wines.',
            'color': '🔴',
            'example_profile': 'Cabernet Sauvignon-like'
        },
        2: {
            'profile_name': 'Aromatic & Balanced',
            'description': 'This cultivar shows balanced acidity with aromatic complexity. Features moderate alcohol and good aging potential with subtle phenolic contributions.',
            'color': '🟡',
            'example_profile': 'Riesling-like'
        },
        3: {
            'profile_name': 'Elegant & Refined',
            'description': 'This cultivar demonstrates elegant phenolic expression with moderate intensity. Typically shows good balance between fruit characteristics and structural elements.',
            'color': '🟤',
            'example_profile': 'Pinot Noir-like'
        }
    }
    
    return cultivar_profiles.get(
        cultivar_number, 
        {'profile_name': 'Unknown', 'description': 'Unable to determine profile'}
    )


# Prediction trigger
st.markdown("### Step 2: Generate Prediction")

col1, col2 = st.columns([3, 1])

with col1:
    st.write("Click the button below to classify the wine cultivar based on the entered properties.")

with col2:
    predict_button_clicked = st.button(
        "🔮 Predict Cultivar",
        type="primary",
        use_container_width=True
    )

# ═══════════════════════════════════════════════════════════════
# RESULT DISPLAY AND INTERPRETATION
# ═══════════════════════════════════════════════════════════════

if predict_button_clicked:
    logger.info("Prediction button clicked")
    
    # Validate inputs before prediction
    if not validate_user_inputs(user_feature_values):
        st.error(
            "❌ Invalid Input\n\n"
            "Please ensure:\n"
            "• All 6 features have realistic values\n"
            "• At least one feature is non-zero\n"
            "• Values are within reasonable ranges"
        )
        logger.warning("Input validation failed")
    else:
        # Execute prediction
        prediction_result = make_cultivar_prediction(user_feature_values)
        
        if prediction_result['success']:
            predicted_cultivar_num = prediction_result['display_cultivar']
            confidence_score = prediction_result['confidence']
            probability_dist = prediction_result['probabilities']
            
            # Main result display
            st.success(f"✓ Prediction Complete")
            
            # Result card with prominent styling
            result_col1, result_col2 = st.columns([2, 1])
            
            with result_col1:
                cultivar_profile = get_cultivar_profile(predicted_cultivar_num)
                st.markdown(f"""
                ## {cultivar_profile['color']} Predicted Cultivar: **{predicted_cultivar_num}**
                
                **Profile**: {cultivar_profile['profile_name']}
                
                {cultivar_profile['description']}
                """)
            
            with result_col2:
                st.metric(
                    label="Confidence Score",
                    value=f"{confidence_score:.2%}",
                    delta="High" if confidence_score > 0.8 else "Moderate" if confidence_score > 0.6 else "Low"
                )
            
            # Detailed probability breakdown
            st.markdown("### Probability Distribution Across All Cultivars")
            
            prob_cols = st.columns(3)
            for idx, (cultivar_label, prob_value) in enumerate(probability_dist.items()):
                with prob_cols[idx]:
                    st.progress(
                        value=prob_value,
                        text=f"{cultivar_label}: {prob_value:.1%}"
                    )
            
            # Display key characteristics
            st.markdown("### Key Indicators for This Classification")
            
            indicator_cols = st.columns(3)
            indicators = [
                ("📈 Color Intensity", user_feature_values[3], "Strong" if user_feature_values[3] > 7 else "Moderate"),
                ("🍇 Alcohol %", user_feature_values[4], "High" if user_feature_values[4] > 13 else "Moderate"),
                ("🌿 Phenolics", user_feature_values[0], "Strong" if user_feature_values[0] > 2 else "Moderate")
            ]
            
            for idx, (label, value, assessment) in enumerate(indicators):
                with indicator_cols[idx]:
                    st.write(f"{label}")
                    st.metric(label="Value", value=f"{value:.2f}", delta=assessment, label_visibility="collapsed")
            
            logger.info(f"Prediction successful: Cultivar {predicted_cultivar_num}")
            
        else:
            st.error(f"❌ Prediction Error: {prediction_result['error']}")
            logger.error(f"Prediction failed: {prediction_result['error']}")


# ═══════════════════════════════════════════════════════════════
# FOOTER AND ADDITIONAL INFORMATION
# ═══════════════════════════════════════════════════════════════

st.markdown("---")

footer_info = """
### About This Application

**Technology Stack:**
- **Framework**: Streamlit (Interactive Python web applications)
- **ML Algorithm**: Logistic Regression (Multi-class classification)
- **Features**: 6 selected chemical properties
- **Training Dataset**: 178 wine samples with 3 cultivar classes
- **Preprocessing**: StandardScaler (feature normalization)

**Project Details:**
- **Author**: Adeyemo Erifeoluwa
- **Student ID**: 23CG034027
- **Model Type**: Multi-class Logistic Regression
- **Number of Features**: 6
- **Number of Classes**: 3 (Wine Cultivars)

**Disclaimer:**
This model provides probabilistic classifications based on chemical properties alone. 
Actual wine cultivar determination should incorporate additional factors including 
sensory evaluation, geographical origin, and production methods.
"""

st.markdown(footer_info)

# Application performance metrics
with st.expander("📊 Model Information", expanded=False):
    st.write("""
    **Model Architecture:**
    - Multi-class Logistic Regression (One-vs-Rest strategy)
    - Solver: LBFGS
    - Regularization: L2 (default)
    
    **Training Configuration:**
    - Train/Test Split: 80/20
    - Feature Scaling: StandardScaler
    - Random Seed: 42 (for reproducibility)
    
    **Input Features (in order):**
    1. Flavanoids
    2. Proline
    3. OD280/OD315 of diluted wines
    4. Color Intensity
    5. Alcohol
    6. Malic Acid
    """)

logger.info("Application interface rendered successfully")