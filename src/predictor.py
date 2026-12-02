
import os
import pickle
import pandas as pd
import numpy as np

# Cache loaded models
_MODEL_CACHE = {}

# Locate the main project directory
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")


def clean_key(key):
    """Normalize feature names."""

    return (
        str(key).lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(":", "")
        .replace("(", "")
        .replace(")", "")
        .replace("%", "")
    )


def load_prediction_artifacts(disease):
    """Load trained model, scaler and feature names."""

    disease = disease.lower().strip()

    if disease in _MODEL_CACHE:
        return _MODEL_CACHE[disease]

    model_path = os.path.join(
        MODEL_DIR, f"{disease}_model.pkl"
    )

    scaler_path = os.path.join(
        MODEL_DIR, f"{disease}_scaler.pkl"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Please run train_models.py first."
        )

    # Load model
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Load scaler if available
    scaler = None

    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

    # Obtain feature names
    if scaler is not None and hasattr(
        scaler, "feature_names_in_"
    ):
        features = list(scaler.feature_names_in_)

    elif hasattr(model, "feature_names_in_"):
        features = list(model.feature_names_in_)

    else:
        raise ValueError(
            f"Cannot determine input features for {disease}."
        )

    artifacts = {
        "model": model,
        "scaler": scaler,
        "features": features,
        "encoders": None
    }

    _MODEL_CACHE[disease] = artifacts

    return artifacts


def predict_disease(disease, raw_inputs):
    """
    Predict disease status and return risk percentage.

    Returns:
        prediction: 0 or 1
        risk_percentage: 0 to 100
    """

    # Load model artifacts
    artifacts = load_prediction_artifacts(disease)

    model = artifacts["model"]
    scaler = artifacts["scaler"]
    features = artifacts["features"]
    encoders = artifacts["encoders"]

    # Clean input keys
    clean_inputs = {}

    for key, value in raw_inputs.items():
        clean_inputs[clean_key(key)] = value

    # Common abbreviation mapping
    abbrev_map = {
        "cp": ["chest_pain", "cp"],
        "chestpaintype": ["chest_pain", "cp"],
        "trestbps": ["resting_bp", "restingbp", "bp", "blood_pressure"],
        "restingbp": ["trestbps", "bp", "blood_pressure"],
        "fbs": ["fasting_bs", "fastingbs"],
        "fastingbs": ["fbs"],
        "restecg": ["resting_ecg", "restingecg"],
        "restingecg": ["restecg"],
        "thalach": ["max_heart_rate", "max_hr", "maxhr", "heart_rate"],
        "maxhr": ["thalach", "max_heart_rate", "heart_rate"],
        "exang": ["exercise_angina", "exerciseangina"],
        "exerciseangina": ["exang"],
        "slope": ["st_slope", "stslope"],
        "st_slope": ["slope", "stslope"],
        "ca": ["ca_vessels"],
        "thal": ["thalassemia"],
        "alamine_aminotransferase": ["alt", "sgpt"],
        "aspartate_aminotransferase": ["ast", "sgot"],
        "total_protiens": ["total_proteins", "tp"],
        "albumin_and_globulin_ratio": ["ag_ratio", "ag"],
        "mdvpfohz": ["fo"],
        "mdvpfhihz": ["fhi"],
        "mdvpflohz": ["flo"],
        "jitter": ["jitter_percent"],
    }

    mapped_inputs = {}

    # Match raw inputs with model features
    for feature in features:

        feature_clean = clean_key(feature)

        # Exact match
        if feature_clean in clean_inputs:
            mapped_inputs[feature] = clean_inputs[feature_clean]
            continue

        matched_value = None

        # Abbreviation matching
        for abbreviation, aliases in abbrev_map.items():

            if feature_clean == abbreviation or abbreviation in feature_clean:

                for alias in aliases:
                    if alias in clean_inputs:
                        matched_value = clean_inputs[alias]
                        break

            if matched_value is not None:
                break

        if matched_value is not None:
            mapped_inputs[feature] = matched_value
            continue

        # Breast cancer worst-to-mean fallback
        if "worst" in feature_clean:

            mean_version = feature_clean.replace(
                "worst", "mean"
            )

            if mean_version in clean_inputs:
                mapped_inputs[feature] = clean_inputs[mean_version]
                continue

            mean_short = mean_version.replace("_mean", "")

            if mean_short in clean_inputs:
                mapped_inputs[feature] = clean_inputs[mean_short]
                continue

        # Partial matching
        found = False

        for key, value in clean_inputs.items():

            if key in feature_clean or feature_clean in key:
                mapped_inputs[feature] = value
                found = True
                break

        if found:
            continue

        # Default fallback for missing inputs
        if "gender" in feature_clean or "sex" in feature_clean:
            mapped_inputs[feature] = 1.0
        else:
            mapped_inputs[feature] = 0.0

    # Convert categorical inputs into numerical values
    for feature, value in mapped_inputs.items():

        if isinstance(value, str):

            value_clean = value.lower().strip()
            feature_clean = clean_key(feature)

            if feature_clean in ["sex", "gender"]:

                mapped_inputs[feature] = (
                    0.0 if "female" in value_clean else 1.0
                )

            elif feature_clean in ["cp", "chestpaintype"]:

                options = [
                    "typical angina",
                    "atypical angina",
                    "non-anginal pain",
                    "asymptomatic"
                ]

                index = next(
                    (
                        i for i, item in enumerate(options)
                        if item in value_clean
                    ),
                    0
                )

                mapped_inputs[feature] = float(index)

            elif feature_clean in ["fbs", "fastingbs"]:

                mapped_inputs[feature] = (
                    1.0 if (
                        "yes" in value_clean
                        or "true" in value_clean
                        or "> 120" in value_clean
                    ) else 0.0
                )

            elif feature_clean in ["restecg", "restingecg"]:

                options = [
                    "normal",
                    "st-t wave abnormality",
                    "lvh",
                    "left ventricular hypertrophy"
                ]

                index = next(
                    (
                        i for i, item in enumerate(options)
                        if item in value_clean
                    ),
                    0
                )

                mapped_inputs[feature] = float(
                    2 if index == 3 else index
                )

            elif feature_clean in ["exang", "exerciseangina"]:

                mapped_inputs[feature] = (
                    1.0 if (
                        "yes" in value_clean
                        or "true" in value_clean
                    ) else 0.0
                )

            elif feature_clean in ["slope", "st_slope"]:

                options = [
                    "upsloping",
                    "flat",
                    "downsloping"
                ]

                index = next(
                    (
                        i for i, item in enumerate(options)
                        if item in value_clean
                    ),
                    1
                )

                mapped_inputs[feature] = float(index + 1)

            elif feature_clean in ["thal", "thalassemia"]:

                options = [
                    "normal",
                    "fixed defect",
                    "reversible defect"
                ]

                index = next(
                    (
                        i for i, item in enumerate(options)
                        if item in value_clean
                    ),
                    1
                )

                mapped_inputs[feature] = float(index + 1)

            else:
                try:
                    mapped_inputs[feature] = float(value)
                except ValueError:
                    mapped_inputs[feature] = 0.0

    # Apply encoders if available
    if encoders:

        for column, encoder in encoders.items():

            if column in mapped_inputs:

                try:
                    value = str(mapped_inputs[column])

                    if value not in encoder.classes_:
                        value = encoder.classes_[0]

                    mapped_inputs[column] = int(
                        encoder.transform([value])[0]
                    )

                except Exception as error:
                    print(
                        f"Encoding error for {column}: {error}"
                    )
                    mapped_inputs[column] = 0

    # Create input DataFrame in training feature order
    input_df = pd.DataFrame(
        [[mapped_inputs[feature] for feature in features]],
        columns=features
    )

    # Scale input if scaler exists
    if scaler is not None:
        model_inputs = scaler.transform(input_df)
    else:
        model_inputs = input_df

    # Generate prediction
    prediction = int(
        model.predict(model_inputs)[0]
    )

    # Calculate probability
    if hasattr(model, "predict_proba"):

        probability = model.predict_proba(
            model_inputs
        )[0][1]

    elif hasattr(model, "decision_function"):

        decision = model.decision_function(
            model_inputs
        )[0]

        probability = 1 / (
            1 + np.exp(-decision)
        )

    else:
        probability = float(prediction)

    risk_percentage = round(
        float(probability) * 100, 2
    )

    return prediction, risk_percentage
