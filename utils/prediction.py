import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
# 1. ENCODE USER INPUT
# ─────────────────────────────────────────────

def encode_user_input(user_input: dict, encoders: dict, feature_names: list):
    """
    Encodes a single user input dictionary using the saved LabelEncoders
    from preprocessing.

    Parameters:
    - user_input: dict of { column_name: value } from the Streamlit form
    - encoders: dict of { column_name: LabelEncoder } from preprocessing
    - feature_names: list of feature column names in the correct order

    Returns:
    - A 2D numpy array ready for model prediction (1 row)
    - An error message string if encoding fails, else None
    """
    encoded_row = {}

    for col in feature_names:
        value = user_input.get(col)

        if value is None:
            return None, f"Missing value for column: '{col}'"

        # If this column has an encoder, transform the value
        if col in encoders:
            le = encoders[col]
            if value not in le.classes_:
                return None, (
                    f"Unknown value '{value}' for column '{col}'. "
                    f"Expected one of: {list(le.classes_)}"
                )
            encoded_row[col] = le.transform([value])[0]
        else:
            # Numeric column — use as-is
            try:
                encoded_row[col] = float(value)
            except ValueError:
                return None, f"Invalid numeric value '{value}' for column '{col}'"

    # Build as DataFrame to preserve column order
    input_df = pd.DataFrame([encoded_row])[feature_names]
    return input_df.values, None


# ─────────────────────────────────────────────
# 2. SCALE USER INPUT
# ─────────────────────────────────────────────

def scale_user_input(input_array, scaler):
    """
    Scales the encoded user input using the fitted StandardScaler
    from preprocessing. Must use transform() — never fit_transform() —
    to apply the same scale learned from the training data.

    Returns the scaled input array.
    """
    return scaler.transform(input_array)


# ─────────────────────────────────────────────
# 3. DECODE PREDICTION LABEL
# ─────────────────────────────────────────────

def decode_prediction(prediction: int, encoder, target_column="demand_level"):
    """
    Converts a numeric prediction back to the original class label.
    e.g., 0 → "High", 1 → "Low", 2 → "Medium"

    Returns the human-readable label string.
    """
    return encoder.inverse_transform([prediction])[0]


# ─────────────────────────────────────────────
# 4. PREDICT WITH ALL MODELS
# ─────────────────────────────────────────────

def predict_all_models(
    user_input: dict,
    trained_models: dict,
    encoders: dict,
    scaler,
    feature_names: list,
    target_column="demand_level",
):
    """
    Full prediction pipeline for a single user input.

    Steps:
    1. Encode the user input using saved LabelEncoders
    2. Scale using the saved StandardScaler
    3. Run predictions using all 3 trained models
    4. Decode numeric predictions back to class labels

    Parameters:
    - user_input: dict from Streamlit form inputs
    - trained_models: dict of { "KNN": model, "SVM": model, "ANN": model }
    - encoders: dict of LabelEncoders from preprocessing
    - scaler: fitted StandardScaler from preprocessing
    - feature_names: list of feature column names
    - target_column: name of the target column (default: "demand_level")

    Returns:
    - predictions: dict of { model_name: predicted_label }
    - error: error message string if something went wrong, else None
    """

    # Step 1 — Encode input
    input_array, error = encode_user_input(user_input, encoders, feature_names)
    if error:
        return None, error

    # Step 2 — Scale input
    input_scaled = scale_user_input(input_array, scaler)

    # Step 3 & 4 — Predict and decode for each model
    target_encoder = encoders.get(target_column)
    predictions = {}

    for model_name, model in trained_models.items():
        raw_pred = model.predict(input_scaled)[0]

        if target_encoder is not None:
            label = decode_prediction(int(raw_pred), target_encoder, target_column)
        else:
            label = str(raw_pred)

        predictions[model_name] = label

    return predictions, None


# ─────────────────────────────────────────────
# 5. PREDICTION CONFIDENCE (OPTIONAL DISPLAY)
# ─────────────────────────────────────────────

def predict_confidence(
    user_input: dict,
    trained_models: dict,
    encoders: dict,
    scaler,
    feature_names: list,
    target_column="demand_level",
):
    """
    Returns prediction probabilities for each class from all 3 models.
    All three models support predict_proba (SVM has probability=True).

    Returns:
    - confidence_data: dict of {
        model_name: { class_label: probability_percent }
      }
    - error: error string if something went wrong, else None
    """

    # Encode and scale input
    input_array, error = encode_user_input(user_input, encoders, feature_names)
    if error:
        return None, error

    input_scaled = scale_user_input(input_array, scaler)

    target_encoder = encoders.get(target_column)
    confidence_data = {}

    for model_name, model in trained_models.items():
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_scaled)[0]
            class_labels = (
                target_encoder.inverse_transform(np.arange(len(proba)))
                if target_encoder else [str(i) for i in range(len(proba))]
            )
            confidence_data[model_name] = {
                label: round(float(prob) * 100, 2)
                for label, prob in zip(class_labels, proba)
            }
        else:
            confidence_data[model_name] = {}

    return confidence_data, None