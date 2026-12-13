"""Validated environmental prediction and transparent risk heuristics."""
import pandas as pd

from .data import CROP_TO_CODE, FEATURE_COLUMNS

SUPPORTED_CROPS = tuple(CROP_TO_CODE)


def assess_environment(model, crop: str, temperature: float,
                       humidity: float, soil_moisture: float) -> dict:
    """Return an experimental classifier prediction and simple risk indicator."""
    if crop not in CROP_TO_CODE:
        raise ValueError(f"Unsupported crop. Choose one of: {', '.join(SUPPORTED_CROPS)}")
    if not 10 <= float(temperature) <= 50:
        raise ValueError("Temperature must be between 10 and 50 °C.")
    if not 0 <= float(humidity) <= 100:
        raise ValueError("Humidity must be between 0 and 100%.")
    if not 0 <= float(soil_moisture) <= 100:
        raise ValueError("Soil moisture must be between 0 and 100%.")

    row = pd.DataFrame([{
        "Temperature": float(temperature),
        "Humidity": float(humidity),
        "Soil_Moisture": float(soil_moisture),
        "Crop_Enc": CROP_TO_CODE[crop],
    }], columns=FEATURE_COLUMNS)

    prediction = str(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0]
    confidence = float(max(probabilities)) * 100

    if humidity >= 85 and temperature >= 25:
        risk = "Elevated"
    elif humidity >= 75:
        risk = "Moderate"
    else:
        risk = "Lower"

    climate = "High humidity conditions" if humidity > 80 else "No high-humidity flag"
    return {
        "prediction": prediction,
        "risk": risk,
        "climate": climate,
        "confidence": confidence,
        "notice": "Experimental estimate from synthetic training data; not a field diagnosis.",
    }
