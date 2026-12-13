"""Synthetic demonstration dataset generation.

This module does not load or represent real field observations.
"""
import numpy as np
import pandas as pd

CROP_TO_CODE = {
    "Tomato": 0,
    "Potato": 1,
    "Rice": 2,
    "Cotton": 3,
    "Mango": 4,
}

DISEASE_PROFILES = [
    {"name": "Healthy", "temp": (20, 25), "humidity": (40, 60), "moisture": (30, 50), "crop": "Tomato"},
    {"name": "Early Blight", "temp": (24, 29), "humidity": (80, 95), "moisture": (60, 80), "crop": "Tomato"},
    {"name": "Late Blight", "temp": (15, 22), "humidity": (90, 100), "moisture": (70, 90), "crop": "Potato"},
    {"name": "Leaf Spot", "temp": (25, 32), "humidity": (75, 85), "moisture": (50, 70), "crop": "Rice"},
    {"name": "Brown Spot", "temp": (25, 30), "humidity": (85, 100), "moisture": (80, 95), "crop": "Rice"},
    {"name": "Leaf Curl", "temp": (28, 35), "humidity": (30, 50), "moisture": (20, 40), "crop": "Cotton"},
    {"name": "Anthracnose", "temp": (24, 30), "humidity": (80, 95), "moisture": (60, 85), "crop": "Mango"},
]

FEATURE_COLUMNS = ["Temperature", "Humidity", "Soil_Moisture", "Crop_Enc"]


def generate_disease_data(n: int = 1500, random_state: int = 42) -> pd.DataFrame:
    """Generate reproducible synthetic records for the demonstration model."""
    if n <= 0:
        raise ValueError("n must be greater than zero")

    rng = np.random.default_rng(random_state)
    selected = rng.integers(0, len(DISEASE_PROFILES), size=n)
    rows = []

    for profile_index in selected:
        profile = DISEASE_PROFILES[int(profile_index)]
        rows.append({
            "Temperature": rng.uniform(*profile["temp"]),
            "Humidity": rng.uniform(*profile["humidity"]),
            "Soil_Moisture": rng.uniform(*profile["moisture"]),
            "Crop_Type": profile["crop"],
            "Label": profile["name"],
        })

    frame = pd.DataFrame(rows)
    frame["Crop_Enc"] = frame["Crop_Type"].map(CROP_TO_CODE).astype(int)
    return frame
