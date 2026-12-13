"""Training utilities for the synthetic demonstration classifier."""
from sklearn.ensemble import RandomForestClassifier

from .data import FEATURE_COLUMNS, generate_disease_data


def train_demo_model(random_state: int = 42):
    """Fit a Random Forest on generated demo data and return model + dataset."""
    dataset = generate_disease_data(random_state=random_state)
    features = dataset[FEATURE_COLUMNS]
    labels = dataset["Label"]

    model = RandomForestClassifier(
        n_estimators=120,
        random_state=random_state,
        class_weight="balanced",
    )
    model.fit(features, labels)
    return model, dataset
