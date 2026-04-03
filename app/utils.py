
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.preprocessing import OneHotEncoder


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # CATEGORICAL BINNING

    data["BMICategory"] = pd.cut(
        data["BMI"],
        bins=[-np.inf, 18.5, 25, np.inf],
        labels=["underweight", "normal", "overweight"]
    )

    data["AgeCategory"] = pd.cut(
        data["Age"],
        bins=[-np.inf, 30, 50, np.inf],
        labels=["young", "middle_age", "old"]
    )

    data["GlucoseCategory"] = pd.cut(
        data["Glucose"],
        bins=[-np.inf, 140, 200, np.inf],
        labels=["normal", "prediabetes", "diabetes"]
    )

    # INTERACTION FEATURES

    data["Age_BMI"] = data["Age"] * data["BMI"]
    data["Pregnancy_Age"] = data["Pregnancies"] * data["Age"]
    data["Glucose_Insulin"] = data["Glucose"] * data["Insulin"]

    # RATIO FEATURES (STRONG SIGNALS)

    # Avoid division by zero
    data["BMI_per_Age"] = data["BMI"] / (data["Age"] + 1)
    data["Insulin_Glucose_Ratio"] = data["Insulin"] / (data["Glucose"] + 1)
    data["BP_per_Age"] = data["BloodPressure"] / (data["Age"] + 1)

    return data


def preprocess(df, scalar, encoder):

    data = df.copy()
    data = engineer_features(data)

    NUMERICAL_FEATURES = data.select_dtypes(include=[np.number]).columns.tolist()
    CATEGORICAL_FEATURES = data.select_dtypes(include=["object", "category"]).columns.tolist()

    # numerical features after engineering
    scaled_numerical_features = scalar.transform(data[NUMERICAL_FEATURES])

    # categorical features after engineering
    encoded_categorical_features = encoder.transform(data[CATEGORICAL_FEATURES])

    # combined data after preprocessing
    X = np.hstack([scaled_numerical_features, encoded_categorical_features])
    X = np.hstack([scaled_numerical_features, encoded_categorical_features])

    return X