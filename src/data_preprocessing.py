import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_data():
    """Load the Breast Cancer dataset as a DataFrame."""
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    return df


def split_data(df, test_size, random_state):
    """Split dataframe into train/test features and target using config values."""
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test