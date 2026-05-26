import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


def preprocess_data(filepath):

    df = pd.read_csv(filepath)

    df.drop_duplicates(inplace=True)

    X = df.drop("deposit", axis=1)
    y = df["deposit"]

    le = LabelEncoder()
    y = le.fit_transform(y)

    X = pd.get_dummies(X, drop_first=True)

    feature_columns = X.columns

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(feature_columns, "models/feature_columns.pkl")
    joblib.dump(le, "models/label_encoder.pkl")

    return X_train, X_test, y_train, y_test