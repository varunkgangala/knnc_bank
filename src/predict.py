import pandas as pd
import joblib


model = joblib.load("models/knn_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load(
    "models/feature_columns.pkl"
)


def predict_customer(data_dict):

    df = pd.DataFrame([data_dict])

    df = pd.get_dummies(
        df,
        drop_first=True
    )

    df = df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    scaled = scaler.transform(df)

    pred = model.predict(scaled)[0]

    prob = model.predict_proba(
        scaled
    )[0][1]

    return pred, prob