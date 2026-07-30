# Heart Disease Prediction System

# Import Libraries

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset

def load_data(filepath):
    df = pd.read_csv(filepath)
    return df

# Select Features

def select_features(df):
    cols = [
        'age', 'sex', 'cp', 'trestbps', 'chol',
        'fbs', 'restecg', 'thalach', 'exang',
        'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    return df[cols]

# Clean Data

def clean_data(df):
    return df.dropna()

# Encode Features

def encode_features(df):
    # No encoding is required because all features
    # in the Heart Disease dataset are already numeric.
    return df

# Prepare Data

def prepare_data(df):
    X = df.drop("target", axis=1)
    y = df["target"]
    return X, y

# Train Model

def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

# Evaluate Model

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    return predictions, accuracy

# Predict Disease

def predict_disease(model):

    print("\nEnter Patient Details\n")

    age = int(input("Age : "))
    sex = int(input("Sex (1=Male,0=Female) : "))
    cp = int(input("Chest Pain Type (0-3) : "))
    trestbps = int(input("Resting Blood Pressure : "))
    chol = int(input("Cholesterol : "))
    fbs = int(input("Fasting Blood Sugar (1=True,0=False) : "))
    restecg = int(input("Rest ECG (0-2) : "))
    thalach = int(input("Maximum Heart Rate : "))
    exang = int(input("Exercise Induced Angina (1=Yes,0=No) : "))
    oldpeak = float(input("Old Peak : "))
    slope = int(input("Slope (0-2) : "))
    ca = int(input("Number of Major Vessels : "))
    thal = int(input("Thal (0-3) : "))

    patient = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    prediction = model.predict(patient)

    if prediction[0] == 1:
        print("\nPrediction Result")
        print("Patient is likely to have Heart Disease.")
    else:
        print("\nPrediction Result")
        print("Patient is unlikely to have Heart Disease.")

# Main Function

def main():

    df = load_data("heart.csv")
    df = select_features(df)
    df = clean_data(df)
    df = encode_features(df)
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = train_model(X_train, y_train)
    predictions, accuracy = evaluate_model(model, X_test, y_test)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    predict_disease(model)

if __name__ == "__main__":
    main()