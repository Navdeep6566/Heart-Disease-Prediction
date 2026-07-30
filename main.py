# Heart Disease Prediction System

# Module 1 : Import Libraries

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Module 2 : Load Dataset

def load_data(filepath):
    """
    Load the Heart Disease dataset.
    """
    data = pd.read_csv(filepath)
    return data

# Module 3 : Prepare Features

def prepare_data(data):
    """
    Separate input features and target variable.
    """

    X = data.drop("target", axis=1)
    y = data["target"]

    return X, y

# Module 4 : Split Dataset

def split_data(X, y):
    """
    Split dataset into training and testing sets.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    return X_train, X_test, y_train, y_test

# Module 5 : Train Model

def train_model(X_train, y_train):
    """
    Train Random Forest Classifier.
    """

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model

# Module 6 : Evaluate Model

def evaluate_model(model, X_test, y_test):
    """
    Evaluate model accuracy.
    """

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\n===================================")
    print("Model Accuracy :", round(accuracy * 100, 2), "%")
    print("===================================\n")

    return accuracy


# Module 7 : User Input

def get_user_input():

    print("Enter Patient Details\n")

    age = int(input("Age : "))
    sex = int(input("Sex (1=Male,0=Female) : "))
    cp = int(input("Chest Pain Type (0-3) : "))
    trestbps = int(input("Resting Blood Pressure : "))
    chol = int(input("Cholesterol : "))
    fbs = int(input("Fasting Blood Sugar (1=True,0=False) : "))
    restecg = int(input("Rest ECG (0-2) : "))
    thalach = int(input("Maximum Heart Rate : "))
    exang = int(input("Exercise Induced Angina (1=Yes,0=No) : "))
    oldpeak = float(input("Oldpeak : "))
    slope = int(input("Slope (0-2) : "))
    ca = int(input("Number of Major Vessels (0-4) : "))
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

    return patient

# Module 8 : Prediction

def predict_disease(model, patient):

    prediction = model.predict(patient)

    print("\n========== Prediction Result ==========\n")

    if prediction[0] == 1:
        print("⚠ Patient is likely to have Heart Disease.")
    else:
        print("✅ Patient is unlikely to have Heart Disease.")

# Main Function

def main():

    # Step 1 : Load Dataset
    data = load_data("heart.csv")

    # Step 2 : Prepare Data
    X, y = prepare_data(data)

    # Step 3 : Split Dataset
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Step 4 : Train Model
    model = train_model(X_train, y_train)

    # Step 5 : Evaluate Model
    evaluate_model(model, X_test, y_test)

    # Step 6 : Take User Input
    patient = get_user_input()

    # Step 7 : Predict Disease
    predict_disease(model, patient)

# Driver Code

if __name__ == "__main__":
    main()