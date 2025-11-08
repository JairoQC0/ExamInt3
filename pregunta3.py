import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

def pregunta3():
    print("\n=== PREGUNTA 3: AIDS Clinical / Clasificación ===")

    df = pd.read_csv("data/aids_clinical.csv", sep=";")

    if "str2" not in df.columns:
        print("No existe la columna 'str2' en el dataset.")
        print("Columnas disponibles:", df.columns.tolist())
        return

    y = df["str2"]
    X = df.drop(columns=["str2"])
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"\nAccuracy: {acc:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("Interpretación:")
    print("Accuracy alto indica buen desempeño general del modelo.")
    print("F1-score alto indica buen equilibrio entre precisión y recall.")

if __name__ == "__main__":
    pregunta3()
