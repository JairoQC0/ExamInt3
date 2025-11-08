import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def pregunta2():
    print("\n=== PREGUNTA 2: Breast Wisconsin / Regressión ===")

    df = pd.read_csv("data/breast_wisconsin.csv", sep=";")

    df = df.drop(columns=["COD_identificacion_dni"])

    y = df["fractal_dimension3"]
    X = df.drop(columns=["fractal_dimension3"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    model = RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"MAE: {mae:.4f} -> mide el error promedio absoluto")
    print(f"R2: {r2:.4f} -> mide qué tan bien explica el modelo la varianza de los datos")
    print("Interpretación: mientras menor sea MAE y mayor sea R2 (cercano a 1), mejor el modelo.")
    
if __name__ == "__main__":
    pregunta2()
