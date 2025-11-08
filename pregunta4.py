import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

def pregunta4():
    print("\n=== PREGUNTA 4: Glioma Grading / Comparación ===")
    df = pd.read_csv("data/glioma_grading.csv", sep=";")

    y = df['Grade']
    X = df.drop(columns=['Grade'])
    for col in ['COD_identificacion_dni', 'id', 'patient_id']:
        if col in X.columns:
            X = X.drop(columns=[col])
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    f1_rf = f1_score(y_test, y_pred_rf, average='macro')

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    svc = SVC(kernel='rbf', random_state=42)
    svc.fit(X_train_s, y_train)
    y_pred_svc = svc.predict(X_test_s)
    acc_svc = accuracy_score(y_test, y_pred_svc)
    f1_svc = f1_score(y_test, y_pred_svc, average='macro')

    print("Random Forest -> Accuracy:", round(acc_rf, 3), "F1:", round(f1_rf, 3))
    print("SVM -> Accuracy:", round(acc_svc, 3), "F1:", round(f1_svc, 3))
    better = "Random Forest" if f1_rf > f1_svc else "SVM"
    print("Mejor algoritmo según F1:", better)

if __name__ == "__main__":
    pregunta4()
