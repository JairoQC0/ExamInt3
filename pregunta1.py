# pregunta1.py
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

def pregunta1():
    print("\n=== PREGUNTA 1: Wine / Random Forest ===")
    wine = fetch_ucirepo(id=109)
    X_all = wine.data.features
    y_all = wine.data.targets

    X = X_all[['Alcohol', 'Alcalinity_of_ash', 'Nonflavanoid_phenols']]
    y = y_all['class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')

    print("Accuracy:", round(acc, 3))
    print("F1 Macro:", round(f1, 3))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification report:\n", classification_report(y_test, y_pred))

if __name__ == "__main__":
    pregunta1()
