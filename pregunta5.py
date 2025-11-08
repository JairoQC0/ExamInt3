import pandas as pd
from scipy.stats import pearsonr

def pregunta5():
    print("\n=== PREGUNTA 5: Correlación AIDS ===")
    df = pd.read_csv("data/aids_clinical.csv", sep=";")

    if not {'preanti', 'wtkg'}.issubset(df.columns):
        print("No se encuentran columnas 'preanti' o 'wtkg'")
        return

    x = pd.to_numeric(df['preanti'], errors='coerce')
    y = pd.to_numeric(df['wtkg'], errors='coerce')
    valid = x.notna() & y.notna()
    x, y = x[valid], y[valid]

    corr, pval = pearsonr(x, y)
    print(f"Correlación de Pearson: {corr:.3f}")
    print(f"p-value: {pval:.4f}")

    if corr > 0:
        sentido = "positiva"
    elif corr < 0:
        sentido = "negativa"
    else:
        sentido = "nula"

    print(f"La correlación es {sentido}.")
    print("Positiva: ambas variables aumentan juntas.")
    print("Negativa: cuando una sube, la otra tiende a bajar.")

if __name__ == "__main__":
    pregunta5()
