"""
train_model.py - antreneaza si salveaza modelul de clasificare a produselor.

Rulare:   python train_model.py
Optiuni:  --data data/products.csv   --out models/product_classifier.pkl

Pasi:
  1. citeste si curata datele (common.load_and_clean)
  2. evalueaza modelul pe 20% din date nevazute (acuratete, raport pe categorii, matrice de confuzie)
  3. reantreneaza pe TOATE datele si salveaza modelul in .pkl
"""
import argparse
import os
import pickle

import sklearn
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

from common import build_pipeline, load_and_clean, split_data


def main():
    parser = argparse.ArgumentParser(description="Antreneaza clasificatorul de categorii de produse")
    parser.add_argument("--data", default="data/products.csv")
    parser.add_argument("--out", default="models/product_classifier.pkl")
    args = parser.parse_args()

    # 1. Date
    df, stats = load_and_clean(args.data)
    print("Curatare date:")
    for step, n in stats.items():
        print(f"  {step}: {n}")
    print(f"  categorii: {sorted(df['category'].unique())}\n")

    # 2. Evaluare pe date nevazute
    train, test = split_data(df)
    model = build_pipeline().fit(train["title"], train["category"])
    pred = model.predict(test["title"])
    acc = accuracy_score(test["category"], pred)
    report = classification_report(test["category"], pred, digits=3)
    print(f"Acuratete pe setul de testare ({len(test)} produse): {acc:.4f}\n")
    print(report)

    os.makedirs("reports", exist_ok=True)
    with open("reports/classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Acuratete: {acc:.4f}\n\n{report}")
    try:
        import matplotlib
        matplotlib.use("Agg")  # fara fereastra; salvam direct in fisier
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 8))
        ConfusionMatrixDisplay.from_predictions(
            test["category"], pred, xticks_rotation=45, cmap="Blues", ax=ax, colorbar=False
        )
        plt.tight_layout()
        fig.savefig("reports/confusion_matrix.png", dpi=120)
        print("Salvat: reports/confusion_matrix.png")
    except ImportError:
        print("matplotlib nu este instalat - matricea de confuzie nu a fost salvata.")

    # 3. Modelul final, antrenat pe toate datele
    final_model = build_pipeline().fit(df["title"], df["category"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"model": final_model, "sklearn_version": sklearn.__version__}, f)
    print(f"Model salvat: {args.out}")


if __name__ == "__main__":
    main()
