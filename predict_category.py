"""
predict_category.py - testare interactiva: scrii titlul unui produs, modelul prezice categoria.

Rulare:   python predict_category.py          (mod interactiv; 'exit' pentru iesire)
          python predict_category.py --demo   (ruleaza cele 6 titluri de test din enunt)
Necesita modelul salvat: models/product_classifier.pkl (se creeaza cu: python train_model.py)
"""
import argparse
import pickle
import sys
import warnings

import sklearn

MODEL_PATH = "models/product_classifier.pkl"

DEMO_TITLES = [
    ("iphone 7 32gb gold", "Mobile Phones"),
    ("olympus e m10 mark iii geh use silber", "Digital Cameras"),
    ("kenwood k20mss15 solo", "Microwaves"),
    ("bosch wap28390gb 8kg 1400 spin", "Washing Machines"),
    ("bosch serie 4 kgv39vl31g", "Fridge Freezers"),
    ("smeg sbs8004po", "Fridge Freezers"),
]


def load_model(path):
    try:
        with open(path, "rb") as f:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                saved = pickle.load(f)
    except FileNotFoundError:
        sys.exit(f"Nu gasesc {path}. Ruleaza intai:  python train_model.py")
    except Exception as e:  # de ex. versiune diferita de scikit-learn
        sys.exit(f"Nu pot incarca modelul ({e}). Reantreneaza-l cu:  python train_model.py")
    if saved.get("sklearn_version") != sklearn.__version__:
        print(f"Atentie: modelul a fost salvat cu scikit-learn {saved.get('sklearn_version')}, "
              f"tu ai {sklearn.__version__}. Daca apar erori, ruleaza: python train_model.py\n")
    return saved["model"]


def predict(model, title, top_n=3):
    """Returneaza top_n categorii cu probabilitati, pentru un titlu."""
    probs = model.predict_proba([title.strip().lower()])[0]  # acelasi preprocesare ca la antrenare
    ranked = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]


def show(model, title):
    ranked = predict(model, title)
    best, p = ranked[0]
    print(f"  -> Categorie: {best} ({p:.0%})")
    if p < 0.6:  # incredere mica: aratam si alternativele
        others = ", ".join(f"{c} ({q:.0%})" for c, q in ranked[1:])
        print(f"     Nu sunt sigur. Alte variante: {others}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="ruleaza titlurile de test din enunt")
    parser.add_argument("--model", default=MODEL_PATH)
    args = parser.parse_args()
    model = load_model(args.model)

    if args.demo:
        ok = 0
        for title, expected in DEMO_TITLES:
            print(f"'{title}'")
            show(model, title)
            got = predict(model, title)[0][0]
            ok += got == expected
            print(f"     asteptat: {expected} {'OK' if got == expected else 'DIFERIT'}\n")
        print(f"{ok}/{len(DEMO_TITLES)} corecte")
        return

    print("Scrie titlul unui produs si apasa Enter. Scrie 'exit' pentru a iesi.\n")
    while True:
        try:
            title = input("Titlu produs> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if title.lower() in ("exit", "quit", "q"):
            break
        if not title:
            continue
        show(model, title)
        print()
    print("La revedere!")


if __name__ == "__main__":
    main()
