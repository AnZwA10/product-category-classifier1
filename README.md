# Clasificarea automată a produselor pe categorii

Model de învățare automată care **sugerează categoria unui produs pe baza titlului lui** (ex. `bosch serie 4 kgv39vl31g` → *Fridge Freezers*). Scopul: să înlocuiască clasificarea manuală a produselor noi dintr-un magazin online.

**Rezultat:** ~**99,1% acuratețe** pe produse nevăzute la antrenare (10 categorii, F1 > 0,97 pe fiecare). Modelul spune și cât de sigur este, așa că predicțiile nesigure pot fi trimise la verificare manuală.

## Structura proiectului

```
├── data/products.csv                  # setul de date (35.311 rânduri brute)
├── notebooks/
│   ├── 01_data_exploration_and_cleaning.ipynb    # explorare, probleme în date, curățare
│   ├── 02_feature_engineering_and_models.ipynb   # caracteristici, comparare modele, alegere
│   └── 03_final_model_evaluation.ipynb           # evaluare finală, analiza greșelilor
├── common.py                          # curățare date, împărțire train/test, definiția modelului
├── train_model.py                     # antrenează și salvează modelul
├── predict_category.py                # testare interactivă în consolă
├── models/product_classifier.pkl      # modelul antrenat
├── reports/                           # raport de clasificare + matrice de confuzie (generate)
└── requirements.txt
```

## Instalare

Ai nevoie de Python 3.9+.

```bash
git clone <URL-ul-acestui-repozitoriu>
cd <numele-folderului>
python -m pip install -r requirements.txt
```

## Utilizare

**1. (Opțional) Antrenează modelul din nou** – generează `models/product_classifier.pkl` și rapoartele din `reports/`:

```bash
python train_model.py
```

**2. Testare interactivă** – scrii titlul unui produs, modelul prezice categoria:

```bash
python predict_category.py
```

Exemplu:

```
Titlu produs> bosch serie 4 kgv39vl31g
  -> Categorie: Fridge Freezers (98%)

Titlu produs> smeg sbs8004po
  -> Categorie: Fridge Freezers (53%)
     Nu sunt sigur. Alte variante: Dishwashers (42%), Washing Machines (1%)
```

Scrie `exit` ca să ieși. Pentru a rula cele 6 titluri de test din enunț dintr-o singură comandă:

```bash
python predict_category.py --demo
```

Rezultat: 6/6 corecte.

> **Notă despre versiuni:** fișierul `.pkl` este legat de versiunea de scikit-learn cu care a fost salvat. Dacă `predict_category.py` afișează un avertisment sau o eroare la încărcare, rulează `python train_model.py` pentru a-l regenera cu versiunea ta (durează câteva secunde).

## Cum funcționează

1. **Curățare** (`common.load_and_clean`): nume de coloane standardizate, rânduri fără titlu/categorie eliminate, etichete corectate (`fridge` → `Fridges`, `CPU` → `CPUs`, `Mobile Phone` → `Mobile Phones`), duplicate și titluri contradictorii eliminate. Din 35.311 rânduri rămân 30.822.
2. **Reprezentare a textului:** TF-IDF pe grupuri de 2–4 **caractere** (nu pe cuvinte).
3. **Model:** LinearSVC (C=3), calibrat cu `CalibratedClassifierCV` pentru probabilități.
4. **Evaluare:** 80/20, împărțit **grupat după titlu**, ca același titlu să nu apară și în antrenare, și în testare (altfel acuratețea ar fi umflată artificial).

## Rezultate

| Experiment | Acuratețe | F1 macro |
|---|---|---|
| Cuvinte + Regresie logistică (baseline) | 0,958 | 0,960 |
| Cuvinte + Random Forest | 0,953 | 0,954 |
| Cuvinte + LinearSVC | 0,963 | 0,965 |
| Cuvinte + caracteristici manuale + LinearSVC | 0,963 | 0,965 |
| Caractere + Naive Bayes | 0,983 | 0,983 |
| Caractere + SGD | 0,987 | 0,987 |
| Caractere + Regresie logistică | 0,988 | 0,988 |
| **Caractere + LinearSVC (ales)** | **0,992** | **0,992** |

Detalii, parametri și matricea de confuzie: notebook-urile 02 și 03, respectiv `reports/`.

## Ce a funcționat și ce nu

- ✅ **N-grame de caractere** au adus cel mai mare salt (96% → 99%): titlurile conțin multe coduri de model (`kgv39vl31g`) ale căror prefixe se repetă între produse, pe când cuvintele întregi nu.
- ❌ **Caracteristici construite manual** (număr de cuvinte/caractere, cifre, caractere speciale, cel mai lung cuvânt, „are GB”, „are kg”): nu au îmbunătățit rezultatul; informația e deja în text. O caracteristică de tip „titlu cu majuscule” nu se poate folosi: toate titlurile din date sunt deja în litere mici.
- ❌ **Metadate** (vânzător, vizualizări, rating): semnal slab (~33% acuratețe), indisponibile pentru produse noi → excluse.
- ⚠️ **Date murdare:** etichete scrise diferit, titluri duplicate și două titluri cu etichete contradictorii.

## Limite

- Greșelile (53 din 6.165 în testare) apar mai ales între **Fridges / Freezers / Fridge Freezers**, când titlul e doar un cod de model, și la produse din afara celor 10 categorii (ex. tablete, adaptoare), care sunt forțate într-o categorie existentă.
- Modelul cunoaște doar cele 10 categorii din date și titluri în engleză.

## Pași următori

- Prag de încredere: aplicare automată peste ~90% (acuratețe observată ≥ 99% în acel interval), verificare manuală sub el.
- Categorie „altele” pentru produse necunoscute.
- Reantrenare periodică cu produse noi confirmate.
