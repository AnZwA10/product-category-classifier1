"""
common.py - cod comun folosit de train_model.py, predict_category.py si notebook-uri.

Contine:
  - load_and_clean(): citeste products.csv si il curata
  - split_data():     imparte datele in antrenare/testare (fara scurgeri de informatie)
  - build_pipeline(): modelul final (TF-IDF pe caractere + LinearSVC calibrat)
"""
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42

# Etichete scrise diferit in date -> forma standard (cea folosita de majoritatea randurilor)
LABEL_FIXES = {"fridge": "Fridges", "CPU": "CPUs", "Mobile Phone": "Mobile Phones"}


def load_and_clean(path="data/products.csv"):
    """Citeste si curata datele. Returneaza (DataFrame curat, dict cu statistici pe pasi)."""
    df = pd.read_csv(path)
    stats = {"randuri_brute": len(df)}

    # 1. Numele coloanelor au spatii / underscore in plus (ex. ' Category Label', '_Product Code')
    df.columns = [c.strip().lstrip("_").strip().lower().replace(" ", "_") for c in df.columns]

    # 2. Fara titlu sau fara categorie nu putem antrena -> eliminam
    df = df.dropna(subset=["product_title", "category_label"])
    stats["dupa_eliminare_lipsuri"] = len(df)

    # 3. Titlu standardizat (litere mici, fara spatii la capete) si eticheta standardizata
    df["title"] = df["product_title"].str.strip().str.lower()
    df["category"] = df["category_label"].str.strip().replace(LABEL_FIXES)
    df = df[df["title"] != ""]

    # 4. Duplicate: acelasi titlu + aceeasi categorie apare de mai multe ori
    df = df.drop_duplicates(subset=["title", "category"])
    stats["dupa_eliminare_duplicate"] = len(df)

    # 5. Acelasi titlu cu categorii DIFERITE = date contradictorii -> le scoatem
    n_cat = df.groupby("title")["category"].nunique()
    df = df[~df["title"].isin(n_cat[n_cat > 1].index)]
    stats["dupa_eliminare_contradictii"] = len(df)

    cols = ["product_id", "title", "category", "merchant_id", "number_of_views", "merchant_rating"]
    return df[cols].reset_index(drop=True), stats


def split_data(df, test_size=0.2):
    """80/20, grupat dupa titlu: acelasi titlu nu ajunge si in antrenare, si in testare."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(df, df["category"], groups=df["title"]))
    return df.iloc[train_idx], df.iloc[test_idx]


def build_pipeline():
    """TF-IDF pe grupuri de caractere (prinde prefixe de coduri: 'kgv', 'wap') + LinearSVC.
    CalibratedClassifierCV adauga probabilitati, ca sa putem afisa cat de sigur e modelul."""
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2),
        CalibratedClassifierCV(LinearSVC(C=3, dual="auto"), cv=3, ensemble=False),
    )
