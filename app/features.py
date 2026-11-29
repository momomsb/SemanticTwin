"""Features de la baseline TF-IDF + XGBoost.

Ce module est utilisé à la fois par le notebook 02_baseline (entraînement)
et par l'API (prédiction). Les mêmes fonctions servent dans les deux cas,
ce qui garantit que les features sont calculées exactement de la même façon.

Utilisation :
    artifacts = fit_feature_artifacts(q1_train, q2_train)   # sur le train uniquement
    X = build_features(q1_list, q2_list, artifacts)         # DataFrame de features
    proba = predict_baseline(q1, q2, bundle)                # une paire -> probabilité
"""

import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

RANDOM_STATE = 42
N_SVD = 100

# ---------------------------------------------------------------------------
# Nettoyage du texte
# ---------------------------------------------------------------------------

# Contractions anglaises courantes. L'ordre compte : les formes particulières
# (won't, can't) doivent passer avant la règle générale n't -> not.
CONTRACTIONS = [
    (r"\bwon't\b", "will not"),
    (r"\bcan't\b", "can not"),
    (r"\bshan't\b", "shall not"),
    (r"\blet's\b", "let us"),
    (r"\b(what|that|it|he|she|there|here|who|where|how|when|why)'s\b", r"\1 is"),
    (r"n't\b", " not"),
    (r"'re\b", " are"),
    (r"'ve\b", " have"),
    (r"'ll\b", " will"),
    (r"'d\b", " would"),
    (r"\bi'm\b", "i am"),
    (r"'s\b", ""),  # 's restant = possessif (john's -> john)
]
CONTRACTIONS = [(re.compile(motif), remplacement) for motif, remplacement in CONTRACTIONS]


def clean(text):
    """Minuscules, expansion des contractions, suppression de la ponctuation."""
    if not isinstance(text, str):  # sécurité : NaN ou valeur non textuelle
        text = "" if text is None or text != text else str(text)
    text = text.lower()
    text = text.replace("’", "'").replace("‘", "'")  # apostrophes typographiques
    for motif, remplacement in CONTRACTIONS:
        text = motif.sub(remplacement, text)
    text = re.sub(r"[^\w\s]", " ", text)  # ponctuation -> espace
    text = text.replace("_", " ")  # \w garde "_" : on le retire aussi
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Artefacts appris sur le train (TF-IDF, SVD)
# ---------------------------------------------------------------------------

def fit_feature_artifacts(q1_train, q2_train):
    """Apprend les TF-IDF et la SVD sur les questions du train uniquement.

    Les TF-IDF sont appris sur l'ensemble des questions du train (question1 et
    question2 réunies) pour partager un même vocabulaire entre les deux questions.
    """
    corpus = [clean(q) for q in q1_train] + [clean(q) for q in q2_train]

    # TF-IDF sur les mots (unigrammes + bigrammes)
    tfidf_mots = TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, dtype=np.float32)
    X_mots = tfidf_mots.fit_transform(corpus)

    # TF-IDF sur les n-grammes de caractères (robuste aux fautes de frappe)
    tfidf_chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                  max_features=50_000, dtype=np.float32)
    tfidf_chars.fit(corpus)

    # SVD : résumé dense (100 dimensions) du TF-IDF mots
    svd = TruncatedSVD(n_components=N_SVD, random_state=RANDOM_STATE)
    svd.fit(X_mots)
    # svd.transform calcule X @ components_.T. En stockant components_ en ordre
    # « Fortran », sa transposée est contiguë en mémoire : le résultat est identique,
    # mais on évite de recopier la matrice 100 x 50 000 à chaque appel
    # (environ 30 ms par question sinon, ce qui ralentirait fortement l'API).
    svd.components_ = np.asfortranarray(svd.components_)

    # stop_words_ contient tous les termes écartés par max_features : inutile pour
    # la prédiction et très volumineux, on le supprime avant la sauvegarde.
    tfidf_mots.stop_words_ = None
    tfidf_chars.stop_words_ = None

    return {"tfidf_mots": tfidf_mots, "tfidf_chars": tfidf_chars, "svd": svd}


# ---------------------------------------------------------------------------
# Calcul des features
# ---------------------------------------------------------------------------

def _features_lexicales(q1, q2):
    """Features calculées sur une paire de questions déjà nettoyées."""
    mots1, mots2 = q1.split(), q2.split()
    set1, set2 = set(mots1), set(mots2)
    communs = set1 & set2
    union = set1 | set2
    petit, grand = min(len(set1), len(set2)), max(len(set1), len(set2))

    return {
        "len_car_q1": len(q1),
        "len_car_q2": len(q2),
        "len_mots_q1": len(mots1),
        "len_mots_q2": len(mots2),
        "diff_len_car": abs(len(q1) - len(q2)),
        "diff_len_mots": abs(len(mots1) - len(mots2)),
        "nb_mots_communs": len(communs),
        "jaccard": len(communs) / len(union) if union else 0.0,
        "communs_sur_min": len(communs) / petit if petit else 0.0,
        "communs_sur_max": len(communs) / grand if grand else 0.0,
        "meme_premier_mot": int(bool(mots1) and bool(mots2) and mots1[0] == mots2[0]),
        "meme_dernier_mot": int(bool(mots1) and bool(mots2) and mots1[-1] == mots2[-1]),
        "nb_communs_hors_stopwords": len(communs - ENGLISH_STOP_WORDS),
    }


def _features_floues(q1, q2):
    """Similarités floues (rapidfuzz), entre 0 et 100."""
    return {
        "fuzz_ratio": fuzz.ratio(q1, q2),
        "fuzz_partial_ratio": fuzz.partial_ratio(q1, q2),
        "fuzz_token_sort_ratio": fuzz.token_sort_ratio(q1, q2),
        "fuzz_token_set_ratio": fuzz.token_set_ratio(q1, q2),
    }


def _cosinus_lignes(A, B):
    """Cosinus ligne à ligne entre deux matrices TF-IDF.

    Les lignes TF-IDF sont déjà normalisées (norme L2), le cosinus est donc
    simplement le produit scalaire.
    """
    return np.asarray(A.multiply(B).sum(axis=1)).ravel()


def build_features(q1_list, q2_list, artifacts):
    """Construit le DataFrame de features pour une liste de paires de questions."""
    q1 = [clean(q) for q in q1_list]
    q2 = [clean(q) for q in q2_list]

    # 1. Features lexicales et floues (calculées paire par paire)
    lignes = [{**_features_lexicales(a, b), **_features_floues(a, b)} for a, b in zip(q1, q2)]
    features = pd.DataFrame(lignes)

    # 2. Cosinus TF-IDF (mots et caractères)
    mots1 = artifacts["tfidf_mots"].transform(q1)
    mots2 = artifacts["tfidf_mots"].transform(q2)
    chars1 = artifacts["tfidf_chars"].transform(q1)
    chars2 = artifacts["tfidf_chars"].transform(q2)
    features["cos_tfidf_mots"] = _cosinus_lignes(mots1, mots2)
    features["cos_tfidf_chars"] = _cosinus_lignes(chars1, chars2)

    # 3. |svd(q1) - svd(q2)| : 100 colonnes
    svd = artifacts["svd"]
    diff_svd = np.abs(svd.transform(mots1) - svd.transform(mots2))
    colonnes_svd = [f"svd_diff_{i}" for i in range(diff_svd.shape[1])]
    features = pd.concat([features, pd.DataFrame(diff_svd, columns=colonnes_svd)], axis=1)

    return features.astype(np.float32)


# ---------------------------------------------------------------------------
# Prédiction (utilisée par l'API)
# ---------------------------------------------------------------------------

def predict_baseline(q1, q2, bundle):
    """Probabilité que q1 et q2 soient des doublons.

    bundle : dictionnaire chargé depuis models/baseline.joblib
             {"artifacts": ..., "model": ..., "feature_names": ...}
    """
    X = build_features([q1], [q2], bundle["artifacts"])
    X = X[bundle["feature_names"]]  # même ordre de colonnes qu'à l'entraînement
    # .to_numpy() : les colonnes sont déjà dans le bon ordre, on évite ainsi la
    # validation du DataFrame par XGBoost (environ 20 ms -> 3 ms pour une paire).
    return float(bundle["model"].predict_proba(X.to_numpy())[0, 1])
