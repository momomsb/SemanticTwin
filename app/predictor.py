"""Chargement des 3 modèles et prédiction pour une paire de questions.

Le Predictor est créé une seule fois au démarrage de l'API (voir app/main.py) :
les modèles restent ensuite en mémoire, sur CPU, en mode évaluation.

Chaque modèle reproduit exactement le calcul fait dans son notebook :
    - baseline      : notebooks/02_baseline.ipynb     (predict_baseline de app/features.py)
    - bi_encoder    : notebooks/03_bi_encoder.ipynb   (cosinus + calibrateur)
    - cross_encoder : notebooks/04_cross_encoder.ipynb (softmax sur la paire)
"""

import time
from pathlib import Path

import joblib
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.features import predict_baseline

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

# Identifiant utilisé par l'API -> nom du modèle dans results/metrics.csv
MODELES = {
    "baseline": "TF-IDF + features + XGBoost",
    "bi_encoder": "BERT bi-encodeur",
    "cross_encoder": "BERT cross-encodeur",
}

SEUIL = 0.5            # is_duplicate = probabilité >= 0,5 (comme dans les notebooks)
MAX_LENGTH_CROSS = 128  # longueur max de la paire (q1 + q2), identique au notebook 04
DEVICE = "cpu"


class ModeleInconnu(ValueError):
    """Levée quand le nom de modèle demandé n'existe pas (renvoyée en 400 par l'API)."""


class Predictor:
    """Charge les 3 modèles une seule fois et expose predict() et compare()."""

    def __init__(self, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)

        # 1. Baseline : un seul fichier {"artifacts", "model", "feature_names"}
        self.baseline = joblib.load(models_dir / "baseline.joblib")

        # 2. Bi-encodeur : SentenceTransformer + régression logistique (cosinus -> probabilité)
        self.bi_encoder = SentenceTransformer(str(models_dir / "bi_encoder"), device=DEVICE)
        self.bi_encoder.eval()
        self.calibrateur = joblib.load(models_dir / "bi_encoder" / "calibration.joblib")

        # 3. Cross-encodeur : modèle Hugging Face (save_pretrained) + son tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(models_dir / "cross_encoder")
        self.cross_encoder = AutoModelForSequenceClassification.from_pretrained(models_dir / "cross_encoder")
        self.cross_encoder.to(DEVICE).eval()

        # Correspondance nom -> fonction de prédiction
        self._fonctions = {
            "baseline": self._predire_baseline,
            "bi_encoder": self._predire_bi_encoder,
            "cross_encoder": self._predire_cross_encoder,
        }

        # Échauffement : la toute première prédiction est plus lente (allocations
        # mémoire, initialisation de PyTorch). On la fait ici pour que la latence
        # renvoyée à la première vraie requête soit représentative.
        self.compare("How do I learn Python?", "What is the best way to learn Python?")

    # ------------------------------------------------------------------
    # Une fonction par modèle : (q1, q2) -> (probabilité, cosinus ou None)
    # ------------------------------------------------------------------

    def _predire_baseline(self, q1, q2):
        # Exactement le même code que dans le notebook 02 (features de app/features.py)
        return predict_baseline(q1, q2, self.baseline), None

    @torch.no_grad()
    def _predire_bi_encoder(self, q1, q2):
        # Chaque question est encodée séparément (pas d'attention entre q1 et q2) ;
        # les passer dans le même appel encode() ne fait que les regrouper en lot.
        emb = self.bi_encoder.encode([q1, q2], normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)
        # Vecteurs normalisés : le cosinus est le produit scalaire
        cosinus = float(emb[0] @ emb[1])
        # Le calibrateur a été appris sur des cosinus de forme (n, 1)
        proba = float(self.calibrateur.predict_proba([[cosinus]])[0, 1])
        return proba, cosinus

    @torch.no_grad()
    def _predire_cross_encoder(self, q1, q2):
        # Tokenisation en paire : [CLS] q1 [SEP] q2 [SEP]
        encodage = self.tokenizer(q1, q2, truncation=True, max_length=MAX_LENGTH_CROSS,
                                  return_tensors="pt").to(DEVICE)
        logits = self.cross_encoder(**encodage).logits
        # Probabilité de la classe 1 (doublon)
        return float(torch.softmax(logits.float(), dim=1)[0, 1]), None

    # ------------------------------------------------------------------
    # Interface publique
    # ------------------------------------------------------------------

    def predict(self, q1, q2, model_name):
        """Prédiction d'un modèle pour la paire (q1, q2).

        Renvoie {model, probability, is_duplicate, latency_ms, cosine}.
        cosine n'est renseigné que pour le bi-encodeur (None sinon).
        """
        if model_name not in self._fonctions:
            raise ModeleInconnu(
                f"Modèle inconnu : '{model_name}'. Modèles disponibles : {', '.join(MODELES)}"
            )

        debut = time.perf_counter()
        proba, cosinus = self._fonctions[model_name](q1, q2)
        latence_ms = (time.perf_counter() - debut) * 1000

        return {
            "model": model_name,
            "probability": proba,
            "is_duplicate": proba >= SEUIL,
            "latency_ms": round(latence_ms, 2),
            "cosine": cosinus,
        }

    def compare(self, q1, q2):
        """Prédictions des 3 modèles pour la même paire (liste de dictionnaires)."""
        return [self.predict(q1, q2, nom) for nom in MODELES]
