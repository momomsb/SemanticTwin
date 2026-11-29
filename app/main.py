"""API FastAPI de SemanticTwin : détection de questions Quora dupliquées.

Lancement (depuis la racine du projet) :
    uvicorn app.main:app --reload

Documentation interactive (Swagger) : http://127.0.0.1:8000/docs
"""

import csv
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Optional

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.predictor import MODELES, ModeleInconnu, Predictor

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "results" / "metrics.csv"
WEB_DIR = ROOT / "web"

# ---------------------------------------------------------------------------
# Démarrage : les 3 modèles sont chargés une seule fois
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    debut = time.perf_counter()
    app.state.predictor = Predictor()
    print(f"[SemanticTwin] 3 modèles chargés en {time.perf_counter() - debut:.1f} s")
    yield
    # Rien à libérer explicitement à l'arrêt


app = FastAPI(
    title="SemanticTwin API",
    description="Détection de questions Quora dupliquées : baseline XGBoost, "
                "BERT bi-encodeur et BERT cross-encodeur.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS ouvert : pratique en développement (front servi depuis un autre port).
# À restreindre aux origines connues en production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Schémas Pydantic
# ---------------------------------------------------------------------------

# Question : espaces de début/fin retirés, puis 1 à 300 caractères
# (une question composée uniquement d'espaces est donc refusée).
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class QuestionPair(BaseModel):
    question1: Question = Field(description="Première question (1 à 300 caractères)")
    question2: Question = Field(description="Deuxième question (1 à 300 caractères)")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "question1": "How can I learn Python quickly?",
        "question2": "What is the fastest way to learn Python?",
    }]})


class PredictRequest(QuestionPair):
    # Volontairement un simple str (et non un Literal) : un modèle inconnu doit
    # renvoyer une erreur 400 explicite, et non une erreur de validation 422.
    # L'énumération est tout de même affichée dans /docs grâce à json_schema_extra.
    model: str = Field(
        default="cross_encoder",
        description="Modèle à utiliser : baseline, bi_encoder ou cross_encoder",
        json_schema_extra={"enum": list(MODELES)},
    )

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "question1": "How can I learn Python quickly?",
        "question2": "What is the fastest way to learn Python?",
        "model": "cross_encoder",
    }]})


class PredictResponse(BaseModel):
    model: str = Field(description="Modèle utilisé")
    probability: float = Field(description="Probabilité que les questions soient des doublons")
    is_duplicate: bool = Field(description="probability >= 0,5")
    latency_ms: float = Field(description="Temps de calcul de la prédiction (ms)")
    cosine: Optional[float] = Field(None, description="Cosinus brut (bi-encodeur uniquement)")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "model": "bi_encoder",
        "probability": 0.93,
        "is_duplicate": True,
        "latency_ms": 38.5,
        "cosine": 0.91,
    }]})


class CompareResponse(BaseModel):
    question1: str
    question2: str
    results: list[PredictResponse] = Field(description="Un résultat par modèle")


class ModelInfo(BaseModel):
    id: str = Field(description="Identifiant à passer dans le champ 'model'")
    name: str = Field(description="Nom du modèle")
    metrics: Optional[dict[str, float]] = Field(
        None, description="Métriques sur le test (results/metrics.csv), null si absentes")


# Exemples proposés dans le menu déroulant de Swagger (/docs)
EXEMPLES_PREDICT = {
    "doublon": {
        "summary": "Paire dupliquée (cross-encodeur)",
        "value": {
            "question1": "How can I learn Python quickly?",
            "question2": "What is the fastest way to learn Python?",
            "model": "cross_encoder",
        },
    },
    "non_doublon": {
        "summary": "Paire non dupliquée (bi-encodeur, renvoie le cosinus)",
        "value": {
            "question1": "What is the capital of France?",
            "question2": "How do I cook pasta al dente?",
            "model": "bi_encoder",
        },
    },
    "baseline": {
        "summary": "Baseline TF-IDF + XGBoost",
        "value": {
            "question1": "Why is the sky blue?",
            "question2": "What makes the sky look blue?",
            "model": "baseline",
        },
    },
    "modele_inconnu": {
        "summary": "Erreur 400 : modèle inconnu",
        "value": {"question1": "Why is the sky blue?", "question2": "Why is the sky blue?", "model": "gpt"},
    },
    "question_vide": {
        "summary": "Erreur 422 : question vide",
        "value": {"question1": "   ", "question2": "Why is the sky blue?"},
    },
}

EXEMPLES_COMPARE = {
    "piege_lexical": {
        "summary": "Mots presque identiques, sens différent",
        "value": {
            "question1": "How do I convert Celsius to Fahrenheit?",
            "question2": "How do I convert Fahrenheit to Celsius?",
        },
    },
    "reformulation": {
        "summary": "Même sens, mots différents",
        "value": {
            "question1": "How can I lose weight fast?",
            "question2": "What are some quick ways to shed pounds?",
        },
    },
}

# ---------------------------------------------------------------------------
# Erreurs : messages lisibles
# ---------------------------------------------------------------------------


@app.exception_handler(ModeleInconnu)
async def modele_inconnu_handler(request: Request, exc: ModeleInconnu):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """422 avec, pour chaque erreur, le champ concerné et un message simple."""
    erreurs = [
        {
            "field": ".".join(str(x) for x in e["loc"] if x != "body") or "body",
            "message": e["msg"],
        }
        for e in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": "Requête invalide", "errors": erreurs})


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
# Les routes de prédiction sont des fonctions « def » (et non « async def ») :
# FastAPI les exécute dans un thread séparé, ce qui évite de bloquer le serveur
# pendant le calcul (CPU) des modèles.


@app.get("/api/health", tags=["Général"])
def health():
    """Vérifie que l'API répond et que les modèles sont chargés."""
    return {"status": "ok", "models": list(MODELES), "device": "cpu"}


@app.get("/api/models", response_model=list[ModelInfo], tags=["Général"])
def list_models():
    """Liste des modèles disponibles avec leurs métriques de test (results/metrics.csv)."""
    metriques = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as f:
            for ligne in csv.DictReader(f):
                nom = ligne.pop("modele")
                metriques[nom] = {cle: float(valeur) for cle, valeur in ligne.items() if valeur}

    return [
        {"id": identifiant, "name": nom, "metrics": metriques.get(nom)}
        for identifiant, nom in MODELES.items()
    ]


@app.post(
    "/api/predict",
    response_model=PredictResponse,
    tags=["Prédiction"],
    responses={400: {"description": "Modèle inconnu"}, 422: {"description": "Questions invalides"}},
)
def predict(request: Request, body: Annotated[PredictRequest, Body(openapi_examples=EXEMPLES_PREDICT)]):
    """Probabilité que les deux questions soient des doublons, avec le modèle choisi."""
    return request.app.state.predictor.predict(body.question1, body.question2, body.model)


@app.post(
    "/api/compare",
    response_model=CompareResponse,
    tags=["Prédiction"],
    responses={422: {"description": "Questions invalides"}},
)
def compare(request: Request, body: Annotated[QuestionPair, Body(openapi_examples=EXEMPLES_COMPARE)]):
    """Prédictions des 3 modèles pour la même paire de questions."""
    resultats = request.app.state.predictor.compare(body.question1, body.question2)
    return {"question1": body.question1, "question2": body.question2, "results": resultats}


# ---------------------------------------------------------------------------
# Interface web
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def index():
    """Sert l'interface web (web/index.html)."""
    page = WEB_DIR / "index.html"
    if not page.exists():
        raise HTTPException(404, "web/index.html introuvable. L'API est disponible sur /docs.")
    return FileResponse(page)


# Autres fichiers du front (CSS, JS, images) accessibles sous /static/...
app.mount("/static", StaticFiles(directory=WEB_DIR, check_dir=False), name="static")
