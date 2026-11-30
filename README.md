# SemanticTwin

SemanticTwin compare deux questions et estime si elles expriment la même demande. Le projet utilise le jeu de données **Quora Question Pairs** et met en regard trois approches, d'une baseline lexicale légère à deux modèles BERT. Une API FastAPI et une petite interface web permettent d'essayer les modèles.

## Sommaire

- [Fonctionnement](#fonctionnement)
- [Structure du projet](#structure-du-projet)
- [Installation et lancement](#installation-et-lancement)
- [Données et modèles nécessaires](#données-et-modèles-nécessaires)
- [Notebooks](#notebooks)
- [API FastAPI](#api-fastapi)
- [Résultats](#résultats)

## Fonctionnement

Pour une paire de questions en anglais, chaque modèle renvoie une probabilité de doublon. Le verdict est **doublon** si cette probabilité est supérieure ou égale à `0.5`.

Les trois modèles sont :

1. **Baseline TF-IDF + features + XGBoost** : combine des indicateurs lexicaux, des similarités floues, des cosinus TF-IDF et des différences de représentations SVD.
2. **BERT bi-encodeur** : encode chaque question séparément, compare les embeddings par cosinus, puis convertit ce cosinus en probabilité avec un calibrateur.
3. **BERT cross-encodeur** : traite les deux questions ensemble et prédit directement si elles sont des doublons. C'est le modèle par défaut de l'interface et de `/api/predict`.

## Structure du projet

```text
SemanticTwin/
├── app/
│   ├── features.py       # Nettoyage et features de la baseline
│   ├── main.py           # Application FastAPI, routes et interface web
│   └── predictor.py      # Chargement et inférence des trois modèles
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_bi_encoder.ipynb
│   ├── 04_cross_encoder.ipynb
│   └── 05_comparaison.ipynb
├── results/
│   ├── figures/           # Graphiques d'évaluation
│   ├── comparaison.md    # Synthèse des résultats
│   └── metrics.csv       # Métriques exposées par l'API
├── web/
│   └── index.html        # Interface servie par FastAPI
├── requirements.txt
└── README.md
```

Les répertoires `data/` et `models/` ne sont pas fournis dans le dépôt. Ils sont ignorés par Git car les données et les modèles entraînés sont volumineux. Voir [Données et modèles nécessaires](#données-et-modèles-nécessaires).

## Installation et lancement

Utilisez une version de Python compatible avec les dépendances de `requirements.txt`. Depuis la racine du dépôt, créez un environnement virtuel et installez les dépendances.

**Windows PowerShell :**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux :**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Démarrer l'application

Après avoir placé les modèles requis dans `models/` ou alors executer les notebooks pour generer les fichiers de conf des modeles, lancez le serveur depuis la racine du projet :

```bash
python -m uvicorn app.main:app --reload
```

- Interface : <http://127.0.0.1:8000/>
- Documentation interactive Swagger : <http://127.0.0.1:8000/docs>
- Documentation ReDoc : <http://127.0.0.1:8000/redoc>
- Vérification de santé : <http://127.0.0.1:8000/api/health>

Au démarrage, l'API charge les trois modèles en mémoire sur CPU. Il faut donc que tous les artefacts soient disponibles, même si une requête ne cible qu'un seul modèle. Le premier démarrage peut être long et la mémoire nécessaire dépend notamment des modèles BERT.

L'interface est servie par FastAPI à la racine du site. Elle utilise Tailwind CSS depuis un CDN ; un accès Internet est nécessaire pour charger cette feuille de style.

### Lancer les notebooks

Les dépendances Jupyter sont incluses dans `requirements.txt`. Après activation de l'environnement virtuel :

```bash
python -m jupyter lab
```

Ouvrez les notebooks dans l'ordre indiqué ci-dessous. Les notebooks d'entraînement BERT (`03` et `04`) sont prévus pour un environnement avec GPU (par exemple Colab ou Kaggle) ; l'entraînement local peut être très lent sans GPU.

## Données et modèles nécessaires

### Données

Placez le fichier Quora Question Pairs original ici :

```text
data/train.csv
```

Il doit contenir au minimum les colonnes `question1`, `question2` et `is_duplicate`. Le notebook `01_eda.ipynb` produit les fichiers suivants, utilisés par les notebooks d'entraînement :

```text
data/train_split.csv
data/val_split.csv
data/test_split.csv
```

Le notebook utilise un échantillon stratifié de 100 000 paires pour l'entraînement, 10 000 pour la validation et 20 000 pour le test.

### Modèles entraînés

Les notebooks `02`, `03` et `04` sauvegardent les artefacts que l'API attend :

```text
models/
├── baseline.joblib
├── bi_encoder/
│   ├── calibration.joblib
│   └── ...                 # fichiers Sentence-Transformers
└── cross_encoder/
    └── ...                 # poids, configuration et tokenizer Hugging Face
```

L'API échouera au démarrage si ces fichiers manquent. Il faut donc entraîner les modèles avec les notebooks, ou récupérer les artefacts entraînés et les placer exactement à ces emplacements. Ces fichiers ne sont pas inclus dans le dépôt.

## Notebooks

| Notebook | Contenu |
| --- | --- |
| `01_eda.ipynb` | Analyse des données Quora : qualité, répartition des classes, longueurs, vocabulaire et similarité lexicale. Crée les splits stratifiés train/validation/test. |
| `02_baseline.ipynb` | Entraîne la baseline TF-IDF + features + XGBoost, l'évalue et sauvegarde `models/baseline.joblib`. |
| `03_bi_encoder.ipynb` | Fine-tune un BERT bi-encodeur avec Sentence-Transformers, calibre le cosinus en probabilité et sauvegarde le modèle ainsi que `calibration.joblib`. GPU recommandé/nécessaire pour l'entraînement prévu. |
| `04_cross_encoder.ipynb` | Fine-tune BERT en classificateur sur des paires de questions, évalue le modèle et sauvegarde le modèle et le tokenizer Hugging Face. GPU recommandé/nécessaire pour l'entraînement prévu. |
| `05_comparaison.ipynb` | Compare les trois modèles sur le test, examine les cas de désaccord et génère les métriques et figures de comparaison. Nécessite les splits et les modèles entraînés. |

Les notebooks `02` à `05` alimentent `results/metrics.csv` et les graphiques de `results/figures/`. Les notebooks peuvent aussi être utilisés dans les environnements Colab et Kaggle décrits dans leurs cellules.

## API FastAPI

Toutes les routes de l'API sont préfixées par `/api`. Les questions doivent contenir entre 1 et 300 caractères après suppression des espaces au début et à la fin.

### `GET /api/health`

Vérifie que l'API répond.

```json
{
  "status": "ok",
  "models": ["baseline", "bi_encoder", "cross_encoder"],
  "device": "cpu"
}
```

### `GET /api/models`

Liste les identifiants et noms des modèles, avec les métriques disponibles dans `results/metrics.csv`. Si le fichier de métriques est absent, `metrics` vaut `null` pour les modèles concernés.

### `POST /api/predict`

Prédit pour une paire avec le modèle choisi. Le champ `model` est facultatif et vaut `cross_encoder` par défaut. Valeurs permises : `baseline`, `bi_encoder`, `cross_encoder`.

```json
{
  "question1": "How can I learn Python quickly?",
  "question2": "What is the fastest way to learn Python?",
  "model": "cross_encoder"
}
```

La réponse contient `model`, `probability`, `is_duplicate`, `latency_ms` et `cosine`. Le champ `cosine` est renseigné uniquement par le bi-encodeur.

### `POST /api/compare`

Prédit avec les trois modèles pour la même paire.

```json
{
  "question1": "How can I learn Python quickly?",
  "question2": "What is the fastest way to learn Python?"
}
```

La réponse contient les deux questions et un tableau `results` avec un résultat par modèle, au même format que `/api/predict`.

### Erreurs et exemples

- `400 Bad Request` : identifiant de modèle inconnu pour `/api/predict`.
- `422 Unprocessable Entity` : question vide, trop longue ou requête invalide. La réponse fournit un détail et les champs concernés.
- Les exemples prêts à l'emploi sont aussi disponibles dans Swagger (`/docs`).

L'API autorise actuellement toutes les origines CORS, ce qui facilite le développement. Cette configuration doit être restreinte aux origines de confiance avant une mise en production.

## Résultats

Les chiffres ci-dessous proviennent de `results/comparaison.md`. La comparaison correspond à un sous-échantillon stratifié de 5 000 paires du test ; le notebook de comparaison et les autres notebooks contiennent également des évaluations sur le test complet. Le seuil de décision est `0.5`.

| Modèle | Accuracy | Précision | Rappel | F1 | ROC-AUC | Temps CPU / paire | Taille |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BERT cross-encodeur | 0.8776 | 0.8135 | 0.8673 | 0.8395 | 0.9475 | 188.04 ms | 438.7 Mo |
| BERT bi-encodeur | 0.8474 | 0.7717 | 0.8332 | 0.8013 | 0.9205 | 265.79 ms | 438.7 Mo |
| TF-IDF + features + XGBoost | 0.7852 | 0.7100 | 0.7069 | 0.7085 | 0.8694 | 26.13 ms | 27.6 Mo |

Dans ces mesures, le cross-encodeur obtient le meilleur F1 et le meilleur ROC-AUC ; la baseline est la plus rapide et la plus légère. Les temps sont mesurés sur CPU, avec des prédictions une par une, et ne garantissent pas la même latence sur une autre machine.

### Comparaison des modèles

Les graphiques suivants comparent les métriques, les courbes ROC et le compromis entre F1 et temps de prédiction.

![Comparaison des métriques des trois modèles](results/figures/comparaison_metriques.png)

![Courbes ROC des trois modèles](results/figures/comparaison_courbes_roc.png)

![F1 en fonction du temps de prédiction](results/figures/comparaison_f1_temps.png)

### Résultats par modèle

**Baseline TF-IDF + features + XGBoost**

![Matrice de confusion de la baseline](results/figures/baseline_matrice_confusion.png)

![Importance des features de la baseline](results/figures/baseline_importance_features.png)

**BERT bi-encodeur**

![Matrice de confusion du bi-encodeur](results/figures/bi_encoder_matrice_confusion.png)

![Distribution des similarités cosinus du bi-encodeur](results/figures/bi_encoder_histogramme_cosinus.png)

**BERT cross-encodeur**

![Matrice de confusion du cross-encodeur](results/figures/cross_encoder_matrice_confusion.png)

![Courbes de loss du cross-encodeur](results/figures/cross_encoder_courbes_loss.png)

Les figures sont également disponibles dans [results/figures/](results/figures/) et leur interprétation détaillée dans [results/comparaison.md](results/comparaison.md).
