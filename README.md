# AlbedoNet

Estimez l'**albédo d'une toiture** à partir d'une simple adresse en France.

AlbedoNet récupère l'orthophoto IGN du bâtiment, identifie le matériau de la toiture
(zinc, ardoise, tuile terre cuite, béton) puis estime son albédo avec un modèle
d'apprentissage profond (MAE, Masked Autoencoder) entraîné par ville.
L'albédo est la part du rayonnement solaire que la toiture réfléchit : entre 0 (très sombre)
et 1 (très clair). Il sert, par exemple, à repérer les toitures qui chauffent les îlots de chaleur urbains.

![Résultats pour cinq adresses : albédo estimé, niveau de confiance et vignette du toit](docs/capture.png)

## Démarrage rapide

Prérequis : [Git](https://git-scm.com/downloads) et [Python 3.11](https://www.python.org/downloads/).

```bash
git clone https://github.com/SilvHugo06fr/Albedo-Net.git
cd Albedo-Net
python start.py
```

Pour ne télécharger que certaines villes (environ 260 Mo chacune) : `python start.py --villes paris,lyon`.

L'application s'ouvre sur http://localhost:8000. Au premier lancement, `start.py` crée un
environnement Python, installe les dépendances et télécharge les modèles
(environ 3,6 Go, vérifiés par empreinte SHA-256). Les lancements suivants sont immédiats.

Sous Windows, utilisez `py -3.11 start.py` si la commande `python` n'est pas reconnue.

## Utilisation

1. Saisissez une adresse précise, avec numéro et code postal (par exemple `4 Rue de l'Hôtel de Ville 75004 Paris`).
2. Lisez l'albédo estimé, la vignette du toit et le niveau de confiance.

Quelques conseils :

- Utilisez l'adresse d'un **bâtiment**. Pour une place ou une rue sans numéro, aucun toit n'est trouvé : l'application l'indique et ne donne pas d'albédo (confiance « none »).
- Le menu **Modèle** permet de forcer un modèle précis (par exemple « Provence rurale » pour un village), au lieu du choix automatique selon l'adresse.
- Le niveau de confiance indique la qualité de l'association entre l'adresse et le bâtiment : `high`, `medium` ou `none`. Sans bâtiment (`none`), aucun albédo n'est donné.
- L'application accepte aussi des lots d'adresses et le scan d'une zone entière, avec export CSV.

## Villes couvertes

14 modèles sont fournis : Clermont-Ferrand, Grenoble, Lille, Lyon, Marseille, Metz,
Montpellier, Nantes, Nice, Paris, Provence rurale, Strasbourg, Toulouse et Tours.
Pour une adresse hors de ces villes, l'application utilise un modèle de repli (régional ou générique) ;
la précision y est moins bien connue.

## Avec Docker

```bash
python download_checkpoints.py
docker build -t albedonet .
docker run --rm -p 8000:8000 -v "${PWD}/checkpoints:/app/checkpoints" albedonet
```

Pour ne télécharger que certaines villes : `python download_checkpoints.py paris lyon`.

## Installation manuelle

```bash
python -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python download_checkpoints.py
uvicorn main:app --port 8000
```

Les modèles sont rangés dans `checkpoints/<ville>/best_finetune.pt`. Ils ne sont pas dans
le dépôt git : ils sont publiés dans la [release `models-v1`](https://github.com/SilvHugo06fr/Albedo-Net/releases/tag/models-v1).
Le classifieur de matériau (`models/material_classifier_v2_svm.joblib`, moins de 1 Mo) est, lui, inclus dans le dépôt.

`requirements.txt` couvre l'application et l'inférence. Les outils annexes (ancienne
application Streamlit, collecte OpenStreetMap, diagnostics d'entraînement) sont dans
[`requirements-legacy.txt`](requirements-legacy.txt).

## API

`main.py` sert l'interface (`static/index.html`) et une API REST :
`/api/single` (paramètre facultatif `city` pour forcer un modèle), `/api/cities` (liste des modèles), `/api/batch`, `/api/batch.csv`, `/api/zone`, `/api/zone.csv` et `/api/zone/stream`.
La documentation interactive est disponible sur http://localhost:8000/docs une fois l'application lancée.

## Limites à connaître

- L'albédo est une **estimation** faite à partir d'une image aérienne, pas une mesure. Il dépend de l'ombre, de la saison de prise de vue et de l'état du toit.
- **Aucune mesure réelle n'a servi de référence.** Les valeurs d'albédo utilisées pour entraîner et évaluer les modèles ont été calculées par des scripts, avec des lois physiques appliquées aux images, et non mesurées sur les toits avec un albédomètre. Les erreurs annoncées (MAE, R²) indiquent donc l'accord avec ce calcul, pas l'écart avec la réalité. Une validation sur des mesures de terrain reste à faire.
- **Le matériau est indicatif.** Le classifieur ne connaît que quatre classes (ardoise, béton, tuile terre cuite, zinc) : un toit d'un autre type (pierre, bac acier, toit végétalisé…) est rangé dans la classe la plus proche. Sur des toits de ces quatre classes, il a raison environ 65 fois sur 100 (validation croisée par quartiers), et 57 fois sur 100 dans une ville absente de l'entraînement. L'interface affiche un avertissement à côté du résultat.
- La qualité varie selon les villes et les matériaux. Les résultats sont filtrés par des plages de plausibilité.
- Le bâtiment est associé à l'adresse par géocodage ; une adresse imprécise peut donner un autre toit.
- Le projet n'est pas un outil de certification ni d'expertise énergétique.

Le détail de la méthode, des choix de conception et des points ouverts se trouve dans [`METHODOLOGIE.md`](METHODOLOGIE.md).

## Lancer les tests

```bash
pip install pytest
pytest tests/ -v
```

Les tests sont surtout des **audits** : étanchéité entre jeux d'entraînement et de test, cohérence des
clés de villes, non-régression par ville, cohérence de la confiance et des matériaux. Ils tournent
aussi automatiquement sur GitHub (`.github/workflows/data-and-thresholds-audit.yml`).
Les tests qui chargent les modèles (`test_city_model_smoke.py`) échouent si les fichiers
`.pt` sont absents : c'est voulu, pour qu'un modèle manquant soit visible.

## Structure du dépôt

```
start.py                  Installation et lancement en une commande
download_checkpoints.py   Téléchargement et vérification des modèles
main.py                   Backend FastAPI (point d'entrée)
static/index.html         Interface web

config.py                 Modèles par ville, repli régional
city_registry.py          Source unique des clés de villes
geocoding.py              Adresse -> coordonnées -> ville (API BAN)
ign_fetch.py              Recherche du bâtiment et de l'orthophoto IGN
patch_extraction.py       Découpe et normalisation du patch d'image
inference.py              Chargement du modèle et prédiction
materials.py              Classification du matériau de toiture
shadow_calibration.py     Correction d'albédo selon le matériau (ombre)
confidence.py             Score de confiance
postprocess_plausibility.py  Plages de plausibilité
heat_island_calibration.py   Seuils de détection d'îlots de chaleur
checkpoint_integrity.py   Vérification d'intégrité des modèles
zone_scan/                Scan d'une zone (agrégation multi-bâtiments)
pipeline.py               Orchestration adresse unique et lots

tests/                    Audits
training/                 Entraînement du classifieur de matériau
data_collection/          Outils de collecte et d'annotation
datasets/                 Jeu de données des matériaux
models/                   Architectures (ViT, MAE) et classifieur entraîné
utils/                    Utilitaires partagés
legacy/                   Ancienne application Streamlit (non maintenue)
```

## Données et licence

Le code est publié sous [licence MIT](LICENSE).

Cette licence ne couvre pas les données utilisées, qui gardent leurs propres conditions :
orthophotos et bâtiments de l'[IGN](https://geoservices.ign.fr/), géocodage de la
[Base Adresse Nationale](https://adresse.data.gouv.fr/) et matériaux issus d'[OpenStreetMap](https://www.openstreetmap.org/copyright)
(© contributeurs OpenStreetMap).
