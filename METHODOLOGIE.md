# Méthodologie

## De l'adresse à l'albédo

1. **Géocodage** (`geocoding.py`) : la Base Adresse Nationale donne les coordonnées et la commune. Sans modèle pour la commune, un modèle de la région est utilisé.
2. **Bâtiment et image** (`ign_fetch.py`) : le bâtiment et son orthophoto viennent de l'IGN.
3. **Patch** (`patch_extraction.py`) : une image 64×64 centrée sur le toit, normalisée entre 0 et 1.
4. **Albédo** (`inference.py`) : un encodeur MAE affiné par ville, suivi d'une tête de régression.
5. **Matériau** (`materials.py`) : un SVM sur des mesures de couleur et de texture.
6. **Corrections** (`shadow_calibration.py`, `postprocess_plausibility.py`) : ombre et plausibilité selon le matériau.
7. **Confiance** (`confidence.py`) : qualité de la correspondance avec le bâtiment et fiabilité du matériau.

Le scan de zone (`zone_scan/`) applique la même chaîne à tous les bâtiments autour d'une adresse et repère les îlots de chaleur.

## Classifieur de matériau

Entraînement : `python train_material_classifier.py`. L'évaluation est une validation croisée par quartiers, plus un test sur une ville laissée de côté. Les résultats sont dans `training/model_registry_svm.json`. Les étiquettes viennent d'OpenStreetMap et n'ont pas été vérifiées une à une.

## Points ouverts

- L'albédo de référence vient de calculs sur les images : aucune validation sur des mesures de terrain.
- Le facteur de correction d'ombre et les seuils n'ont pas été calibrés sur des mesures.
- Le matériau se limite à quatre classes et reste peu fiable, surtout pour le béton.
- Le modèle Beauce n'est pas proposé : sa sortie était quasi nulle quelle que soit l'image.
- Les modèles de ville ne sont pas testés sur GitHub, faute d'être dans le dépôt.
