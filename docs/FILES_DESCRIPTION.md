# Description des fichiers

Ce document décrit le rôle de chaque fichier principal du projet, de la collecte
des données jusqu'à l'entraînement et l'évaluation du modèle.

> Version Markdown de `FILES_DESCRIPTION.tex`. Le fichier `.tex` reste la source
> pour la compilation PDF ; ce fichier-ci est la version lisible directement sur GitHub.

## Vue générale

| Fichier | Rôle |
|---|---|
| `glasses_cleaning.py` | Filtre le CSV pour ne conserver que les vidéos sans lunettes. |
| `download_videos.py` | Télécharge les vidéos YouTube par classe à partir du CSV. |
| `timeTrack.py` | Détecte les segments vidéo avec visage visible (backend detection ou mesh). |
| `batch_process.py` | Applique `timeTrack` sur un lot de vidéos et exporte un Excel de segments. |
| `openface_batch_extract.py` | Extrait les CSV OpenFace pour toutes les vidéos (FeatureExtraction). |
| `preprocess_segments_sliding_window.py` | Pipeline en deux passes : extraction des clips depuis les segments Excel. |
| `assign_person_ids.py` | Attribue un `person_id` par correspondance de visages. |
| `Timesformer/dataset_builder.py` | Construit les splits train/val/test (70/20/10) de façon stratifiée. |
| `Timesformer/kfold_person_split.py` | Construit `k` folds de validation croisée disjoints par personne. |
| `Timesformer/dementia_clip_dataset.py` | Dataset PyTorch + sampling temporel + augmentations. |
| `Timesformer/train.py` | Entraînement TimeSformer avec gel/dégel progressif et early stopping. |
| `Timesformer/train_final.py` | Wrapper : fusionne train+val, entraîne le modèle final, évalue sur test. |
| `Timesformer/run_kfold.py` | Wrapper : lance `train.py` + `evaluate.py` sur chaque fold. |
| `Timesformer/summarize_kfold.py` | Agrège les résultats d'un run k-fold (moyenne, écart-type, meilleur fold). |
| `Timesformer/evaluate.py` | Évaluation complète (rapport, matrice de confusion, ROC, `results_eval.json`). |
| `requirements.txt` | Liste des dépendances Python. |

## Flux global du projet

1. Filtrer le CSV — `glasses_cleaning.py`
2. Télécharger les vidéos — `download_videos.py`
3. Détecter les segments visage — `timeTrack.py` / `batch_process.py`
4. Générer les CSV OpenFace (optionnel) — `openface_batch_extract.py`
5. Extraire les clips — `preprocess_segments_sliding_window.py`
6. Attribuer les `person_id` (optionnel) — `assign_person_ids.py`
7. Construire les splits — `dataset_builder.py` ou `kfold_person_split.py`
8. Entraînement — `train.py` (puis `train_final.py` / `run_kfold.py`)
9. Évaluation — `evaluate.py` (puis `summarize_kfold.py`)

## Descriptions détaillées

### `glasses_cleaning.py`

- Lit le CSV d'origine et conserve les lignes où `glasses = no`.
- Écrit un nouveau CSV filtré.
- Sert de pré-filtrage avant le téléchargement des vidéos.
- **Entrée :** `youtube_dementia_database.csv`
- **Sortie :** `YTDemtalk_filtred.csv`

### `download_videos.py`

- Télécharge les vidéos YouTube listées dans le CSV via `yt-dlp`.
- Sauvegarde dans `downloaded_videos/dementia` et `downloaded_videos/normotypical`.
- Conserve l'ordre du CSV via des noms de fichiers indexés.
- Mode `--resume` pour ignorer les fichiers déjà téléchargés ; les échecs sont
  journalisés dans `failed_downloads.txt`.
- **Entrée :** `YTDemtalk_filtred.csv`
- **Sortie :** `downloaded_videos/` (MP4 par classe)

### `timeTrack.py`

- Détecte les segments où le visage est clairement visible.
- Supporte deux backends : détection rapide ou face mesh.
- Accepte des fichiers locaux ou des URL YouTube (download/stream).
- Retourne des segments propres avec lissage des gaps.
- **Entrée :** vidéo MP4 (ou URL)
- **Sortie :** liste de segments (console) + API importable

### `batch_process.py`

- Applique `timeTrack.process_video` sur tout le CSV.
- Génère un Excel à deux feuilles (Dementia / Normotypical).
- Automatise la segmentation à grande échelle.
- **Entrée :** CSV vidéos + dossier vidéos
- **Sortie :** `segments_visage.xlsx`

### `openface_batch_extract.py`

- Lance OpenFace `FeatureExtraction` sur toutes les vidéos MP4.
- Génère un CSV par vidéo dans `openface_csv/`.
- Supprime les anciens CSV avant de relancer le batch.
- **Entrée :** `downloaded_videos/` (MP4)
- **Sortie :** `openface_csv/*.csv`

### `preprocess_segments_sliding_window.py`

- Pipeline en deux passes avec contrôles stricts.
- Passe 1 : localisation des pics expressifs depuis l'Excel (MediaPipe Face
  Landmarker + seuil basé MAD).
- Passe 2 : sélection équilibrée par classe + extraction des clips de 10 frames
  (stride 3).
- Effectue le recadrage stable et le resize 224×224 pendant l'extraction.
- Produit des logs d'audit (`NO_FACE`, biais de classe, `failed_items.csv`).
- Peut utiliser OpenFace via `--use-openface`.
- **Entrée :** Excel segments + vidéos (optionnel : CSV OpenFace)
- **Sortie :** clips PNG par classe + `selected_sequences.csv` + logs

### `assign_person_ids.py`

- Assigne un `person_id` conservateur via correspondance de visages.
- Utilise InsightFace + seuils cosinus stricts et un contrôle de marge.
- Évite les fuites de sujet entre train/val/test.
- **Entrée :** CSV filtré + vidéos `downloaded_videos/`
- **Sortie :** CSV enrichi avec `person_id`

### `Timesformer/dataset_builder.py`

- Construit les splits train/val/test (70/20/10).
- Split au niveau personne si `person_id` disponible.
- Équilibre les clips par classe via interleaving.
- **Entrée :** clips classés + CSV personnes (optionnel)
- **Sortie :** `splits/{train,val,test}.json`

### `Timesformer/kfold_person_split.py`

- Même logique de regroupement par personne, mais produit `k` folds de
  validation croisée au lieu d'un seul split.
- **Entrée :** clips classés + CSV personnes (optionnel)
- **Sortie :** `splits_kfold/fold_XX/{train,val,test}.json`

### `Timesformer/dementia_clip_dataset.py`

- Dataset PyTorch pour TimeSformer.
- Charge les clips et retourne un tenseur au format `[T,C,H,W]`.
- Ajoute jitter temporel et drop de frames (train uniquement).
- Augmentations spatiales fortes sur train, déterministes sur val/test.
- **Entrée :** `splits/*.json` + dossiers de frames
- **Sortie :** batches PyTorch `video`, `label`

### `Timesformer/train.py`

- Entraîne TimeSformer en classification binaire.
- Supporte class weights, gradient checkpointing et courbe de loss.
- Dégel progressif : backbone gelé, dégel des derniers blocks sur plateau.
- Sauvegarde le meilleur checkpoint sur `val_loss` et évalue sur test.
- **Entrée :** `splits/*.json` + frames
- **Sortie :** `best_model.pt`, `results.json`, `tb_logs/`, `loss_curve.png`

### `Timesformer/train_final.py`

- Fusionne `train.json` + `val.json` pour entraîner un modèle final sur toutes
  les données disponibles, puis l'évalue sur le test set.
- N'implémente pas l'entraînement : appelle `train.py` et `evaluate.py` en
  sous-processus (doit donc être lancé depuis le dossier `Timesformer/`).
- **Entrée :** `splits/*.json`
- **Sortie :** `runs/final/` (checkpoint + évaluation)

### `Timesformer/run_kfold.py`

- Lance un cycle `train.py` + `evaluate.py` par `fold_XX`.
- Affiche l'accuracy et la balanced accuracy moyennes sur l'ensemble des folds.
- **Entrée :** `splits_kfold/`
- **Sortie :** `runs_kfold/fold_XX/`

### `Timesformer/summarize_kfold.py`

- Agrège les résultats d'un run k-fold : moyenne, écart-type et meilleur fold
  selon la métrique choisie.
- **Entrée :** dossier de sortie de `run_kfold.py`
- **Sortie :** résumé console

### `Timesformer/evaluate.py`

- Charge un checkpoint et évalue sur le test set.
- Génère rapport de classification, matrice de confusion, ROC et scores par classe.
- Supporte la sélection de seuil (`argmax`, `fixed`, `auto`).
- **Entrée :** checkpoint + `splits/test.json`
- **Sortie :** `results_eval.json` + figures PNG

### `requirements.txt`

- Liste complète des dépendances Python pour le pipeline de préprocessing.
- `Timesformer/requirements.txt` ne contient que les dépendances
  d'entraînement/évaluation.
