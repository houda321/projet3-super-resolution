# Projet 3 — Super-Résolution d'Images (Single-Image Super-Resolution)

Ce projet implémente, entraîne et compare plusieurs approches de **super-résolution d'images** (passage d'une image basse résolution LR vers une image haute résolution HR), depuis une baseline classique par interpolation jusqu'à des architectures profondes légères, accompagnées d'une interface de démonstration interactive sous **Gradio**.

---

## Architecture du dépôt

```text
projet3-super-resolution/
├── configs/                  # Fichiers de configuration des expériences
├── data/                     # Scripts de téléchargement et préparation des datasets (DIV2K, Set5, Set14)
│   └── download_data.py
├── demo/                     # Application web interactive Gradio
│   └── app.py
├── docs/                     # Documentation complémentaire
├── notebooks/                # Notebooks d'entraînement et d'expérimentation
├── report/                   # Rapport final du projet
├── results/                  # Résultats quantitatifs (comparaison_modeles.csv) et planches visuelles
├── src/                      # Modules Python réutilisables
│   ├── dataset.py            # Chargement des paires LR / HR et transformations
│   ├── metrics.py            # Calcul des métriques PSNR, SSIM et LPIPS
│   └── models.py             # Définition des architectures (CNN, GAN, Diffusion)
├── projet3_Visuelle.ipynb    # Notebook d'analyse comparative et de visualisation
└── README.md