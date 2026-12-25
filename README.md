# Zero-Shot Cross-Domain and Cross-Lingual Generalization in Speech Emotion Recognition: From Acted English Speech to Indonesian Broadcast Presidential Debates

This repository accompanies the manuscript *"Zero-Shot Cross-Domain and Cross-Lingual Generalization in Speech Emotion Recognition: From Acted English Speech to Indonesian Broadcast Presidential Debates"*. It provides the training, evaluation, synthetic broadcast-degradation, and statistical-analysis code, the de-identified 2024 Indonesian debate annotation metadata, and archival materials **S1–S5**.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── code/
│   ├── 01_degrade_ravdess.py     # Deterministic broadcast degradation (ravdess_degraded)
│   ├── 02_feature_extraction     # MFCC, Log-Mel, and frozen Wav2Vec2 XLSR-53 extraction
│   ├── 03_train_models           # Speaker-independent training (4 primary + 2 controls)
│   ├── 04_evaluate_and_stats     # Zero-shot evaluation, bootstrap CIs, Holm-McNemar, acoustics
│ 
└── archival_materials/
    ├── S1_annotation_guidelines.pdf      # Full Google Form instructions & acoustic criteria
    ├── S2_degradation_specification.pdf  # Exact SHA-256 reverb, noise, and MP3 parameters
    ├── S3_architecture_and_environment.pdf # Layer-by-layer neural specs & Kaggle/local versions
    ├── S4_acoustic_features_table.csv    # 15 acoustic/Log-Mel features across 4 corpora (N = 3,832)
    ├── S4_figure_S1_tsne_umap.png        # 2D t-SNE and UMAP embedding projections (Seed 42)
    ├── S5_centroid_diagnostics.csv       # Pre-softmax centroid distance/cosine diagnostics (Seed 42)
    ├── S5_mcnemar_holm_results.csv       # Full 15-pair exact McNemar & Holm-Bonferroni tables
    └── anotasi_metadata_debat.xlsx
