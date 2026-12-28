# Rapport Quantitatif — Comparaison des Modèles d'Upscaling

## Points clés objectifs
- **Meilleure fidélité pixel (PSNR)** : **SwinIR**
- **Meilleure similarité structurelle (SSIM)** : **SwinIR**
- **Meilleure netteté / réduction de flou (Crete)** : **Real-ESRGAN**
- **Modèle le plus rapide** : **Bicubic**
- **Meilleur compromis global pondéré** : **Bicubic**

## 1. Profil des architectures
| label | architecture | native_scale | params_m | weights_mb | cold_load_ms | device |
| --- | --- | --- | --- | --- | --- | --- |
| Bicubic | Interpolation classique | Any | 0.0 | 0.0 | 0.0 | CPU |
| Tartiflette 5 | CNN Résiduel (SRNet) | 2 | 0.742 | 2.84 | 24.1 | CPU |
| SwinIR | Vision Transformer | 4 | 11.9 | 56.85 | 5329.7 | CPU |
| Real-ESRGAN | GAN (RRDBNet) | 4 | 16.698 | 63.94 | 350.3 | CPU |

## 2. Synthèse quantitative multi-critères
| Modèle | Params (M) | Poids (Mo) | PSNR pix (dB) ↑ | SSIM pix ↑ | Blockiness ↓ | PSNR flou (dB) ↑ | Flou Crete ↓ | Ratio netteté (≈1) | Temps moy. (ms) ↓ | Score global /100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bicubic | 0.0 | 0.0 | 27.55 | 0.78 | 1.23 | 28.139 | 0.657 | 0.4 | 0.96 | 56.8 |
| Tartiflette 5 | 0.742 | 2.84 | 28.062 | 0.789 | 1.416 | 28.613 | 0.615 | 0.459 | 125.99 | 45.5 |
| SwinIR | 11.9 | 56.85 | 28.879 | 0.823 | 1.171 | 28.988 | 0.61 | 0.518 | 3851.343 | 49.3 |
| Real-ESRGAN | 16.698 | 63.94 | 24.158 | 0.688 | 1.082 | 26.627 | 0.35 | 1.152 | 2772.59 | 33.3 |

## 3. Graphiques générés (`charts/`)
1. `01_pixelisation_quality.png` — PSNR, SSIM et Blockiness selon le taux de pixélisation
2. `02_blur_robustness.png` — PSNR, Indice de flou (Crete) et Ratio de netteté selon le flou gaussien σ
3. `03_speed_vs_size.png` — Latence (ms) et Débit (Mpx/s) selon la taille d'entrée
4. `04_pareto_quality_speed.png` — Front de Pareto Qualité vs Vitesse
5. `05_radar_models.png` — Comparaison Radar 5 axes normalisés (0–100)
6. `06_visual_comparison.png` — Planche visuelle comparative + zoom central + métriques annotées
