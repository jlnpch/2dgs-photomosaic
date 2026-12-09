# Test réel Imagenette

Deux sous-ensembles réels ont été préparés depuis **Imagenette 160 px**
(sous-ensemble 10 classes d'ImageNet, <https://github.com/fastai/imagenette>) :

- catalogue : 600 photos du split `train`, 60 par classe ;
- cible : une photo du split `val`, recadrée au centre en carré 256×256 ;
- aucune image source n'est redistribuée dans ce dépôt. Pour reproduire :
  `./scripts/download_imagenette.sh` puis `./scripts/run_real_test.sh`.

## Configuration

| Paramètre | Valeur |
|---|---|
| splats | 225 |
| résolution cible | 128×128 |
| textures | 128×128 |
| itérations | 300 (phase 1 : 120) |
| appariement | hongrois, toutes les 60 itérations |
| `max_scale` | 0.55 |
| `lambda_angle` | 0.35 |
| `lambda_coverage` | 0.20 |
| appareil | CPU (2 vCPU) |

## Résultats

| Cible | PSNR | SSIM | alpha moyen | Σ poids moyen | photos uniques | répétitions | temps |
|---|---:|---:|---:|---:|---:|---:|---:|
| église | 13.61 | 0.335 | 0.913 | 1.503 | 225 / 600 | 0 | 5 min 18 s |
| parachute | 11.82 | 0.232 | 0.945 | 1.559 | 225 / 600 | 0 | 5 min 18 s |

Fichiers :

- `church/render_pov0.png` : rendu depuis le POV canonique ;
- `church/orbit.mp4` et `church/orbit_contact_sheet.png` : dislocation 3D ;
- `church/history.csv` : pertes par itération ;
- `church/last_assignment.json` : photo assignée à chaque splat ;
- idem pour `parachute/`.

## Lecture critique

Le PSNR est volontairement modeste : le catalogue est constitué de photos
réelles quelconques (10 classes), pas de vignettes synthétiques calibrées pour
la cible. Chaque vignette conserve son contenu propre ; la mosaïque reproduit
donc les masses de couleur et la silhouette, pas les détails pixel à pixel.

Un run initial de 500 itérations avec des régularisations plus faibles
(`max_scale=2.0`, `lambda_angle=0.03`, `lambda_coverage=0.05`) obtenait un
meilleur PSNR (15.77) et SSIM (0.629), mais avec **27 % de pixels non couverts**
et des tuiles très inclinées qui « trichait » en transparence. Le réglage
versionné ici privilégie une mosaïque plus couvrante et plus frontale.

Pour un rendu plus proche d'une photomosaïque classique, les prochaines pistes
sont : plus de splats (400-900), une cible 256×256, DINOv2 pour l'appariement
structurel, et éventuellement une phase de réassignation après la géométrie.
