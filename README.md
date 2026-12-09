# Photomosaïque anamorphique 3D par 2D Gaussian Splatting texturé

Prototype de recherche en PyTorch pur. Un volume de **surfels planaires texturés**
(vignettes 2DGS) est optimisé pour reconstruire une image cible depuis une ou
plusieurs caméras. Chaque surfel porte une **vraie photo** d'un catalogue fini.
Depuis le point de vue canonique, les photos s'alignent et composent l'image ;
en orbite, la scène se disloque en un nuage 3D avec parallaxe.

> État actuel : prototype CPU/GPU fonctionnel, testé sur des données synthétiques.
> Le rastériseur exact PyTorch est prévu pour `N <= ~1500` splats. Le noyau CUDA
> haute performance reste à écrire.

**Résultat de référence versionné** : `runs/smoke/` contient un entraînement
CPU de 120 itérations sur 64 splats et 64 photos (`PSNR ≈ 19,7`, `SSIM ≈ 0,49`,
couverture ≈ 0,91, 64 textures uniques, 0 répétition), avec le rendu, le
checkpoint, la vidéo orbitale et les métriques. Le dataset synthétique
correspondant est dans `assets/demo/`.

---

## 1. Ce qui est déjà implémenté

| Composant | Fichier | État |
|---|---|---|
| Caméra sténopé, rayons, projection | `photomosaic/camera.py` | ✅ |
| Surfel planaire : centre, quaternion, demi-axes, opacité | `photomosaic/model.py` | ✅ |
| Catalogue de textures + aspect natif | `photomosaic/catalog.py` | ✅ |
| Descripteurs CIELAB 4×4 | `photomosaic/color.py` | ✅ |
| Descripteurs DINOv2 optionnels | `photomosaic/catalog.py` | ✅ (téléchargement) |
| Rendu différentiable rayon-plan + masque super-gaussien | `photomosaic/renderer.py` | ✅ |
| Alpha-blending frontal vectorisé (`cumprod`) | `photomosaic/renderer.py` | ✅ |
| Appariement hongrois sans répétition | `photomosaic/assignment.py` | ✅ |
| Appariement Sinkhorn | `photomosaic/assignment.py` | ✅ |
| Pertes photo / ratio / angle / over / profondeur | `photomosaic/losses.py` | ✅ |
| Entraînement hybride continu ↔ discret | `photomosaic/trainer.py` | ✅ |
| Checkpoints, previews, métriques PSNR/SSIM | `photomosaic/trainer.py` | ✅ |
| Vidéo orbitale + planche contact | `photomosaic/visualize.py` | ✅ |
| Dataset synthétique hors ligne | `photomosaic/synthetic.py` | ✅ |
| Tests unitaires et smoke test | `tests/test_core.py` | ✅ |

Non implémenté à ce stade : noyau CUDA/gsplat, LPIPS, initialisation conjointe
multi-POV, export `.ply`/`.splat`, interface web.

---

## 2. Installation

```bash
cd /projects/photomosaic
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
# optionnel pour les tests :
.venv/bin/pip install pytest
```

Sur une machine GPU, installer la roue PyTorch CUDA correspondante depuis
<https://pytorch.org/get-started/locally/>. Le code choisit automatiquement
`cuda`, `mps` ou `cpu` avec `--device auto`.

---

## 3. Démarrage rapide

### 3.1 Jeu de données synthétique

```bash
cd /projects/photomosaic
.venv/bin/python -m photomosaic demo \
  --out assets/demo --count 120 --size 256 --seed 7
```

Cela crée :

```
assets/demo/
├── target.png            # portrait graphique 256×256
├── target_second.png     # seconde vue pour le test multi-POV
└── catalogue/
    ├── photo_0000.png    # formats variés (4:3, 3:4, 16:10, ...)
    └── ...
```

### 3.2 Entraînement rapide CPU

```bash
.venv/bin/python -m photomosaic train \
  --target assets/demo/target.png \
  --catalogue assets/demo/catalogue \
  --out runs/quick \
  --preset quick \
  --splats 64 --image-size 64 --texture-size 64 \
  --iterations 120 --phase1 40 --assignment-every 40 \
  --orbit-frames 24
```

Sur la machine de développement (CPU, 11 Go), ce run prend ~15 s.
Sorties principales :

```
runs/quick/
├── config.json
├── catalog.pt
├── target.png
├── render_pov0.png
├── coverage.png
├── preview_00000.png ...
├── history.csv
├── metrics.json
├── last_assignment.json    # photo -> splat, noms, répétitions
├── checkpoint.pt
└── orbit/
    ├── frames/00000.png ...
    ├── orbit_contact_sheet.png
    └── orbit.mp4
```

### 3.3 Dataset réel : Imagenette 160 px

Le test réel versionné utilise **Imagenette** (sous-ensemble 10 classes
d'ImageNet, images réelles 160 px). Le script suivant télécharge l'archive
(~99 Mo), extrait les images et fabrique un sous-ensemble équilibré de
600 photos + une cible carrée 256×256 :

```bash
cd /projects/photomosaic
./scripts/download_imagenette.sh
```

Cible utilisée : église `n03028079_31602.JPEG`, recadrée au centre.
Le catalogue est tiré du split `train`, la cible du split `val`, donc aucune
photo du catalogue n'est identique à la cible.

Entraînement CPU de référence (~5 min 20 s sur 2 vCPU) :

```bash
.venv/bin/python -m photomosaic train \
  --target data/imagenette_church_600/target.png \
  --catalogue data/imagenette_church_600/catalogue \
  --out runs/real_imagenette_church \
  --preset demo \
  --splats 225 --image-size 128 --texture-size 128 \
  --iterations 300 --phase1 120 --assignment-every 60 \
  --chunk-size 1024 --orbit-frames 16 --orbit-elevation 10
```

Les données réelles restent dans `data/` (ignoré par Git). Les métriques, rendus
et vidéos orbitales sont versionnés dans `results/real_imagenette/` ; les images
sources ne sont pas redistribuées. Source et licence :
<https://github.com/fastai/imagenette>.

| Cible | PSNR | SSIM | alpha | Σ poids | uniques | temps |
|---|---:|---:|---:|---:|---:|---:|
| église | 13.61 | 0.335 | 0.913 | 1.503 | 225/600 | 5 min 18 s |
| parachute | 11.82 | 0.232 | 0.945 | 1.559 | 225/600 | 5 min 18 s |

Le PSNR est limité par le catalogue réel hétérogène : les vignettes conservent
leur contenu propre. Un run antérieur, moins contraint, atteignait PSNR 15.77 /
SSIM 0.629 mais avec 27 % de pixels non couverts et des plans très inclinés.
Voir `results/real_imagenette/README.md` pour l'analyse et les artefacts.

### 3.4 Run plus représentatif (GPU conseillé)

```bash
.venv/bin/python -m photomosaic train \
  --target assets/demo/target.png \
  --catalogue assets/demo/catalogue \
  --out runs/demo \
  --preset full \
  --splats 900 --image-size 256 --texture-size 256 \
  --iterations 3000 --phase1 1000 --assignment-every 250
```

Avec un catalogue réel :

```bash
.venv/bin/python -m photomosaic train \
  --target data/ma_cible.jpg \
  --catalogue data/photos_reelles/ \
  --out runs/reel --preset full --device cuda
```

Formats acceptés : `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`
(récursif).

### 3.5 Rendu orbital depuis un checkpoint

```bash
.venv/bin/python -m photomosaic orbit \
  --checkpoint runs/quick/checkpoint.pt \
  --frames 72 --elevation 12
```

### 3.6 Tests

```bash
.venv/bin/python -m pytest -q
# ou
.venv/bin/python -m unittest discover -s tests -v
```

Les tests utilisent uniquement le CPU, ne téléchargent rien et couvrent :
projection caméra, conversion CIELAB, gradients du rendu, unicité de
l'appariement, entraînement minimal et sauvegarde.

---

## 4. Modèle mathématique

### 4.1 Surfel texturé

Chaque vignette `i` possède :

- un centre `mu_i ∈ R^3` ;
- une rotation `q_i` (quaternion `w,x,y,z`) donnant les axes locaux
  `(u_i, v_i, n_i)` ;
- deux demi-axes `s_x,i`, `s_y,i` (échelle autorisée à varier) ;
- une opacité globale `alpha_i ∈ [0,1]` ;
- une couleur unie `c_i` pour la phase d'amorçage ;
- un index discret de texture `k_i` et le ratio natif de la photo associée.

La texture est stockée en carré `S×S` pour un `grid_sample` homogène, mais le
ratio natif `w/h` est conservé. La contrainte `s_x/s_y = ratio_natif` empêche
les vignettes « spaghetti ».

### 4.2 Intersection rayon-plan

Pour un pixel de rayon monde `(o, d)` :

```
t_i = n_i · (mu_i - o) / (n_i · d)
P_i = o + t_i d
u_i = u_axis_i · (P_i - mu_i) / s_x,i
v_i = v_axis_i · (P_i - mu_i) / s_y,i
```

Le masque rectangulaire différentiable est :

```
m_i(u,v) = exp(-(|u|^p + |v|^p))   si |u|<=1 et |v|<=1, sinon 0
alpha_i(u,v) = alpha_i * m_i(u,v)
```

avec `p = 6` par défaut. Les intersections valides sont triées par `t`, puis
composées frontalement :

```
C = Σ_i alpha_i Π_{j<i}(1-alpha_j) c_i
```

L'implémentation vectorise ce tri par pixel et le produit cumulé, ce qui rend
tout le pipeline différentiable par rapport à `mu, q, s, alpha` et aux
couleurs de la phase 1.

### 4.3 Appariement global

Toutes les `assignment_every` itérations (et au passage de phase) :

1. projection du centre de chaque splat dans la caméra cible ;
2. extraction d'un patch local de la cible ;
3. descripteur CIELAB 4×4 (48 dims) ;
4. éventuellement embedding DINOv2 du patch ;
5. matrice de coût `N × M` contre les descripteurs du catalogue ;
6. solveur hongrois (un-à-un) ou Sinkhorn (transport entropique).

Le solveur hongrois garantit **zéro répétition** quand `N <= M`. Sinkhorn est
utile pour les grands `N` ; la récupération discrète est ensuite rendue unique
par affectation gloutonne quand c'est possible.

### 4.4 Pertes

```
L_total = L_photo
        + λ_ratio  L_ratio
        + λ_angle  L_angle
        + λ_over   L_over
        + λ_depth  L_depth
        + λ_cover  L_cover
```

- `L_photo = 0.8 L1 + 0.2 (1 - SSIM)` ;
- `L_ratio = mean(log(s_x/s_y) - log(ratio_natif))²` ;
- `L_angle = mean(relu(cos 60° - |n_i · d_cam|)²)` ; un splat doit rester
  lisible depuis **au moins une** caméra cible ;
- `L_over = mean(alpha_i(1-alpha_i)) + mean(relu(Σ alpha - 1.5)²)` ;
- `L_depth = relu(std(z) - 0.08)²` pour éviter l'effondrement sur un plan 2D ;
- `L_cover = mean(1 - alpha_pixel)` pour limiter les trous.

### 4.5 Boucle hybride

| Phase | Itérations | Rendu | Appariement |
|---|---|---|---|
| 1 — amorçage | `0 → phase1` | couleur unie | toutes les `assignment_every` |
| 2 — appariement | périodique | couleur unie puis texturé | hongrois/Sinkhorn |
| 3 — raffinement | `phase1 → fin` | textures figées | photo figée par splat |

Conformément au protocole, l'appariement est fermé après la phase 2 : plus
aucune réassignation pendant le raffinement. Pour expérimenter une alternative,
`--reassign-phase3` réactive les affectations périodiques. L'optimisation
géométrique et l'affectation restent alternées : aucun gradient ne traverse le
choix discret.

---

## 5. Protocole de validation proposé

### Test 1 — Reconstruction mono-POV et parallaxe

```bash
.venv/bin/python -m photomosaic train \
  --target assets/demo/target.png \
  --catalogue assets/demo/catalogue \
  --out runs/test1 --preset demo \
  --splats 400 --iterations 1500 --phase1 500 \
  --orbit-frames 72
```

À vérifier :

- `metrics.json` : PSNR et SSIM depuis la caméra cible ;
- `orbit.mp4` / `orbit_contact_sheet.png` : dislocation et parallaxe ;
- `last_assignment.json` : nombre de photos uniques et répétitions ;
- `coverage.png` : zones non couvertes.

Le catalogue synthétique n'est pas un benchmark esthétique : il sert à valider
la mécanique. Pour un vrai test, utiliser 1000 photos réelles.

### Test 2 — Ablations

```bash
# Sans L_over
.venv/bin/python -m photomosaic train ... --out runs/ablate_no_over --no-over

# Sans L_depth
.venv/bin/python -m photomosaic train ... --out runs/ablate_no_depth --no-depth

# Appariement Sinkhorn au lieu du hongrois
.venv/bin/python -m photomosaic train ... --out runs/ablate_sinkhorn \
  --assignment-method sinkhorn
```

Comparer dans chaque `metrics.json` :

- `repeated_textures` (répétition des vignettes) ;
- `weight_sum_pov0` (superposition) ;
- PSNR/SSIM ;
- netteté individuelle des tuiles dans les images orbitales.

Les options `--no-ratio`, `--no-angle`, `--no-coverage` existent aussi.
Pour agréger les résultats :

```bash
.venv/bin/python scripts/compare_runs.py \
  runs/ablate_no_over runs/ablate_no_depth runs/ablate_sinkhorn
```

### Test 3 — Anamorphose multi-POV

```bash
.venv/bin/python -m photomosaic train \
  --target assets/demo/target.png \
  --catalogue assets/demo/catalogue \
  --second-target assets/demo/target_second.png \
  --second-angle 45 \
  --out runs/test3 --preset demo --splats 400
```

Le Trainer accepte une liste de caméras et moyenne `L_photo` sur les vues.
Chaque splat doit être lisible depuis au moins une caméra (`L_angle` prend le
minimum sur les vues). L'initialisation actuelle est faite depuis la première
caméra : pour un vrai test 3, il faudra ajouter une initialisation conjointe
(ou une phase d'amorçage par vue). C'est le prochain chantier.

---

## 6. Structure du dépôt

```
photomosaic/
├── photomosaic/
│   ├── assignment.py    # Sinkhorn, hongrois, coût descripteurs
│   ├── camera.py        # sténopé, rayons, projection
│   ├── catalog.py       # chargement photos, CIELAB, DINOv2
│   ├── cli.py           # demo / train / orbit
│   ├── color.py         # sRGB -> CIELAB
│   ├── config.py        # dataclasses et presets
│   ├── descriptors.py   # patchs cibles, projection
│   ├── geometry.py      # quaternions, look-at
│   ├── losses.py        # L_photo, L_ratio, L_angle, L_over, L_depth
│   ├── model.py         # surfels 2DGS
│   ├── renderer.py      # rastériseur rayon-plan
│   ├── synthetic.py     # dataset procédural
│   ├── trainer.py       # boucle hybride, checkpoints
│   ├── utils.py         # images, contact sheet, ffmpeg
│   └── visualize.py     # orbite
├── scripts/
│   ├── download_imagenette.sh  # téléchargement + préparation du test réel
│   ├── prepare_dataset.py      # sous-ensemble ImageFolder reproductible
│   ├── run_real_test.sh        # test Imagenette de référence
│   ├── run_smoke.sh
│   └── compare_runs.py
├── tests/test_core.py
├── pyproject.toml
└── requirements.txt
```

---

## 7. Limites connues et prochaines étapes

1. **Performance** : le rendu exact est `O(H·W·N)` avec tri par pixel. Pour
   `N > 5000`, porter le lookup UV dans un noyau CUDA inspiré de gsplat/2DGS.
2. **DINOv2** : l'encodeur optionnel (`--dino`) télécharge un ViT-S/14 via
   `torch.hub` ; sans réseau, le pipeline bascule proprement sur CIELAB.
3. **LPIPS** manquant : à ajouter via `lpips` ou `torchmetrics`.
4. **Multi-POV** : l'initialisation depuis une seule caméra est un biais.
   Prévoir une initialisation par échantillonnage dans le volume et une
   optimisation par vue.
5. **Mémoire catalogue** : les textures assignées sont rassemblées à chaque
   forward (`N` textures). Pour de grands catalogues, utiliser un atlas GPU ou
   un cache par lot.
6. **Sélection discrète** : réassigner toutes les 250 itérations est un choix
   de prototype. Une variante Gumbel-Sinkhorn ou un apprentissage de
   disponibilité par photo serait plus élégant.
7. **Anti-triche** : les pertes actuelles sont des pénalités simples. Pour un
   article, ajouter une étude d'ablation systématique et des métriques de
   diversité/netteté par tuile.

---

## 8. Reproductibilité

Le seed est configurable (`--seed`) et contrôle Python, NumPy et PyTorch.
Le checkpoint contient le state dict du modèle, sa configuration, les caméras,
les cibles et l'historique. `catalog.pt` est sauvegardé à côté pour permettre
un rendu orbital sans relire les images sources.
