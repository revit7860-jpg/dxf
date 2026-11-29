# PNG → DXF

Convertit une image (photo ou dessin au trait) en **polylignes DXF cotées en centimètres**, avec arcs réels, blocs et calques. Pensé au départ pour vectoriser des meubles (canapés) destinés à AutoCAD / 3ds Max.

Deux façons de l'utiliser : une **interface graphique** (`png2dxf_gui.py`, aucune ligne de commande) ou le **moteur en CLI** (`convert_v3_1.py`).

## Ce que produit la conversion

- Un **bloc** (nom par défaut `CANAPE`) inséré à l'origine, centré sur l'objet.
- Des **calques** : `<nom>` (contour, épaisseur 0,35), `ASSISE` (couture intérieure), `DETAIL` (plis, coutures, traits), `COTATION`, `TEXTE`.
- Un DXF **R2010**, unités **cm** (`$INSUNITS = 5`, `$MEASUREMENT = 1`).
- Les **cotes** largeur / profondeur et une étiquette texte.

## Prérequis

- Python **3.10 ou plus** (annotations `list[str]`, `float | None`).
- `tkinter` (fourni avec Python sous Windows ; sous Linux : `sudo apt install python3-tk`).

```bash
pip install -r requirements.txt
# optionnel, pour le glisser-déposer :
pip install tkinterdnd2
```

## Interface graphique

```bat
lancer.bat
```

ou

```bash
python png2dxf_gui.py
```

1. Charger une image : **Ctrl+V** (presse-papiers), bouton **Ouvrir un fichier…**, ou glisser-déposer.
2. Saisir la **largeur réelle de l'objet en cm** — c'est elle qui fixe l'échelle.
3. Choisir le type d'image et un pré-réglage, puis **Convertir en DXF**.

| Réglage | Rôle |
|---|---|
| Type d'image | `auto`, `photo`, `plan` — `auto` détecte un dessin au trait |
| Pré-réglage | *Précis* (plans au trait), *Fidèle au pixel*, *Brouillon* (léger) |
| Contour seul | Ignore l'assise et les détails |
| Contour net | Nettoie le bruit JPEG et place le contour sur l'axe du trait |
| Lignes continues | Supprime les faux nœuds du squelette (anti-pointillé) |
| Plis et coutures | Détecte les creux d'une photo (plis de tissu) sans IA |
| Avancé | Lissage, tolérance arcs, collage, prolongation, seuil de traits, échelle des plis |

Après conversion, l'aperçu du DXF s'affiche et le journal indique le nombre d'entités ; en mode `plan`, un **rapport de qualité** est calculé (traits retrouvés, fidélité, part de micro-segments).

## Ligne de commande

```bash
python convert_v3_1.py entree.png sortie.dxf --width-cm 90
```

Exemples :

```bash
# photo de canapé, largeur réelle 260 cm, réglage fidèle
python convert_v3_1.py canape.jpg canape.dxf --width-cm 260

# plan au trait, contour seul, sortie légère
python convert_v3_1.py plan.png plan.dxf --width-cm 180 --mode plan --preset draft --no-detail

# nom de bloc personnalisé + arcs plus tolérants
python convert_v3_1.py fauteuil.png fauteuil.dxf --width-cm 75 --name FAUTEUIL --arc-tol-mm 2.5
```

### Options

| Option | Défaut | Effet |
|---|---|---|
| `--width-cm` | `260` | Largeur réelle de l'objet (échelle) |
| `--mode` | `auto` | `photo` = silhouette + assise ; `plan` = vectorisation des traits |
| `--preset` | `fidele` | `fidele`, `propre` (plus simple), `draft` (rapide) |
| `--name` | `CANAPE` | Nom du bloc et du calque principal |
| `--no-detail` | — | Ne pas extraire l'assise / les traits |
| `--tolerance-mm` | `2.0` | Écart max contour/arcs en mode photo |
| `--smooth-px` | `0` | Lissage gaussien forcé (0 = aucun en mode plan) |
| `--step-cm` | `0` | Pas de ré-échantillonnage en cm (0 = auto) |
| `--arc-tol-mm` | preset | Écart max des arcs en mode plan |
| `--line-tol-px` | preset | Au-delà, un trait est traité comme courbe |
| `--snap-px` / `--join-px` | preset | Collage des extrémités / prolongation aux intersections |
| `--line-threshold` | `150` | Seuil des traits (image de type plan) |
| `--stroke-threshold` | `0` | Seuil de vectorisation (0 = Otsu) |
| `--seam-threshold` | `18` | Seuil de détection de couture (photo) |
| `--no-subpixel` | — | Désactiver le recentrage sous-pixel |
| `--native-details` | — | Éclater les traits courbes en LINE/ARC indépendants |
| `--min-detail-mm` | `0` | Longueur mini d'un détail (utile pour ignorer les hachures) |

## Comment ça marche

1. **Masque** : alpha si l'image en a un, sinon seuillage du fond clair + remplissage du contour principal.
2. **Échelle** : `largeur_cm / largeur_px` de la boîte englobante de l'objet, jamais de la toile.
3. **Contour** : lissage adapté (photo) ou Douglas-Peucker sans lissage (plan), puis segmentation en droites et **arcs stockés en bulge** (vrais arcs dans le DXF, pas des polygones).
4. **Détails** : couture d'assise (photo), vectorisation des traits (plan), plis par analyse des creux (Laplacien gaussien + squelette élagué).
5. **Écriture** : bloc + calques + cotes + texte, en centimètres.

## Limites connues

- La **largeur réelle est obligatoire** : sans elle, l'échelle est arbitraire.
- Une photo donne une **interprétation** de la silhouette, pas une reconstruction exacte ; un dessin au trait donne un résultat bien plus fidèle.
- Le rendu dépend du contraste : un objet clair sur fond clair, ou une ombre portée marquée, dégradent le contour.
- Pas de 3D, pas de reconnaissance de type d'objet : c'est de la vectorisation, pas de la modélisation.
- Les hachures denses d'un plan génèrent beaucoup d'entités ; utiliser `--min-detail-mm` pour les filtrer.

## Dépannage

| Symptôme | Cause probable |
|---|---|
| « Aucun objet détecté » | Fond trop proche de l'objet, ou image vide |
| Contour en dents de scie | Passer en pré-réglage *Précis* / `--preset propre` |
| Trop d'entités minuscules | `--min-detail-mm 5` ou `--preset draft` |
| Lignes coupées en pointillés | Activer *Lignes continues* (GUI) ou baisser `--snap-px` |
| DXF à la mauvaise taille | Vérifier `--width-cm` : c'est la largeur de l'objet, pas celle de l'image |

## Structure

```
png2dxf_gui.py     interface Tkinter (presse-papiers, aperçu, rapport qualité)
convert_v3_1.py    moteur : masque, contour, arcs, détails, écriture DXF
lancer.bat         lancement Windows sans console (pythonw)
requirements.txt   dépendances
```
