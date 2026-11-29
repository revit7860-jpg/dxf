#!/usr/bin/env python
"""
PNG -> DXF : outil graphique (aucune ligne de commande).

Utilisation :
  1. Copiez une image (Ctrl+C dans un navigateur, un viewer, Explorateur...) puis
     Ctrl+V dans la fenetre. Ou bien : bouton "Ouvrir", ou glisser-deposer
     (si tkinterdnd2 est installe).
  2. Saisissez la LARGEUR REELLE de l'objet en cm (obligatoire).
  3. Cliquez "Convertir en DXF" et choisissez ou enregistrer.

Dependances : pip install opencv-python numpy ezdxf pillow
Optionnel   : pip install tkinterdnd2   (glisser-deposer)
Placer ce fichier dans le meme dossier que convert_v3_1.py.
"""
from __future__ import annotations

import contextlib
import io
import os
import queue
import sys
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_v3_1 as core  # noqa: E402

try:  # glisser-deposer optionnel
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _Root = TkinterDnD.Tk
except Exception:  # pragma: no cover
    DND_FILES = None
    _Root = tk.Tk

BLOCK_NAME = "CANAPE"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}



# ------------------------------------------------------------ reglages

PRESETS = ("Precis (recommande)", "Fidele au pixel", "Brouillon (leger)")


def object_width_px(img_cv: np.ndarray) -> int:
    """Largeur en pixels de l'objet (alpha si present, sinon pixels sombres)."""
    if img_cv.ndim == 3 and img_cv.shape[2] == 4 and (img_cv[:, :, 3] < 250).any():
        m = img_cv[:, :, 3] > 128
    else:
        g = cv2.cvtColor(img_cv[:, :, :3], cv2.COLOR_BGR2GRAY) if img_cv.ndim == 3 else img_cv
        m = g < 200
    cols = np.where(m.any(axis=0))[0]
    return int(cols[-1] - cols[0] + 1) if cols.size else img_cv.shape[1]


def build_extra(img_cv: np.ndarray, width_cm: float, mode: str, preset: str,
                nodetail: bool, adv: dict) -> list[str]:
    """Arguments supplementaires pour convert_v3_1.run()."""
    if mode == "auto":
        mode = "plan" if core.is_line_art(img_cv) else "photo"
    extra = ["--mode", mode]
    if nodetail:
        extra.append("--no-detail")
    if mode == "plan":
        if preset.startswith("Precis"):
            # contour net + traits non lisses : les droites restent droites, les tiges fines aussi
            extra += ["--arc-tol-mm", f"{min(8.0, max(1.5, 0.015 * width_cm)):.2f}",
                      "--snap-px", "0", "--join-px", "0"]
        elif preset.startswith("Fidele"):
            extra += ["--snap-px", "0", "--join-px", "0"]
        else:
            extra += ["--preset", "draft"]
    # reglages avances : une valeur saisie remplace celle du prereglage
    for key, flag in (("smooth", "--smooth-px"), ("arc", "--arc-tol-mm"), ("snap", "--snap-px"),
                      ("join", "--join-px"), ("stroke", "--stroke-threshold")):   # "plis" n'est pas un argument de convert_v3_1
        v = adv.get(key, "").strip().replace(",", ".")
        if v:
            float(v)  # leve ValueError si invalide
            if flag in extra:
                extra[extra.index(flag) + 1] = v
            else:
                extra += [flag, v]
    return extra


# ------------------------------------------------------------ silhouette propre

def _odd(n: float, lo: int = 3) -> int:
    n = max(lo, int(round(n)))
    return n if n % 2 else n + 1


_ORIG_LOAD_MASK = core.load_mask


def clean_plan_mask(img: np.ndarray) -> np.ndarray:
    """Masque de l'objet pour un dessin au trait : sans bruit JPEG ni petites bosses,
    place sur l'axe du trait exterieur. Les autres images sont traitees comme avant."""
    if img.ndim == 3 and img.shape[2] == 4 and (img[:, :, 3] < 250).any():
        return _ORIG_LOAD_MASK(img)                      # transparence : inchange
    gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if float((gray < 200).mean()) >= 0.10:               # photo / aplat : inchange
        return _ORIG_LOAD_MASK(img)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    stroke = (gray < float(np.clip(otsu, 100, 200))).astype(np.uint8)
    xs = np.where(stroke.any(axis=0))[0]
    if xs.size == 0:
        return _ORIG_LOAD_MASK(img)
    w = int(xs[-1] - xs[0] + 1)
    cnts, _ = cv2.findContours(stroke, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in cnts)
    thick = float(stroke.sum()) / (perim / 2.0) if perim > 0 else 3.0   # epaisseur du trait (px)
    ck, ok = _odd(0.004 * w, 3), _odd(0.002 * w, 3)      # comble les jours / retire le bruit, sans fondre les doubles traits
    ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(stroke * 255, cv2.MORPH_CLOSE, ell(ck))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, ell(ok))
    half = int(round(thick / 2.0))                       # axe du trait, pas son bord exterieur
    if half > 0:
        filled = cv2.erode(filled, ell(2 * half + 1))
    return filled


# ------------------------------------------------------------ squelette sans faux noeuds

_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def prune_redundant(skel: np.ndarray) -> np.ndarray:
    """Retire du squelette les pixels 'marche d'escalier' : ceux dont les voisins restent
    relies entre eux sans eux. Il n'y a alors plus de faux noeuds qui coupent les lignes
    diagonales ; les vraies jonctions (>= 3 branches separees) et les extremites restent."""
    S = {(int(y), int(x)) for y, x in np.argwhere(skel)}
    changed = True
    while changed:
        changed = False
        for p in sorted(S):
            if p not in S:
                continue
            nb = [(p[0] + dy, p[1] + dx) for dy, dx in _N8 if (p[0] + dy, p[1] + dx) in S]
            if len(nb) < 2:
                continue                                    # extremite : on garde
            # composantes connexes (8-voisinage) parmi les voisins
            comp, seen = 0, set()
            for q in nb:
                if q in seen:
                    continue
                comp += 1
                stack = [q]
                seen.add(q)
                while stack:
                    a = stack.pop()
                    for r in nb:
                        if r not in seen and max(abs(a[0] - r[0]), abs(a[1] - r[1])) <= 1:
                            seen.add(r)
                            stack.append(r)
            if comp == 1:
                S.discard(p)
                changed = True
    out = np.zeros_like(skel)
    for y, x in S:
        out[y, x] = 1
    return out


_ORIG_THIN = core.thin


# ------------------------------------------------------------ rapport de qualite

def quality_report(img_cv: np.ndarray, dxf_path: Path, block: str = BLOCK_NAME) -> str:
    """Compare le DXF au dessin d'origine (dessins au trait seulement).
    rappel   = part des traits du dessin retrouvee dans le DXF
    fidelite = part du trace DXF qui se superpose a un trait du dessin
    micro    = part de segments tres courts (signe d'un contour en dents de scie)
    Tolerance de comparaison ~0,5 % de la largeur de l'objet."""
    import ezdxf
    from ezdxf import bbox as ezbbox
    from ezdxf import path as ezpath

    gray = cv2.cvtColor(img_cv[:, :, :3], cv2.COLOR_BGR2GRAY) if img_cv.ndim == 3 else img_cv
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = (gray < float(np.clip(otsu, 100, 200))).astype(np.uint8)
    ys, xs = np.where(dark)
    if xs.size == 0:
        return ""
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    doc = ezdxf.readfile(str(dxf_path))
    blk = doc.blocks[block]
    ext = ezbbox.extents(blk)
    ex0, ey0, ex1, ey1 = ext.extmin.x, ext.extmin.y, ext.extmax.x, ext.extmax.y
    if ex1 - ex0 <= 0 or ey1 - ey0 <= 0:
        return ""
    sx, sy = (x1 - x0) / (ex1 - ex0), (y1 - y0) / (ey1 - ey0)
    m = np.zeros_like(dark)
    seglens, total = [], 0
    for e in blk:
        t = e.dxftype()
        if t not in ("LWPOLYLINE", "LINE", "ARC"):
            continue
        pts = [(v.x, v.y) for v in ezpath.make_path(e).flattening(0.2)]
        cv2.polylines(m, [np.array([[x0 + (x - ex0) * sx, y1 - (y - ey0) * sy] for x, y in pts], np.int32)], False, 1, 1)
        if t == "LWPOLYLINE":
            P = list(e.get_points("xy"))
            n = len(P)
            for i in range(n - 1 + (1 if e.closed else 0)):
                a, c = P[i], P[(i + 1) % n]
                seglens.append(float(np.hypot(c[0] - a[0], c[1] - a[1])))
        else:
            seglens.append(1e9)
        total += 1
    k = _odd(0.005 * (x1 - x0 + 1), 3)
    ker = np.ones((k, k), np.uint8)
    near, far = cv2.dilate(m, ker), cv2.dilate(dark, ker)
    sk = core.thin(dark.copy()) > 0
    if not sk.any() or not m.any():
        return ""
    rappel = float((near[sk] > 0).mean())
    fidel = float((far[m > 0] > 0).mean())
    width = ex1 - ex0
    micro = float(np.mean([l < 0.004 * width for l in seglens])) if seglens else 0.0
    return (f"qualite      : traits retrouves {rappel:.0%} | fidelite {fidel:.0%} | "
            f"micro-segments {micro:.0%} | {total} entites")


# ------------------------------------------------------------ plis des photos (sans IA)



def auto_sigma(gray, mask, diam):
    """Echelle de detection adaptee au tissu : fine pour un cuir lisse (plis fins),
    grosse pour un tissu bouclé dont le grain imite des plis."""
    k = int(max(9, 0.06 * diam)) | 1
    inner = cv2.erode((mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    if not inner.any():
        return max(2.0, 0.006 * diam)
    b15 = cv2.GaussianBlur(gray, (0, 0), 1.5)
    grain = float(np.median(np.abs((gray - b15)[inner])) / 0.6745)
    plis = float(np.percentile(np.abs((b15 - cv2.GaussianBlur(gray, (0, 0), 6.0))[inner]), 99))
    r = grain / plis if plis > 0 else 0.0
    t = float(np.clip((r - 0.06) / (0.30 - 0.06), 0.0, 1.0))      # 0 = cuir lisse, 1 = bouclé
    return max(1.5, (0.0035 + t * (0.010 - 0.0035)) * diam)


def valley_paths(img_cv, mask, sigma=None, weak_ratio=0.25, strong_ratio=0.55,
                 min_len_ratio=0.06, max_extension_ratio=0.02,
                 max_extension_px=12.0):
    """Chemins (en pixels) des creux sombres a l'interieur de l'objet."""
    gray = cv2.cvtColor(img_cv[:, :, :3], cv2.COLOR_BGR2GRAY) if img_cv.ndim == 3 else img_cv
    gray = gray.astype(np.float32)
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return [], 0.0
    if not 0.0 < weak_ratio < strong_ratio:
        raise ValueError("weak_ratio doit etre positif et inferieur a strong_ratio")
    diam = float(max(xs.max() - xs.min(), ys.max() - ys.min()) + 1)
    s = float(sigma) if sigma else auto_sigma(gray, mask, diam)
    b = cv2.GaussianBlur(gray, (0, 0), s)
    gxx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3)
    gyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3)
    gxy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
    l1 = (gxx + gyy) / 2 + np.sqrt(((gxx - gyy) / 2) ** 2 + gxy ** 2)    # creux sombre
    v = np.maximum(l1, 0) * s * s
    k = int(max(9, round(3 * s))) | 1                                   # loin du bord de l'objet
    inner = cv2.erode((mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    if not inner.any():
        return [], diam
    v[~inner] = 0
    ref = float(np.percentile(v[inner], 97))     # les boutons tres contrastes ne doivent pas ecraser les plis fins
    if ref <= 0:
        return [], diam
    v /= ref
    weak = (v > weak_ratio).astype(np.uint8)
    strong = v > strong_ratio
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    binary = keep[lab].astype(np.uint8)
    # La GUI applique deja prune_redundant via core.thin lorsque l'option
    # "Lignes continues" est active : ne pas elaguer une seconde fois ici.
    skel = core.thin(binary)
    paths = core.trace_paths(skel)
    min_len = max(1.0, min_len_ratio * diam)
    dt = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    max_ext = max(0.0, max_extension_ratio * diam)
    if max_extension_px is not None:
        max_ext = min(max_ext, max(0.0, float(max_extension_px)))
    out = []
    for p in paths:
        p = np.asarray(p, float)
        L = float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0
        if L < min_len:
            continue
        pi = np.clip(p.round().astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
        if float(dt[pi[:, 1], pi[:, 0]].mean()) < max(0.75 * k, 0.03 * diam):       # longe le bord : pas un pli
            continue
        p = core.smooth_open(p, 2.0)
        out.append(_extend(p, mask, dt, max_ext))
    return out, diam


def _extend(p: np.ndarray, mask: np.ndarray, dt: np.ndarray, max_ext: float) -> np.ndarray:
    """Prolonge chaque extremite le long de sa tangente jusqu'au bord de l'objet,
    seulement si le bord est proche (<= max_ext)."""
    def grow(q):                                     # q[-1] = extremite a prolonger
        a, b = q[max(0, len(q) - 8)], q[-1]
        d = b - a
        n = float(np.hypot(*d))
        if n < 1e-6:
            return q
        d /= n
        for step in np.arange(1.0, max_ext + 1.0, 1.0):
            x, y = b + d * step
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < mask.shape[1] and 0 <= yi < mask.shape[0]) or mask[yi, xi] == 0:
                return np.vstack([q, b + d * (step - 1.0)])
            if dt[yi, xi] < 2.0:
                return np.vstack([q, [x, y]])
        return q                                      # le bord est trop loin : on ne prolonge pas
    p = grow(p)
    p = grow(p[::-1])[::-1]
    return p


def photo_details(img_cv: np.ndarray, width_cm: float, sigma: float | None = None) -> list:
    """Plis/coutures d'une photo, prets pour write_dxf (details=...)."""
    mask = core.load_mask(img_cv)
    contour = core.main_contour(mask)
    bx, by, bw, bh = cv2.boundingRect(contour.astype(np.int32))
    scale, cx, cy = width_cm / bw, bx + bw / 2.0, by + bh / 2.0
    paths, _ = valley_paths(img_cv, mask, sigma)
    tol = 0.0015 * width_cm
    out = []
    for p in paths:
        q = np.column_stack([(p[:, 0] - cx) * scale, (cy - p[:, 1]) * scale])
        n = max(40, int(core.perimeter(q, False) / (0.0025 * width_cm)))
        dense = core.resample(q, n=n, closed=False)
        out.append((dense, core.fit_arc_segments(dense, tol, closed=False), False))
    return out


# ------------------------------------------------------------ apercu DXF

def dxf_polylines(path: Path, block: str = BLOCK_NAME) -> list[list[tuple[float, float]]]:
    """Polylignes aplaties (arcs inclus) du bloc, pour l'apercu."""
    import ezdxf
    from ezdxf import path as ezpath

    doc = ezdxf.readfile(str(path))
    out = []
    for e in doc.blocks[block]:
        if e.dxftype() in ("LWPOLYLINE", "POLYLINE", "LINE", "ARC", "CIRCLE"):
            p = ezpath.make_path(e)
            pts = [(v.x, v.y) for v in p.flattening(0.3)]
            if len(pts) > 1:
                out.append(pts)
    return out


# ------------------------------------------------------------ application

class App:
    def __init__(self) -> None:
        self.root = _Root()
        self.root.title("PNG -> DXF")
        self.root.geometry("980x640")
        self.img: Image.Image | None = None
        self.src_name = "canape"
        self.q: queue.Queue = queue.Queue()
        self._photo = None

        self.width_var = tk.StringVar()
        self.mode_var = tk.StringVar(value="auto")
        self.nodetail_var = tk.BooleanVar(value=False)
        self.clean_var = tk.BooleanVar(value=True)
        self.cont_var = tk.BooleanVar(value=True)
        self.photo_var = tk.BooleanVar(value=True)
        self.preset_var = tk.StringVar(value=PRESETS[0])
        self.adv_vars = {k: tk.StringVar() for k in ("smooth", "arc", "snap", "join", "stroke", "plis")}

        self._build()
        self.root.bind("<Control-v>", self.paste)
        self.root.bind("<Command-v>", self.paste)
        if DND_FILES:
            self.root.drop_target_register(DND_FILES)
            self.root.dnd_bind("<<Drop>>", self._on_drop)
        self.root.after(100, self._poll)

    # -- interface
    def _build(self) -> None:
        side = ttk.Frame(self.root, padding=10)
        side.pack(side="left", fill="y")

        ttk.Button(side, text="Coller (Ctrl+V)", command=self.paste).pack(fill="x")
        ttk.Button(side, text="Ouvrir un fichier...", command=self.open_file).pack(fill="x", pady=(4, 12))

        ttk.Label(side, text="Largeur reelle (cm) *").pack(anchor="w")
        ttk.Entry(side, textvariable=self.width_var, width=12).pack(anchor="w", pady=(0, 8))

        ttk.Label(side, text="Type d'image").pack(anchor="w")
        ttk.Combobox(side, textvariable=self.mode_var, state="readonly", width=10,
                     values=("auto", "photo", "plan")).pack(anchor="w", pady=(0, 8))

        ttk.Label(side, text="Prereglage").pack(anchor="w")
        ttk.Combobox(side, textvariable=self.preset_var, state="readonly", width=22,
                     values=PRESETS).pack(anchor="w", pady=(0, 8))
        ttk.Checkbutton(side, text="Contour seul (sans details)",
                        variable=self.nodetail_var).pack(anchor="w")
        ttk.Checkbutton(side, text="Contour net (plans au trait)",
                        variable=self.clean_var).pack(anchor="w")
        ttk.Checkbutton(side, text="Lignes continues (anti-pointilles)",
                        variable=self.cont_var).pack(anchor="w")
        ttk.Checkbutton(side, text="Plis et coutures (photos)",
                        variable=self.photo_var).pack(anchor="w")
        adv = ttk.LabelFrame(side, text="Avance (vide = automatique)", padding=6)
        adv.pack(fill="x", pady=(8, 12))
        for i, (key, label) in enumerate((("smooth", "Lissage (px)"), ("arc", "Tol. arcs (mm)"),
                                          ("snap", "Collage (px)"), ("join", "Prolong. (px)"),
                                          ("stroke", "Seuil traits"), ("plis", "Echelle plis (px)"))):
            ttk.Label(adv, text=label).grid(row=i, column=0, sticky="w")
            ttk.Entry(adv, textvariable=self.adv_vars[key], width=7).grid(row=i, column=1, padx=4)

        self.btn = ttk.Button(side, text="Convertir en DXF", command=self.convert)
        self.btn.pack(fill="x")
        self.open_btn = ttk.Button(side, text="Ouvrir le dossier", command=self.open_folder,
                                   state="disabled")
        self.open_btn.pack(fill="x", pady=(4, 12))

        self.log = tk.Text(side, width=34, height=14, state="disabled", wrap="word")
        self.log.pack(fill="both", expand=True)

        main = ttk.Frame(self.root, padding=(0, 10, 10, 10))
        main.pack(side="left", fill="both", expand=True)
        self.in_lbl = ttk.Label(main, text="Collez une image (Ctrl+V)", anchor="center",
                                relief="groove")
        self.in_lbl.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(main, bg="#1e2530", height=260, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, pady=(8, 0))
        self.canvas.bind("<Configure>", lambda e: self._redraw())
        self._paths: list[list[tuple[float, float]]] = []
        self.last_out: Path | None = None

    def _log(self, text: str, clear: bool = False) -> None:
        self.log.configure(state="normal")
        if clear:
            self.log.delete("1.0", "end")
        self.log.insert("end", text + "\n")
        self.log.configure(state="disabled")

    # -- entree image
    def paste(self, _evt=None) -> None:
        try:
            data = ImageGrab.grabclipboard()
        except Exception as exc:
            messagebox.showerror("Presse-papiers", f"Lecture impossible : {exc}")
            return
        if isinstance(data, Image.Image):
            self.src_name = "canape"
            self._set_image(data)
        elif isinstance(data, list) and data:          # fichier copie dans l'Explorateur
            self._load_path(Path(data[0]))
        else:
            messagebox.showinfo("Presse-papiers", "Aucune image dans le presse-papiers.")

    def open_file(self) -> None:
        f = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"), ("Tous", "*.*")])
        if f:
            self._load_path(Path(f))

    def _on_drop(self, evt) -> None:
        files = self.root.tk.splitlist(evt.data)
        if files:
            self._load_path(Path(files[0]))

    def _load_path(self, p: Path) -> None:
        if p.suffix.lower() not in IMG_EXT:
            messagebox.showwarning("Format", f"Format non gere : {p.suffix}")
            return
        try:
            im = Image.open(p)
            im.load()
        except Exception as exc:
            messagebox.showerror("Image", f"Lecture impossible : {exc}")
            return
        self.src_name = p.stem
        self._set_image(im)

    def _set_image(self, im: Image.Image) -> None:
        if im.mode not in ("RGB", "RGBA", "L"):
            im = im.convert("RGBA")
        self.img = im
        self._paths = []
        self._redraw()
        th = im.copy()
        th.thumbnail((700, 300))
        # damier gris pour visualiser la transparence
        bg = Image.new("RGB", th.size, (225, 225, 225))
        if th.mode == "RGBA":
            bg.paste(th, mask=th.split()[3])
        else:
            bg = th.convert("RGB")
        self._photo = ImageTk.PhotoImage(bg)
        self.in_lbl.configure(image=self._photo, text="")
        self._log(f"image : {im.width} x {im.height} px ({im.mode})", clear=True)

    # -- conversion
    def convert(self) -> None:
        if self.img is None:
            messagebox.showinfo("Image", "Collez d'abord une image.")
            return
        try:
            width = float(self.width_var.get().replace(",", "."))
            if width <= 0:
                raise ValueError
            adv = {k: v.get() for k, v in self.adv_vars.items()}
            for v in adv.values():
                if v.strip():
                    float(v.strip().replace(",", "."))
        except ValueError:
            messagebox.showwarning("Valeurs", "La largeur et les reglages avances doivent etre des nombres.")
            return
        if width < 20 or width > 2000:
            if not messagebox.askyesno("Largeur inhabituelle",
                                       f"{width:g} cm pour la largeur totale de l'objet : c'est bien la valeur voulue ?"):
                return
        out = filedialog.asksaveasfilename(defaultextension=".dxf", initialfile=f"{self.src_name}.dxf",
                                           filetypes=[("DXF", "*.dxf")])
        if not out:
            return
        out_p = Path(out)
        self.btn.configure(state="disabled")
        self._log("conversion...", clear=True)
        img = self.img.copy()
        opts = (self.mode_var.get(), self.preset_var.get(), self.nodetail_var.get(), adv,
                self.clean_var.get(), self.cont_var.get(), self.photo_var.get())
        threading.Thread(target=self._work, args=(img, width, out_p, opts), daemon=True).start()

    def _work(self, img: Image.Image, width: float, out: Path, opts: tuple) -> None:
        buf = io.StringIO()
        tmp = Path(tempfile.gettempdir()) / "png2dxf_input.png"
        try:
            img.save(tmp)                                   # PNG sans perte, alpha conserve
            cv_img = cv2.imread(str(tmp), cv2.IMREAD_UNCHANGED)
            extra = build_extra(cv_img, width, *opts[:4])
            core.load_mask = clean_plan_mask if opts[4] else _ORIG_LOAD_MASK
            core.thin = (lambda b: prune_redundant(_ORIG_THIN(b))) if opts[5] else _ORIG_THIN
            buf.write("reglages     : " + " ".join(extra) + "\n")
            argv = [str(tmp), str(out), "--width-cm", str(width), "--name", BLOCK_NAME, *extra]
            saved = (core.detect_seam, core.detect_cushion, core.write_dxf)
            mode = extra[extra.index("--mode") + 1]
            if mode == "photo" and opts[6] and not opts[2]:
                try:
                    ps = opts[3].get("plis", "").strip().replace(",", ".")
                    det = photo_details(cv_img, width, float(ps) if ps else None)
                    buf.write(f"plis          : {len(det)} detectes\n")
                    core.detect_seam = lambda *a, **k: None          # l'ancienne couture etait fausse
                    core.detect_cushion = lambda *a, **k: None
                    _w = saved[2]
                    core.write_dxf = lambda *a, **k: _w(*a, **{**k, "details": list(k.get("details") or []) + det})
                except Exception as exc:
                    buf.write(f"plis          : indisponible ({type(exc).__name__})\n")
            try:
                with contextlib.redirect_stdout(buf):
                    core.run(argv)
            finally:
                core.detect_seam, core.detect_cushion, core.write_dxf = saved
            paths = dxf_polylines(out)
            if "mode         : plan" in buf.getvalue():
                try:
                    rep = quality_report(cv_img, out)
                    if rep:
                        buf.write(rep + "\n")
                except Exception as exc:                      # le rapport ne doit jamais bloquer
                    buf.write(f"qualite      : indisponible ({type(exc).__name__})\n")
            self.q.put(("ok", buf.getvalue(), out, paths))
        except SystemExit as exc:
            self.q.put(("err", f"{exc.code}", out, []))
        except Exception as exc:
            self.q.put(("err", f"{type(exc).__name__}: {exc}\n{buf.getvalue()}", out, []))

    def _poll(self) -> None:
        try:
            while True:
                kind, msg, out, paths = self.q.get_nowait()
                self.btn.configure(state="normal")
                if kind == "ok":
                    self._log(msg.strip(), clear=True)
                    self._paths = paths
                    self.last_out = out
                    self.open_btn.configure(state="normal")
                    self._redraw()
                else:
                    self._log("ERREUR\n" + msg, clear=True)
                    messagebox.showerror("Conversion", msg)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    # -- apercu
    def _redraw(self) -> None:
        c = self.canvas
        c.delete("all")
        if not self._paths:
            c.create_text(c.winfo_width() / 2, c.winfo_height() / 2, fill="#8a94a6",
                          text="Apercu du DXF")
            return
        xs = [p[0] for pl in self._paths for p in pl]
        ys = [p[1] for pl in self._paths for p in pl]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        W, H, m = c.winfo_width(), c.winfo_height(), 16
        s = min((W - 2 * m) / max(x1 - x0, 1e-9), (H - 2 * m) / max(y1 - y0, 1e-9))
        ox = (W - (x1 - x0) * s) / 2
        oy = (H + (y1 - y0) * s) / 2
        for k, pl in enumerate(self._paths):
            flat = [v for x, y in pl for v in (ox + (x - x0) * s, oy - (y - y0) * s)]
            c.create_line(*flat, fill="#ffffff" if k == 0 else "#f0b429", width=1.6)

    def open_folder(self) -> None:
        if not self.last_out:
            return
        folder = str(self.last_out.parent)
        if sys.platform.startswith("win"):
            os.startfile(folder)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            os.system(f'open "{folder}"')
        else:
            os.system(f'xdg-open "{folder}"')

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    App().run()
