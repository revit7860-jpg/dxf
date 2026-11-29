#!/usr/bin/env python
"""
PNG -> DXF  (v2)

Ameliorations par rapport a convert.py :
  - contour lisse et arcs reels (bulges) au lieu d'un polygone de 34 sommets
  - couture interieure de l'assise extraite (calque ASSISE), pas seulement l'emprise
  - calques crees dans la table LAYER (avec couleur / epaisseur de trait)
  - BLOC + point d'insertion au centre, insere a l'origine
  - cotes largeur / profondeur + etiquette texte
  - echelle calculee sur la bbox du contour (pas sur la toile)
  - unites, $MEASUREMENT, $EXTMIN/$EXTMAX corrects
  - ligne de commande, gestion d'erreurs

Usage:
    python convert_v2.py canape 4.jpg canape 4.dxf --width-cm 90
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import ezdxf
from ezdxf import bbox
from ezdxf.enums import TextEntityAlignment

# ---------------------------------------------------------------- image


def load_mask(img: np.ndarray) -> np.ndarray:
    """Masque plein de l'objet : alpha si dispo, sinon fond clair + remplissage."""
    if img.ndim == 3 and img.shape[2] == 4:
        mask = (img[:, :, 3] > 32).astype(np.uint8) * 255
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    raw = (gray < 250).astype(np.uint8) * 255
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        sys.exit("Aucun objet detecte dans l'image.")
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return mask


def smooth_open(pts: np.ndarray, sigma: float) -> np.ndarray:
    """Lissage gaussien d'une polyligne ouverte (extremites conservees)."""
    if sigma <= 0 or len(pts) < 3:
        return pts
    pad = int(3 * sigma) + 1
    ext = np.vstack([np.repeat(pts[:1], pad, 0), pts, np.repeat(pts[-1:], pad, 0)])
    kernel = cv2.getGaussianKernel(2 * pad + 1, sigma).ravel()
    out = np.empty_like(pts)
    for i in range(2):
        out[:, i] = np.convolve(ext[:, i], kernel, mode="same")[pad : pad + len(pts)]
    return out


def extend_ends(pts: np.ndarray, d: float) -> np.ndarray:
    """Prolonge legerement les extremites : referme les jonctions du squelette."""
    out = pts.copy()
    for k, ref in ((0, 1), (-1, -2)):
        v = out[k] - pts[ref]
        n = float(np.hypot(*v))
        if n > 1e-9:
            out[k] = out[k] + v / n * d
    return out


def _bilinear(gray: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Interpolation bilineaire vectorisee (coordonnees pixels)."""
    h, w = gray.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = x - x0
    fy = y - y0
    g = gray.astype(np.float32)
    return (g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x0 + 1] * fx * (1 - fy)
            + g[y0 + 1, x0] * (1 - fx) * fy + g[y0 + 1, x0 + 1] * fx * fy)


def _smooth1d(a: np.ndarray, k: int = 5) -> np.ndarray:
    if len(a) < k:
        return a
    pad = k // 2
    ext = np.pad(a, pad, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(ext, k)
    return np.median(win, axis=-1)


def refine_centerline(path: np.ndarray, gray: np.ndarray,
                      radius: float = 2.0, step: float = 0.25) -> np.ndarray:
    """Deplace le squelette sur le centre reel du trait (sous-pixel).

    Le squelette binaire est a +/- 0,5 px du centre. On echantillonne le profil
    d'intensite le long de la normale et on prend son barycentre : la position
    devient continue, ce qui supprime l'escalier sans lisser la geometrie.
    """
    if len(path) < 5:
        return path
    t = np.gradient(path, axis=0)
    norm = np.hypot(t[:, 0], t[:, 1])
    ok = norm > 1e-9
    if not ok.all():
        return path
    normal = np.column_stack([-t[:, 1], t[:, 0]]) / norm[:, None]
    offs = np.arange(-radius, radius + 1e-9, step)
    coords = path[:, None, :] + normal[:, None, :] * offs[None, :, None]
    vals = _bilinear(gray, coords[:, :, 0], coords[:, :, 1])
    weights = np.clip(250.0 - vals, 0.0, 250.0)
    # ignore les profils trop faibles (fond uniforme)
    total = weights.sum(axis=1)
    centroid = np.where(total > 20.0, (weights * offs).sum(axis=1) / np.maximum(total, 1e-6), 0.0)
    centroid = np.clip(centroid, -1.2, 1.2)
    centroid = _smooth1d(centroid, 5)
    return path + normal * centroid[:, None]


def auto_threshold(gray: np.ndarray) -> float:
    """Seuil Otsu borne : robuste sur les scans et les JPEG gris."""
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.clip(t, 150.0, 245.0))


def is_line_art(img: np.ndarray) -> bool:
    """Plan / dessin au trait : peu de pixels sombres, pas de transparence."""
    if img.ndim == 3 and img.shape[2] == 4:
        return False
    g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float((g < 200).mean()) < 0.10


def thin(binary: np.ndarray) -> np.ndarray:
    """Squelette 1 pixel (Zhang-Suen) : le centre des traits."""
    img = (binary > 0).astype(np.uint8)
    while True:
        changed = 0
        for step in (0, 1):
            p = np.pad(img, 1)
            p2, p3, p4 = p[0:-2, 1:-1], p[0:-2, 2:], p[1:-1, 2:]
            p5, p6, p7 = p[2:, 2:], p[2:, 1:-1], p[2:, 0:-2]
            p8, p9 = p[1:-1, 0:-2], p[0:-2, 0:-2]
            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            a = sum(((seq[k] == 0) & (seq[k + 1] == 1)).astype(np.uint8) for k in range(8))
            base = (img == 1) & (b >= 2) & (b <= 6) & (a == 1)
            if step == 0:
                m = base & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                m = base & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            img[m] = 0
            changed += int(m.sum())
        if changed == 0:
            return img


def trace_paths(skel: np.ndarray) -> list[np.ndarray]:
    """Trace des polylignes continues en appariant les branches par tangente.

    Aux croisements, les deux bras les plus opposés sont prolongés ensemble.
    Dans un embranchement impair, un bras reste une branche distincte et les
    autres sont appariés. Les pixels diagonaux ne créent pas de raccourci si
    une connexion orthogonale équivalente existe.
    """
    S = {(int(y), int(x)) for y, x in np.argwhere(skel)}
    if len(S) < 2:
        return []

    def edge(a, b):
        return (a, b) if a < b else (b, a)

    nb = {}
    for y, x in S:
        p = (y, x)
        neighbors = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dy or dx):
                    continue
                q = (y + dy, x + dx)
                if q not in S:
                    continue
                # Avoid diagonal shortcuts across an existing orthogonal link.
                if dy and dx and ((y + dy, x) in S or (y, x + dx) in S):
                    continue
                neighbors.append(q)
        nb[p] = sorted(neighbors)

    def best_pairing(p, arms):
        """Return minimum-turn local pairs; odd degree leaves one arm open."""
        def solve(items):
            if not items:
                return 0.0, []
            first = items[0]
            best = (float("inf"), None)

            # For odd degree, consider leaving this arm unmatched.
            if len(items) % 2:
                cost, pairs = solve(items[1:])
                best = (cost, pairs)

            uy, ux = first[0] - p[0], first[1] - p[1]
            un = math.hypot(uy, ux)
            for i in range(1, len(items)):
                other = items[i]
                vy, vx = other[0] - p[0], other[1] - p[1]
                vn = math.hypot(vy, vx)
                dot = (uy * vy + ux * vx) / (un * vn)
                # Opposing outward vectors (a straight continuation) cost 0.
                turn_cost = 1.0 + max(-1.0, min(1.0, dot))
                remaining = items[1:i] + items[i + 1:]
                rest_cost, rest_pairs = solve(remaining)
                candidate = (turn_cost + rest_cost, [(first, other), *rest_pairs])
                if candidate[0] < best[0] - 1e-12:
                    best = candidate
            return best

        return solve(arms)[1] or []

    partner = {p: {} for p in S}
    for p in sorted(S):
        for a, b in best_pairing(p, nb[p]):
            partner[p][a] = b
            partner[p][b] = a

    used = set()

    def walk(start, first):
        path = [start, first]
        used.add(edge(start, first))
        prev, cur = start, first
        while True:
            nxt = partner[cur].get(prev)
            if nxt is None or edge(cur, nxt) in used:
                break
            used.add(edge(cur, nxt))
            path.append(nxt)
            prev, cur = cur, nxt
        return path

    paths = []
    # Start at open ends and at unpaired branches, then follow tangent pairs.
    for p in sorted(S):
        for q in nb[p]:
            if q not in partner[p] and edge(p, q) not in used:
                paths.append(walk(p, q))

    # Consume any remaining closed loops.
    all_edges = sorted({edge(p, q) for p in S for q in nb[p]})
    for a, b in all_edges:
        if edge(a, b) not in used:
            paths.append(walk(a, b))

    return [np.array([(x, y) for y, x in path], np.float64)
            for path in paths if len(path) >= 2]


def vectorize_strokes(img: np.ndarray, threshold: float, min_len: float,
                      refine: bool = True) -> list[np.ndarray]:
    """Traits du dessin -> polylignes (pixels), sans les moignons du squelette.

    threshold <= 0 : seuil Otsu automatique. refine : recentrage sous-pixel.
    """
    g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if threshold <= 0:
        threshold = auto_threshold(g)
    skel = thin(((g < threshold) * 255).astype(np.uint8))
    paths = trace_paths(skel)
    out = []
    for p in paths:
        if perimeter(p, closed=False) < min_len:
            continue
        out.append(refine_centerline(p, g) if refine else p)
    return out


def fit_tls_line(path: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Droite des moindres carres : centre, vecteur directeur, ecart max (pixels)."""
    c = path.mean(axis=0)
    _, _, vh = np.linalg.svd(path - c, full_matrices=False)
    d = vh[0]
    normal = np.array([-d[1], d[0]])
    return c, d, float(np.abs((path - c) @ normal).max())


def line_from_path(path: np.ndarray, ext: float = 1.5) -> np.ndarray:
    """Remplace un trait droit (squelette escalier) par sa droite exacte."""
    c, d, _ = fit_tls_line(path)
    t = (path - c) @ d
    return extend_ends(np.vstack([c + d * t.min(), c + d * t.max()]), ext)


def merge_collinear(
    segs: list[tuple[np.ndarray, str]],
    tol_px: float = 2.0,
    gap_px: float = 8.0,
    angle_deg: float = 2.0,
) -> list[tuple[np.ndarray, str]]:
    """Recolle les morceaux d'une meme droite coupes par une jonction."""
    out = list(segs)
    changed = True
    while changed:
        changed = False
        for i, (p1, kind1) in enumerate(out):
            if kind1 != "line":
                continue
            a1, b1 = p1
            d1 = b1 - a1
            L1 = float(np.hypot(*d1))
            if L1 < 1e-9:
                continue
            u = d1 / L1
            n = np.array([-u[1], u[0]])
            for j in range(i + 1, len(out)):
                p2, kind2 = out[j]
                if kind2 != "line":
                    continue
                a2, b2 = p2
                d2 = b2 - a2
                L2 = float(np.hypot(*d2))
                if L2 < 1e-9:
                    continue
                v = d2 / L2
                ang = math.degrees(math.acos(float(np.clip(abs(u @ v), -1.0, 1.0))))
                if ang > angle_deg or abs(float((a2 - a1) @ n)) > tol_px:
                    continue
                t1 = np.array([0.0, L1])
                t2 = np.array([float((a2 - a1) @ u), float((b2 - a1) @ u)])
                gap = max(0.0, max(t1.min(), t2.min()) - min(t1.max(), t2.max()))
                if gap > gap_px:
                    continue
                lo, hi = min(t1.min(), t2.min()), max(t1.max(), t2.max())
                out[i] = (np.vstack([a1 + u * lo, a1 + u * hi]), "line")
                out.pop(j)
                changed = True
                break
            if changed:
                break
    return out


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _line_intersection(a1, b1, a2, b2):
    d1, d2 = b1 - a1, b2 - a2
    den = _cross(d1, d2)
    if abs(den) < 1e-9:
        return None
    r = a2 - a1
    t = _cross(r, d2) / den
    u = _cross(r, d1) / den
    return a1 + t * d1, t, u


def _snap_endpoints(lines: list[np.ndarray], curves: list[np.ndarray], tol: float):
    """Regroupe les extremites proches (union-find) et les colle au centroide."""
    ends = []
    for i, p in enumerate(lines):
        ends.append(("l", i, 0, p[0]))
        ends.append(("l", i, 1, p[1]))
    for i, p in enumerate(curves):
        ends.append(("c", i, 0, p[0]))
        ends.append(("c", i, -1, p[-1]))
    parent = list(range(len(ends)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            if np.linalg.norm(ends[i][3] - ends[j][3]) <= tol:
                union(i, j)
    groups = {}
    for i, e in enumerate(ends):
        groups.setdefault(find(i), []).append(i)
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        c = np.mean([ends[i][3] for i in idxs], axis=0)
        for i in idxs:
            _, oi, which, _ = ends[i]
            if i < len(lines) * 2:
                lines[oi][which] = c
            else:
                curves[oi][which] = c


def _snap_curves_to_lines(curves: list[np.ndarray], lines: list[np.ndarray], tol: float):
    """Colle les extremites de courbes sur un trait proche (jonction en T)."""
    for p in curves:
        for which in (0, -1):
            e = p[which]
            best, target = 1e9, None
            for ln in lines:
                a, b = ln
                ab = b - a
                t = np.clip(np.dot(e - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
                q = a + t * ab
                d = float(np.linalg.norm(e - q))
                if d < best:
                    best, target = d, q
            if target is not None and best <= tol:
                p[which] = target


def cleanup_planar(lines: list[np.ndarray], curves: list[np.ndarray],
                   snap_px: float = 1.5, join_px: float = 3.0):
    """Nettoie le reseau de traits : jonctions, doublons, colineaires."""
    _snap_endpoints(lines, curves, snap_px)

    # prolonge/rogne les droites jusqu'a leur intersection exacte
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            hit = _line_intersection(lines[i][0], lines[i][1],
                                     lines[j][0], lines[j][1])
            if hit is None:
                continue
            p, t, u = hit
            if not (-0.15 <= t <= 1.15 and -0.15 <= u <= 1.15):
                continue
            for ln, par in ((lines[i], t), (lines[j], u)):
                for k in (0, 1):
                    if np.linalg.norm(ln[k] - p) <= join_px:
                        ln[k] = p

    _snap_curves_to_lines(curves, lines, join_px)

    # doublons : meme support, meme direction, recouvrement significatif
    order = sorted(range(len(lines)), key=lambda k: -np.linalg.norm(lines[k][1] - lines[k][0]))
    kept = []
    for i in order:
        a, b = lines[i]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            continue
        u = d / L
        dup = False
        for j in kept:
            c, e = lines[j]
            v = (e - c) / max(float(np.linalg.norm(e - c)), 1e-9)
            if abs(abs(float(np.dot(u, v))) - 1.0) > math.sin(math.radians(1.0)):
                continue
            n = np.array([-u[1], u[0]])
            if abs(float(np.dot(a - c, n))) > 0.35:
                continue
            t = np.array([0.0, L])
            s = np.array([float(np.dot(c - a, u)), float(np.dot(e - a, u))])
            inter = min(t.max(), s.max()) - max(t.min(), s.min())
            if inter > 0.35 * min(L, float(np.linalg.norm(e - c))):
                dup = True
                break
        if not dup:
            kept.append(i)
    lines = [lines[i] for i in kept]

    merged = merge_collinear([(ln, "line") for ln in lines],
                             tol_px=0.35, gap_px=join_px, angle_deg=1.0)
    lines = [p for p, _ in merged]
    return lines, curves


def main_contour(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    min_area = 0.005 * mask.shape[0] * mask.shape[1]
    cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]
    if not cnts:
        sys.exit("Aucun contour exploitable dans l'image.")
    return max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)  # (N, 2)


def smooth_closed(pts: np.ndarray, sigma: float) -> np.ndarray:
    """Lissage gaussien circulaire des coordonnees (supprime l'escalier des pixels)."""
    if sigma <= 0:
        return pts
    pad = int(3 * sigma) + 1
    n = len(pts)
    ext = np.vstack([pts[-pad:], pts, pts[:pad]])
    kernel = cv2.getGaussianKernel(2 * pad + 1, sigma).ravel()
    out = np.empty_like(pts)
    for i in range(2):
        out[:, i] = np.convolve(ext[:, i], kernel, mode="same")[pad : pad + n]
    return out


def detect_cushion(img: np.ndarray, mask: np.ndarray, threshold: float) -> np.ndarray | None:
    """Assise fermee : plus grande zone entouree de traits sombres.

    Fonctionne sur les images de type 'trait' (fond clair, contours nets).
    Renvoie None si l'image n'est pas exploitable de cette facon.
    """
    gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    obj_area = float((mask > 0).sum())

    lines = ((gray < threshold) & (mask > 0)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    clean = np.zeros_like(lines)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] > 0.0005 * obj_area:   # ignore la trame
            clean[labels == k] = 1

    inside = cv2.erode(mask, np.ones((7, 7), np.uint8))
    free = ((clean == 0) & (inside > 0)).astype(np.uint8)
    fn, flabels, fstats, _ = cv2.connectedComponentsWithStats(free)
    if fn <= 1:
        return None

    k = 1 + int(np.argmax(fstats[1:, cv2.CC_STAT_AREA]))
    area = float(fstats[k, cv2.CC_STAT_AREA])
    if not 0.05 * obj_area <= area <= 0.85 * obj_area:
        return None                                          # pas de zone fermee credible

    comp = (flabels == k).astype(np.uint8) * 255
    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    comp = cv2.dilate(comp, np.ones((3, 3), np.uint8), iterations=2)   # demi-epaisseur du trait
    # l'assise doit rester strictement a l'interieur de la silhouette
    comp = cv2.bitwise_and(comp, cv2.erode(mask, np.ones((5, 5), np.uint8)))
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)


def detect_seam(img: np.ndarray, mask: np.ndarray, threshold: float) -> np.ndarray | None:
    """Couture interieure (bord de l'assise) : points ordonnes, ou None.

    Detecte les vallons sombres (couture) a l'interieur de la silhouette, puis
    echantillonne le milieu du vallon par balayage angulaire.
    """
    gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    inside = cv2.erode(mask, np.ones((9, 9), np.uint8))

    valley = cv2.GaussianBlur(gray, (0, 0), 14.0) - cv2.GaussianBlur(gray, (0, 0), 2.0)
    valley[inside == 0] = 0
    band = ((valley > threshold) & (inside > 0)).astype(np.uint8) * 255
    band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(band)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < 0.01 * float((mask > 0).sum()):
        return None

    ys, xs = np.nonzero(labels == k)
    cx, cy = xs.mean(), ys.mean()
    ang = np.degrees(np.arctan2(ys - cy, xs - cx)) % 360.0
    rad = np.hypot(xs - cx, ys - cy)

    order = np.argsort(ang)
    ang_s, rad_s = ang[order], rad[order]
    gaps = np.diff(np.r_[ang_s, ang_s[0] + 360.0])
    start = (int(np.argmax(gaps)) + 1) % len(ang_s)     # demarre apres l'ouverture
    ang_u = np.r_[ang_s[start:], ang_s[:start] + 360.0]
    rad_u = np.r_[rad_s[start:], rad_s[:start]]

    nb = int(ang_u[-1] - ang_u[0]) + 1
    b = np.floor(ang_u - ang_u[0]).astype(int)
    prof = np.full(nb, np.nan)
    for i in range(nb):
        m = b == i
        if m.any():
            prof[i] = np.median(rad_u[m])
    ok = ~np.isnan(prof)
    if ok.sum() < 10:
        return None
    prof = np.interp(np.arange(nb), np.nonzero(ok)[0], prof[ok])

    kernel = np.hanning(21)
    kernel /= kernel.sum()
    prof = np.convolve(np.r_[prof[10:0:-1], prof, prof[-2:-12:-1]], kernel, "same")[10:-10]

    centers = np.radians(ang_u[0] + np.arange(nb) + 0.5)
    pts = np.column_stack([cx + prof * np.cos(centers), cy + prof * np.sin(centers)])

    return _extend_to_mask(pts, mask)


def _extend_to_mask(pts: np.ndarray, mask: np.ndarray, max_ratio: float = 0.15) -> np.ndarray:
    """Prolonge les deux extremites jusqu'au bord de la silhouette (max 15 % de la largeur)."""
    h, w = mask.shape
    max_len = max_ratio * w
    out = pts.copy()

    for end in (0, -1):
        p = pts[end]
        q = pts[5] if end == 0 else pts[-6]
        d = p - q
        norm = float(np.hypot(*d))
        if norm < 1e-6:
            continue
        d = d / norm
        last = p
        for t in range(1, int(max_len)):
            cur = p + d * t
            xi, yi = int(round(cur[0])), int(round(cur[1]))
            if xi < 0 or yi < 0 or xi >= w or yi >= h or mask[yi, xi] == 0:
                break
            last = cur
        if end == 0:
            out = np.vstack([last, out])
        else:
            out = np.vstack([out, last])
    return out


# ---------------------------------------------------------------- arcs


def circle_3pts(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return ux, uy, math.hypot(ax - ux, ay - uy)


def fit_circle_ls(pts: np.ndarray):
    """Cercle des moindres carres (Kasa) : centre, rayon, ou None si aligne."""
    if len(pts) < 3:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(x))])
    b = x * x + y * y
    if np.linalg.matrix_rank(A) < 3:
        return None
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    r2 = float(sol[2] + cx * cx + cy * cy)
    if r2 <= 0 or not np.isfinite(r2):
        return None
    r = math.sqrt(r2)
    if r > 1e6 or r < 1e-6:
        return None
    return cx, cy, r


def norm_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def arc_distances(pts: np.ndarray, a, b, bulge: float) -> np.ndarray:
    """Distance exacte de chaque point a l'arc (a, b, bulge)."""
    chord = b - a
    length = float(np.hypot(*chord))
    if length < 1e-12:
        return np.linalg.norm(pts - a, axis=1)

    if abs(bulge) < 1e-9:
        t = np.clip(((pts - a) @ chord) / (length * length), 0.0, 1.0)
        proj = a + t[:, None] * chord
        return np.linalg.norm(pts - proj, axis=1)

    theta = 4.0 * math.atan(bulge)
    mid = (a + b) / 2.0
    normal = np.array([-chord[1], chord[0]]) / length
    center = mid + normal * (length / 2.0) / math.tan(theta / 2.0)
    radius = float(np.hypot(*(a - center)))

    rel = pts - center
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    a0 = math.atan2(a[1] - center[1], a[0] - center[0])
    delta = (ang - a0 + math.pi) % (2 * math.pi) - math.pi

    on_arc = (np.abs(delta) <= abs(theta)) & (np.sign(delta) == math.copysign(1.0, theta))
    dist = np.hypot(rel[:, 0], rel[:, 1])
    radial = np.abs(dist - radius)
    to_ends = np.minimum(np.linalg.norm(pts - a, axis=1), np.linalg.norm(pts - b, axis=1))
    return np.where(on_arc, radial, to_ends)


def segment_error(pts: np.ndarray, i: int, j: int, bulge: float) -> tuple[float, int]:
    """Ecart max entre les points i..j et l'arc candidat, + index du pire point."""
    d = arc_distances(pts[i : j + 1], pts[i], pts[j], bulge)
    k = int(np.argmax(d))
    return float(d[k]), k


def fit_arc_segments(pts: np.ndarray, tol: float, closed: bool = True,
                     use_ls: bool = True) -> list[tuple[int, int, float]]:
    """Decoupe un contour en arcs, avec verification geometrique reelle.

    closed=True : pts est periodique (pts[0] suit pts[-1]), le dernier arc se referme.
    closed=False : polyligne ouverte.
    use_ls=True : cercle des moindres carres sur tout le morceau (plus stable
    que le cercle passant par 3 points, qui fabrique des micro-arcs).
    """
    n = len(pts)
    q = np.vstack([pts, pts[0]]) if closed else pts
    segments: list[tuple[int, int, float]] = []

    def rec(i: int, j: int, depth: int) -> None:
        a, b = q[i], q[j]
        chord = float(np.hypot(*(b - a)))
        if j - i <= 1 or depth > 32 or chord < 1e-6:
            segments.append((i, j, 0.0))
            return

        # Priorite a la droite : un dessin technique est fait de segments droits.
        # Le test porte sur le segment REELLEMENT ecrit (a -> b), pas sur une
        # droite infinie : sinon on accepte un morceau dont l'extremite derive.
        err_line, k_line = segment_error(q, i, j, 0.0)
        if err_line <= tol * 0.5:      # franchement plat : un arc n'apporterait rien
            segments.append((i, j, 0.0))
            return

        # Courbe : on essaie un cercle des moindres carres, mais on ne le garde
        # que s'il explique VRAIMENT mieux que la corde (sinon on remplit la
        # silhouette de micro-arcs).
        bulge = 0.0
        err_arc = float("inf")
        k_arc = k_line
        m = q[(i + j) // 2]
        circ = fit_circle_ls(q[i : j + 1]) if use_ls else circle_3pts(a, b, m)
        if circ is not None:
            ux, uy, _ = circ
            ang_a = math.atan2(a[1] - uy, a[0] - ux)
            ang_b = math.atan2(b[1] - uy, b[0] - ux)
            ang_m = math.atan2(m[1] - uy, m[0] - ux)
            d_m = norm_angle(ang_m - ang_a)
            d_b = norm_angle(ang_b - ang_a)
            sweep = d_b if (abs(d_m) < abs(d_b) and d_m * d_b > 0) else d_b - math.copysign(2 * math.pi, d_b)
            if abs(sweep) < math.pi * 0.95:    # au-dela : demi-tour, on coupe
                bulge = math.tan(sweep / 4.0)
                err_arc, k_arc = segment_error(q, i, j, bulge)
                if err_arc <= tol and abs(bulge) >= 0.02 and err_arc < err_line * 0.9:
                    segments.append((i, j, bulge))
                    return

        if err_line <= tol:
            segments.append((i, j, 0.0))
            return

        k = k_arc if err_arc < err_line else k_line
        if k <= 1 or k >= j - i - 1:
            k = (j - i) // 2
        rec(i, i + k, depth + 1)
        rec(i + k, j, depth + 1)

    if closed:
        rec(0, n // 2, 0)
        rec(n // 2, n, 0)
    else:
        rec(0, n - 1, 0)
    return [s for s in segments if s[1] > s[0]]


def max_deviation(pts: np.ndarray, segs, closed: bool = True) -> float:
    q = np.vstack([pts, pts[0]]) if closed else pts
    worst = 0.0
    for i, j, bulge in segs:
        err, _ = segment_error(q, i, j, bulge)
        worst = max(worst, err)
    return worst


# ---------------------------------------------------------------- dxf


def perimeter(pts: np.ndarray, closed: bool = True) -> float:
    p = np.vstack([pts, pts[:1]]) if closed else pts
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def resample(pts: np.ndarray, n: int | None = None, closed: bool = False) -> np.ndarray:
    """Re-echantillonne la polyligne a pas constant en longueur d'arc.

    closed=True : le dernier point n'est pas repete (boucle fermee sans doublon).
    """
    p = np.vstack([pts, pts[:1]]) if closed else pts
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    count = n if n is not None else max(600, len(pts))
    t = np.linspace(0.0, d[-1], count, endpoint=not closed)
    return np.column_stack([np.interp(t, d, p[:, k]) for k in range(2)])


def bulge_to_arc(a: np.ndarray, b: np.ndarray, bulge: float):
    """Arc (centre, rayon, angle_debut, angle_fin) equivalent a un bulge DXF."""
    chord = b - a
    length = float(np.hypot(*chord))
    if length < 1e-12 or abs(bulge) < 1e-12:
        return None
    theta = 4.0 * math.atan(bulge)
    mid = (a + b) / 2.0
    normal = np.array([-chord[1], chord[0]]) / length
    center = mid + normal * (length / 2.0) / math.tan(theta / 2.0)
    radius = float(np.hypot(*(a - center)))
    aa = math.degrees(math.atan2(a[1] - center[1], a[0] - center[0]))
    ab = math.degrees(math.atan2(b[1] - center[1], b[0] - center[0]))
    # DXF ARC tourne toujours dans le sens trigonometrique
    return center, radius, (aa, ab) if bulge > 0 else (ab, aa)


def write_dxf(
    pts: np.ndarray,
    segs: list[tuple[int, int, float]],
    name: str,
    width_cm: float,
    height_cm: float,
    out: Path,
    inner: tuple[np.ndarray, list[tuple[int, int, float]], bool] | None = None,
    details: list[tuple[np.ndarray, list[tuple[int, int, float]], bool]] | None = None,
    entities: list[tuple] | None = None,
) -> None:
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.CM
    doc.header["$MEASUREMENT"] = 1
    doc.header["$LUNITS"] = 2
    doc.header["$LUPREC"] = 2
    doc.header["$INSUNITS"] = 5
    doc.header["$DIMLFAC"] = 1.0      # le dessin est deja en cm

    doc.layers.add(name, color=7, lineweight=35)
    doc.layers.add("ASSISE", color=8, lineweight=13)
    doc.layers.add("DETAIL", color=8, lineweight=13)
    doc.layers.add("COTATION", color=8, lineweight=18)
    doc.layers.add("TEXTE", color=7)

    blk = doc.blocks.new(name, base_point=(0, 0, 0))
    vertices = [(pts[i][0], pts[i][1], bulge) for i, _, bulge in segs]
    blk.add_lwpolyline(vertices, format="xyb", close=True, dxfattribs={"layer": name})

    if inner is not None:
        ipts, isegs, iclosed = inner
        iverts = [(ipts[i][0], ipts[i][1], bulge) for i, _, bulge in isegs]
        if not iclosed:
            iverts.append((ipts[-1][0], ipts[-1][1], 0.0))
        blk.add_lwpolyline(iverts, format="xyb", close=iclosed, dxfattribs={"layer": "ASSISE"})

    for dpts, dsegs, dclosed in details or []:
        dverts = [(dpts[i][0], dpts[i][1], bulge) for i, _, bulge in dsegs]
        if not dclosed:
            dverts.append((dpts[-1][0], dpts[-1][1], 0.0))
        if len(dverts) >= 2:
            blk.add_lwpolyline(dverts, format="xyb", close=dclosed, dxfattribs={"layer": "DETAIL"})

    for ent in entities or []:
        kind = ent[0]
        if kind == "line":
            _, a, b = ent
            blk.add_line((a[0], a[1]), (b[0], b[1]), dxfattribs={"layer": "DETAIL"})
        elif kind == "arc":
            _, a, b, bulge = ent
            arc = bulge_to_arc(np.asarray(a), np.asarray(b), bulge)
            if arc is None:
                blk.add_line((a[0], a[1]), (b[0], b[1]), dxfattribs={"layer": "DETAIL"})
            else:
                c, r, (a0, a1) = arc
                blk.add_arc((c[0], c[1]), r, a0, a1, dxfattribs={"layer": "DETAIL"})
        elif kind == "poly":
            _, p, s, closed = ent
            verts = [(p[i][0], p[i][1], bulge) for i, _, bulge in s]
            if not closed:
                verts.append((p[-1][0], p[-1][1], 0.0))
            if len(verts) >= 2:
                blk.add_lwpolyline(verts, format="xyb", close=closed,
                                   dxfattribs={"layer": "DETAIL"})

    msp = doc.modelspace()
    msp.add_blockref(name, (0, 0), dxfattribs={"layer": name})

    # cotes (taille et retrait proportionnels : un objet de 60 cm ne doit pas
    # etre ecrase par une etiquette de 8 cm de haut, ni entoure de cotes a 26 cm)
    half_w, half_h = width_cm / 2.0, height_cm / 2.0
    s = max(0.35, min(1.0, width_cm / 260.0))
    off_dim = max(4.0, width_cm * 0.04)
    off_lbl = max(6.0, width_cm * 0.08)
    dimstyle = "Standard"
    ov = {
        "dimlfac": 1.0,
        "dimtxt": 9.0 * s,
        "dimasz": 3.5 * s,
        "dimexe": 3.0 * s,
        "dimexo": 2.0 * s,
        "dimgap": 2.0 * s,
        "dimdec": 1,
        "dimlunit": 2,
        "dimtad": 1,
    }
    d1 = msp.add_linear_dim(
        base=(0, -half_h - off_dim),
        p1=(-half_w, -half_h),
        p2=(half_w, -half_h),
        dimstyle=dimstyle,
        override=ov,
        dxfattribs={"layer": "COTATION"},
    )
    d1.render()

    d2 = msp.add_linear_dim(
        base=(half_w + off_dim, 0),
        p1=(half_w, -half_h),
        p2=(half_w, half_h),
        angle=90,
        dimstyle=dimstyle,
        override=ov,
        dxfattribs={"layer": "COTATION"},
    )
    d2.render()

    label = f"{name}  L {width_cm:.1f} x P {height_cm:.1f} cm"
    msp.add_text(label, height=8.0 * s, dxfattribs={"layer": "TEXTE"}).set_placement(
        (0, -half_h - off_lbl), align=TextEntityAlignment.MIDDLE_CENTER
    )

    ext = bbox.extents(msp)
    if ext.has_data:
        # ezdxf recopie ces valeurs depuis le layout au moment de la sauvegarde
        msp.dxf.extmin = ext.extmin
        msp.dxf.extmax = ext.extmax
        msp.dxf.limmin = (ext.extmin.x - 10, ext.extmin.y - 10)
        msp.dxf.limmax = (ext.extmax.x + 10, ext.extmax.y + 10)
        doc.set_modelspace_vport(height=height_cm * 1.6, center=(0, -height_cm * 0.1))

    doc.saveas(out)


# ---------------------------------------------------------------- main


def run(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convertit une image en DXF cote (cm).")
    ap.add_argument("image", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--width-cm", type=float, default=260.0, help="largeur reelle de l'objet")
    ap.add_argument("--tolerance-mm", type=float, default=2.0,
                    help="ecart max contour/arcs en mode photo")
    ap.add_argument("--smooth-px", type=float, default=0.0,
                    help="lissage gaussien force en pixels (0 = aucun en mode plan)")
    ap.add_argument("--step-cm", type=float, default=0.0,
                    help="pas de re-echantillonnage en cm (0 = auto)")
    ap.add_argument("--name", default="CANAPE", help="nom du bloc et du calque")
    ap.add_argument("--mode", choices=("auto", "photo", "plan"), default="auto",
                    help="photo = silhouette + assise ; plan = vectorisation des traits")
    ap.add_argument("--preset", choices=("fidele", "propre", "draft"), default="fidele",
                    help="fidele = suit la source ; propre = plus simple ; draft = rapide")
    ap.add_argument("--no-detail", action="store_true", help="ne pas extraire l'assise / les traits")
    ap.add_argument("--line-threshold", type=float, default=150.0,
                    help="seuil des traits (image de type plan)")
    ap.add_argument("--stroke-threshold", type=float, default=0.0,
                    help="seuil des traits vectorises (0 = Otsu automatique)")
    ap.add_argument("--seam-threshold", type=float, default=18.0,
                    help="seuil couture (image de type photo)")
    ap.add_argument("--arc-tol-mm", type=float, default=None,
                    help="ecart max des arcs en mode plan (defaut du preset)")
    ap.add_argument("--line-tol-px", type=float, default=None,
                    help="au-dessus de cet ecart un trait est courbe (defaut du preset)")
    ap.add_argument("--snap-px", type=float, default=None,
                    help="tolerance de collage des extremites (defaut du preset)")
    ap.add_argument("--join-px", type=float, default=None,
                    help="tolerance de prolongation aux intersections (defaut du preset)")
    ap.add_argument("--no-subpixel", action="store_true",
                    help="desactiver le recentrage sous-pixel")
    ap.add_argument("--native-details", action="store_true",
                    help="eclater les traits courbes en LINE/ARC independants")
    ap.add_argument("--min-detail-mm", type=float, default=0.0,
                    help="longueur mini d'un detail en mm (0 = tout garder ; "
                         "utile pour ignorer les hachures)")
    args = ap.parse_args(argv)

    presets = {
        "fidele": dict(rdp=None, arc=1.0, line=1.5, snap=1.5, join=3.0, sub=True),
        "propre": dict(rdp=2.0, arc=2.0, line=2.0, snap=2.0, join=4.0, sub=True),
        "draft": dict(rdp=3.0, arc=3.0, line=3.0, snap=2.5, join=5.0, sub=False),
    }
    preset = presets[args.preset]
    arc_tol_mm = args.arc_tol_mm if args.arc_tol_mm is not None else preset["arc"]
    line_tol_px = args.line_tol_px if args.line_tol_px is not None else preset["line"]
    snap_px = args.snap_px if args.snap_px is not None else preset["snap"]
    join_px = args.join_px if args.join_px is not None else preset["join"]
    subpixel = preset["sub"] and not args.no_subpixel

    img = cv2.imread(str(args.image), cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"Impossible de lire l'image : {args.image}")

    mode = args.mode
    if mode == "auto":
        mode = "plan" if is_line_art(img) else "photo"
    plan = mode == "plan"

    mask = load_mask(img)
    contour = main_contour(mask)

    x, y, w, h = cv2.boundingRect(contour.astype(np.int32))
    scale = args.width_cm / w  # cm par pixel, base sur l'objet et non sur l'image

    # Une photo a besoin d'un lissage gaussien (ombre, trame). Un plan au trait
    # doit rester exact : on se contente de supprimer les marches d'escalier avec
    # Douglas-Peucker, ce qui preserve les angles et la position des droites.
    sigma = 0.0
    if args.smooth_px > 0:
        sigma = args.smooth_px
    elif not plan:
        sigma = max(2.0, 0.010 * max(w, h))
    if sigma > 0:
        contour = smooth_closed(contour, sigma)
    elif plan:
        eps = max(0.8, 0.0012 * max(w, h)) if preset["rdp"] is None else preset["rdp"]
        contour = cv2.approxPolyDP(contour.reshape(-1, 1, 2).astype(np.float32),
                                   eps, True)[:, 0, :].astype(np.float64)

    # pas de re-echantillonnage : on ne garde que la forme, pas les marches d'escalier
    if args.step_cm > 0:
        step_cm = args.step_cm
    else:
        step_cm = (0.0005 if plan else 0.0025) * args.width_cm

    # image -> plan : Y inverse, centrage sur le centre de l'emprise
    cx, cy = x + w / 2.0, y + h / 2.0

    def to_cm(p: np.ndarray) -> np.ndarray:
        return np.column_stack([(p[:, 0] - cx) * scale, (cy - p[:, 1]) * scale])

    def sample(p: np.ndarray, closed: bool) -> np.ndarray:
        n = max(48, int(round(perimeter(p, closed) / step_cm)))
        return resample(p, n=n, closed=closed)

    pts = to_cm(contour)
    dense = sample(pts, closed=True)

    tol = arc_tol_mm / 10.0 if plan else args.tolerance_mm / 10.0
    segs = fit_arc_segments(dense, tol, closed=True, use_ls=True)
    err = max_deviation(dense, segs)

    inner = None
    details: list[tuple[np.ndarray, list[tuple[int, int, float]], bool]] = []
    entities: list[tuple] = []
    lines_px: list[np.ndarray] = []
    curves_px: list[np.ndarray] = []

    if not args.no_detail and plan:
        # vectorisation de tous les traits, la silhouette etant deja tracee
        paths = vectorize_strokes(img, args.stroke_threshold,
                                  min_len=max(6.0, 0.004 * max(w, h)),
                                  refine=subpixel)
        outer_poly = contour.reshape(-1, 1, 2).astype(np.int32)
        raw_lines = raw_curves = 0
        for path in paths:
            d = np.abs([cv2.pointPolygonTest(outer_poly, (float(a), float(b)), True)
                        for a, b in path])
            if float((d < 2.5).mean()) > 0.8:      # confondu avec la silhouette
                continue
            # Un trait de dessin technique est droit : on ajuste sa droite au lieu
            # de lisser le squelette, ce qui garde pente et position exactes.
            _, _, residu = fit_tls_line(path)
            if residu <= line_tol_px:
                lines_px.append(line_from_path(path, 1.0))
                raw_lines += 1
            else:
                px = smooth_open(path, 1.0)
                px = extend_ends(px, 1.0)
                curves_px.append(px)
                raw_curves += 1
        n_detected = raw_lines + raw_curves
        lines_px, curves_px = cleanup_planar(lines_px, curves_px, snap_px, join_px)
        if args.min_detail_mm > 0:
            mini = (args.min_detail_mm / 10.0) / scale      # px
            n0 = len(lines_px) + len(curves_px)
            lines_px = [p for p in lines_px if perimeter(p, False) >= mini]
            curves_px = [p for p in curves_px if perimeter(p, False) >= mini]
            print(f"filtre       : details < {args.min_detail_mm:g} mm ignores "
                  f"({n0 - len(lines_px) - len(curves_px)} traits)")
        for ln in lines_px:
            cm = to_cm(ln)
            entities.append(("line", cm[0], cm[1]))
        for px in curves_px:
            cm = to_cm(px)
            d2 = sample(cm, closed=False)
            dsegs = fit_arc_segments(d2, tol, closed=False, use_ls=True)
            if args.native_details:
                # un trait courbe eclate en LINE / ARC independants
                for i, j, bulge in dsegs:
                    if abs(bulge) < 1e-9:
                        entities.append(("line", d2[i], d2[j]))
                    else:
                        entities.append(("arc", d2[i], d2[j], bulge))
            elif len(dsegs) == 1:
                i, j, bulge = dsegs[0]
                entities.append(("line", d2[i], d2[j]) if abs(bulge) < 1e-9
                                else ("arc", d2[i], d2[j], bulge))
            else:
                entities.append(("poly", d2, dsegs, False))
        print(f"traits       : {len(paths)} chemins -> {n_detected} traits, apres "
              f"nettoyage {len(lines_px)} droites + {len(curves_px)} courbes")
    elif not args.no_detail:
        cushion_px = detect_cushion(img, mask, args.line_threshold)
        if cushion_px is not None:
            # l'assise est deja une grande region nette : la lisser comme le contour
            # (avec un sigma pousse) la ferait deborder de la silhouette
            cpts = smooth_closed(cushion_px, min(sigma, max(2.0, 0.010 * max(w, h))))
            cdense = sample(to_cm(cpts), closed=True)
            csegs = fit_arc_segments(cdense, tol, closed=True)
            inner = (cdense, csegs, True)
            print(f"assise       : {len(cushion_px)} points -> {len(csegs)} arcs (fermee)")
        else:
            seam_px = detect_seam(img, mask, args.seam_threshold)
            if seam_px is None:
                print("assise       : non detectee (contour seul)")
            else:
                sdense = resample(to_cm(seam_px), n=max(400, len(seam_px)))
                ssegs = fit_arc_segments(sdense, tol * 1.5, closed=False)
                inner = (sdense, ssegs, False)
                print(f"couture      : {len(seam_px)} points -> {len(ssegs)} arcs (ouverte)")

    width_cm = w * scale
    height_cm = h * scale
    write_dxf(dense, segs, args.name, width_cm, height_cm, args.output,
              inner=inner, details=details, entities=entities)

    print(f"mode         : {mode}")
    print(f"contour      : {len(contour)} points -> {len(segs)} arcs")
    if plan and sigma == 0.0:
        print(f"lissage      : aucun (droites conservees), pas {step_cm:.2f} cm")
    else:
        print(f"lissage      : sigma {sigma:.1f} px, pas {step_cm:.2f} cm")
    print(f"emprise      : {width_cm:.1f} x {height_cm:.1f} cm")
    print(f"ecart max    : {err * 10:.2f} mm")
    print(f"fichier      : {args.output}")


if __name__ == "__main__":
    run()
