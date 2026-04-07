"""
vision.py
=========
Modulo di visione per il robot line-follower.

Funzioni principali esportate:
  - get_frame_from_camera()     → cattura un frame dalla camera
  - load_world(img_bgr)         → crop + binarizzazione + mappa strada
  - find_line_error(road_u8)    → errore sterzo in pixel (+ = linea a destra)
  - detect_green_in_frame(...)  → rileva marcatori verdi e classifica lato
  - is_on_red_area(...)         → True se il centro frame è su nastro rosso
  - apply_world_roi(img)        → solo il crop, senza binarizzare
"""

import cv2
import numpy as np

from config import (
    THRESH, USE_OTSU, BLUR_K,
    HSV_LOWER_GREEN, HSV_UPPER_GREEN,
    MIN_GREEN_FRAC, MIN_GREEN_AREA_PX, MORPH_CLEAN,
    ABOVE_PAD_Y, ABOVE_PAD_X, FRAC_BLACK_ABOVE_THR,
    ROI_H, ROI_W,
    EDGE_MARGIN,
    USE_WORLD_ROI, WORLD_X1, WORLD_Y1, WORLD_X2, WORLD_Y2,
    CAP,
    LINE_W_NEAR, LINE_W_MID, LINE_W_FAR,
    RED_CHECK_RADIUS, RED_MIN_RATIO,
)


# ─────────────────────────────────────────────────────────────────────────────
#  UTILITIES INTERNE
# ─────────────────────────────────────────────────────────────────────────────

def _anti_reflect_gray(img_bgr):
    """
    Converte in scala di grigi usando il canale L del colore LAB.
    Sopprime i riflessi speculari (picchi bianchi) clippando a 220.
    Questo migliora molto la binarizzazione su pavimenti lucidi.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L   = lab[:, :, 0]
    L   = np.clip(L, 0, 220).astype(np.uint8)
    return L


def _close_line(mask):
    """
    Operazione morfologica di chiusura per riempire i piccoli buchi
    nella linea nera (es. riflessi, giunzioni tra tiles).
    """
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _segments_in_row(row):
    """
    Trova tutti i segmenti contigui di pixel accesi in una riga.
    Ritorna lista di (start_col, end_col).
    """
    segments = []
    in_seg   = False
    start    = 0
    W        = len(row)
    for x in range(W):
        if row[x] > 0:
            if not in_seg:
                start  = x
                in_seg = True
        else:
            if in_seg:
                segments.append((start, x - 1))
                in_seg = False
    if in_seg:
        segments.append((start, W - 1))
    return segments


def _central_segment_x(road_u8, y):
    """
    Restituisce la x del centroide del segmento di linea più vicino
    al centro dell'immagine alla riga y.

    Gestisce correttamente il caso di più linee nere affiancate:
    sceglie quella al centro (la regola di gara dice "segui quella centrale").
    Ritorna None se alla riga y non c'è nessuna linea.
    """
    W   = road_u8.shape[1]
    row = road_u8[y]

    segs = _segments_in_row(row)
    if not segs:
        return None

    center = W / 2.0

    # Tra tutti i segmenti, prendi quello il cui centro è più vicino
    # al centro del frame.
    best = min(segs, key=lambda s: abs((s[0] + s[1]) / 2.0 - center))

    # Ritorna il centroide (media pesata dei pixel accesi nel segmento)
    s0, s1 = best
    sub    = road_u8[y, s0:s1 + 1].astype(float)
    total  = sub.sum()
    if total < 1:
        return float((s0 + s1) / 2.0)

    return float(s0 + np.dot(np.arange(s1 - s0 + 1, dtype=float), sub) / total)


# ─────────────────────────────────────────────────────────────────────────────
#  WORLD ROI  (crop immagine)
# ─────────────────────────────────────────────────────────────────────────────

def apply_world_roi(img_bgr):
    """
    Ritaglia l'immagine in base alle coordinate WORLD_* in config.py.
    Se USE_WORLD_ROI è False, ritorna l'immagine originale.
    """
    if not USE_WORLD_ROI:
        return img_bgr
    h, w = img_bgr.shape[:2]
    x1 = int(np.clip(WORLD_X1, 0, w - 1))
    y1 = int(np.clip(WORLD_Y1, 0, h - 1))
    x2 = int(np.clip(WORLD_X2, x1 + 1, w))
    y2 = int(np.clip(WORLD_Y2, y1 + 1, h))
    return img_bgr[y1:y2, x1:x2].copy()


# ─────────────────────────────────────────────────────────────────────────────
#  CAMERA
# ─────────────────────────────────────────────────────────────────────────────

def get_frame_from_camera(n_skip=5):
    """
    Cattura un frame dalla camera.
    Scarta n_skip frame per svuotare il buffer interno
    (evita di usare frame "vecchi" accumulati tra un'iterazione e la successiva).
    """
    ok = False
    for _ in range(n_skip):
        ok, frame = CAP.read()
    if not ok or frame is None:
        raise RuntimeError("Impossibile leggere dalla camera.")
    return apply_world_roi(frame)


# ─────────────────────────────────────────────────────────────────────────────
#  CARICAMENTO MONDO  (binarizzazione)
# ─────────────────────────────────────────────────────────────────────────────

def load_world(img_bgr):
    """
    Riceve un'immagine BGR (già croppata o meno), applica il crop
    e restituisce:
      img_bgr  – immagine a colori croppata
      img_gray – scala di grigi anti-riflesso
      road     – mappa booleana True dove c'è la linea nera

    La binarizzazione usa OTSU se USE_OTSU=True (consigliato):
    la soglia si adatta automaticamente all'illuminazione.
    """
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Immagine vuota.")

    img_bgr  = apply_world_roi(img_bgr)
    img_gray = _anti_reflect_gray(img_bgr)
    img_work = img_gray

    if BLUR_K and BLUR_K >= 3:
        k = BLUR_K if BLUR_K % 2 == 1 else BLUR_K + 1
        img_work = cv2.GaussianBlur(img_gray, (k, k), 0)

    if USE_OTSU:
        _, mask = cv2.threshold(
            img_work, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        _, mask = cv2.threshold(img_work, THRESH, 255, cv2.THRESH_BINARY_INV)

    mask = _close_line(mask)
    road = mask > 0

    return img_bgr, img_gray, road


# ─────────────────────────────────────────────────────────────────────────────
#  FIND LINE ERROR  ─  cuore del line follower
# ─────────────────────────────────────────────────────────────────────────────

def find_line_error(road_u8):
    """
    Calcola l'errore laterale della linea rispetto al centro del frame.

    Parametro
    ---------
    road_u8 : np.ndarray (H×W uint8, 0/255)
        Mappa binaria della linea NERA, già priva dei pixel verdi.
        255 = linea, 0 = sfondo.

    Ritorna
    -------
    error_px : float
        Errore in pixel:
          > 0 → linea a DESTRA del centro → il robot deve girare a DESTRA
          < 0 → linea a SINISTRA          → girare a SINISTRA
          0   → linea centrata
    found : bool
        True se almeno una fascia ha trovato la linea.

    Come funziona
    -------------
    Campiona la linea a 3 altezze nel frame:
      • NEAR (80% dall'alto): posizione attuale sotto il robot
      • MID  (55% dall'alto): posizione intermedia
      • FAR  (30% dall'alto): LOOKAHEAD – dove andrà il robot tra ~10cm

    Peso maggiore al FAR: il robot "anticipa" la curva prima di arrivarci,
    proprio come farebbe un sensore di linea con lookahead.

    Per ogni altezza, se ci sono PIÙ linee nere, viene scelta quella
    più vicina al centro del frame (regola: "segui la linea centrale").
    """
    H, W = road_u8.shape

    # Altezze di campionamento
    y_near = int(H * 0.80)
    y_mid  = int(H * 0.55)
    y_far  = int(H * 0.30)

    samples = [
        (y_near, LINE_W_NEAR),
        (y_mid,  LINE_W_MID),
        (y_far,  LINE_W_FAR),
    ]

    center        = W / 2.0
    total_weight  = 0.0
    weighted_err  = 0.0

    for y, w in samples:
        cx = _central_segment_x(road_u8, y)
        if cx is not None:
            weighted_err += w * (cx - center)
            total_weight += w

    if total_weight < 0.05:
        return 0.0, False

    return weighted_err / total_weight, True


# ─────────────────────────────────────────────────────────────────────────────
#  BYPASS CURVA — controllo allineamento verticale
# ─────────────────────────────────────────────────────────────────────────────

def line_is_straight(road_u8: np.ndarray, threshold_px: float) -> bool:
    """
    Controlla se la linea è "dritta" confrontando la sua posizione
    orizzontale nella fascia bassa (vicina) e nella fascia alta (lontana).

    Usata prima di eseguire una curva 90°: se il punto d'ingresso (basso)
    e il punto d'uscita (alto) della linea differiscono di meno di
    threshold_px pixel, la linea è di fatto rettilinea e la curva
    rilevata dalla griglia è un falso positivo (ramo laterale ignorabile).

    Parametri
    ---------
    road_u8      : mappa binaria linea nera (uint8, 0/255), senza verde.
    threshold_px : distanza massima (pixel) per considerare la linea dritta.

    Ritorna
    -------
    True  → linea dritta (bypass curva, vai dritto)
    False → curva reale  (esegui la manovra di curva)
    """
    H = road_u8.shape[0]

    # Campiona la linea vicino al robot (80 %) e lontano (25 %)
    y_near = int(H * 0.80)
    y_far  = int(H * 0.25)

    x_near = _central_segment_x(road_u8, y_near)
    x_far  = _central_segment_x(road_u8, y_far)

    # Se una delle due altezze non trova la linea, non possiamo decidere
    # → lasciamo che sia la curva a gestire la situazione.
    if x_near is None or x_far is None:
        return False

    return abs(x_far - x_near) <= threshold_px


# ─────────────────────────────────────────────────────────────────────────────
#  VERDE
# ─────────────────────────────────────────────────────────────────────────────

def green_components(roi_bgr):
    """
    Trova i blob verdi nella ROI color.
    Ritorna (mask_verde, lista_componenti).
    Ogni componente: {'bbox':(x0,y0,x1,y1), 'centroid':(cx,cy), 'area':int}
    """
    if roi_bgr.size == 0:
        return np.zeros((ROI_H, ROI_W), np.uint8), []

    hsv  = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,
                       np.array(HSV_LOWER_GREEN, dtype=np.uint8),
                       np.array(HSV_UPPER_GREEN, dtype=np.uint8))

    if MORPH_CLEAN:
        k    = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

    if (mask > 0).mean() < MIN_GREEN_FRAC:
        return mask, []

    num, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_GREEN_AREA_PX:
            continue
        x  = int(stats[i, cv2.CC_STAT_LEFT])
        y  = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = int(cents[i, 0]), int(cents[i, 1])
        comps.append({
            'bbox':     (x, y, x + bw - 1, y + bh - 1),
            'centroid': (cx, cy),
            'area':     area,
        })
    return mask, comps


def detect_green_in_frame(img_bgr, road_u8):
    """
    Rileva i marcatori verdi di intersezione e li classifica rispetto
    alla posizione della linea nera, seguendo esattamente le regole RoboCup:

    ┌─────────────────────────────────────────────────────────┐
    │  REGOLA VERDE (Sezione 3.6 del regolamento 2026)        │
    │                                                         │
    │  • 1 verde a SX della linea  →  'left'  (svolta 90° sx)│
    │  • 1 verde a DX della linea  →  'right' (svolta 90° dx)│
    │  • 2 verdi (sx E dx)         →  'both'  (inversione)   │
    │  • 0 verdi all'intersezione  →  None    (vai dritto)    │
    └─────────────────────────────────────────────────────────┘

    CLASSIFICAZIONE SINISTRA/DESTRA
    ────────────────────────────────
    Il lato viene determinato rispetto alla posizione della LINEA NERA
    (non rispetto al centro geometrico del frame).
    Questo è corretto perché la linea potrebbe non essere centrata durante
    una curva o dopo un piccolo errore di sterzo.

    VALIDAZIONE BLOB VERDE
    ──────────────────────
    Un blob verde è accettato solo se è VICINO alla linea nera:
    - Distanza minima GREEN_MIN_DIST_PX: esclude blob che stanno SULLA linea
    - Distanza massima GREEN_MAX_DIST_PX: esclude oggetti verdi lontani dalla linea
    Insieme, questi criteri distinguono il marcatore (accanto alla linea) da
    riflessi, pareti o altri oggetti verdi.
    """
    H, W = img_bgr.shape[:2]

    # ── zona di rilevamento: metà inferiore del frame ─────────────────
    # I marcatori diventano rilevanti quando il robot è vicino all'incrocio.
    y_start = H // 2
    sub_bgr  = img_bgr[y_start:, :]
    sub_road = road_u8[y_start:, :]
    sub_H    = sub_bgr.shape[0]

    _, comps = green_components(sub_bgr)
    if not comps:
        return None

    # ── posizione x della linea nera nella zona di rilevamento ────────
    # Prova 3 altezze diverse; prende la prima che trova la linea.
    line_x = None
    for frac in (0.25, 0.50, 0.75):
        lx = _central_segment_x(sub_road, int(sub_H * frac))
        if lx is not None:
            line_x = lx
            break

    if line_x is None:
        # Nessuna linea trovata nella zona → impossibile classificare
        return None

    # ── soglie di distanza blob ↔ linea ───────────────────────────────
    # I marker RoboCup sono 25mm × 25mm, posti a fianco della linea (1-2cm wide).
    # In un frame di ~21cm di larghezza su 410px, 1px ≈ 0.5mm.
    # Il marker occupa ~50px, posti a ≈ 10-30px dal bordo della linea.
    GREEN_MIN_DIST = 8    # px – più vicino = blob è SULLA linea (no marker)
    GREEN_MAX_DIST = 130  # px – più lontano = rumore / oggetto estraneo

    left_valid  = False
    right_valid = False

    for c in comps:
        cx_c = float(c['centroid'][0])

        # Distanza orizzontale tra centro blob e linea
        dist = abs(cx_c - line_x)

        # Filtra blob troppo vicini (sulla linea) o troppo lontani (rumore)
        if dist < GREEN_MIN_DIST or dist > GREEN_MAX_DIST:
            continue

        # Classifica: sinistra o destra della linea
        if cx_c < line_x:
            left_valid  = True
        else:
            right_valid = True

    # ── risultato ─────────────────────────────────────────────────────
    if left_valid and right_valid:
        return 'both'    # dead-end → inversione 180°
    if left_valid:
        return 'left'    # marker sinistra → svolta 90° sinistra
    if right_valid:
        return 'right'   # marker destra  → svolta 90° destra
    return None          # nessun marker valido → vai dritto


# ─────────────────────────────────────────────────────────────────────────────
#  ROSSO  (nastro fine percorso)
# ─────────────────────────────────────────────────────────────────────────────

def make_red_mask(bgr_patch):
    """Maschera HSV del rosso (che è a cavallo dello 0° in HSV → 2 range)."""
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    m1  = cv2.inRange(hsv, np.array([0,   80,  80],  dtype=np.uint8),
                           np.array([10,  255, 255], dtype=np.uint8))
    m2  = cv2.inRange(hsv, np.array([170, 80,  80],  dtype=np.uint8),
                           np.array([180, 255, 255], dtype=np.uint8))
    return cv2.bitwise_or(m1, m2)


def is_on_red_area(img_bgr, cy, cx, radius=None, min_ratio=None):
    """
    Ritorna True se nell'intorno di (cx, cy) c'è abbastanza rosso.
    Usato per rilevare il nastro rosso di fine percorso.
    """
    if radius    is None: radius    = RED_CHECK_RADIUS
    if min_ratio is None: min_ratio = RED_MIN_RATIO

    h, w  = img_bgr.shape[:2]
    y0    = max(0, cy - radius)
    y1    = min(h, cy + radius + 1)
    x0    = max(0, cx - radius)
    x1    = min(w, cx + radius + 1)
    patch = img_bgr[y0:y1, x0:x1]

    if patch.size == 0:
        return False

    return (make_red_mask(patch) > 0).mean() >= min_ratio


# ─────────────────────────────────────────────────────────────────────────────
#  FUNZIONE LEGACY (mantenuta per compatibilità con simulation / training)
# ─────────────────────────────────────────────────────────────────────────────

def compute_steering_from_band(world_gray):
    """
    Versione migliorata dello steering per la simulazione.
    Usa il centroide ponderato invece degli estremi sx/dx.
    """
    H, W = world_gray.shape
    _, bw = cv2.threshold(world_gray, 60, 255, cv2.THRESH_BINARY_INV)

    y_start = max(0, H // 2)
    band_h  = max(10, H - y_start)
    band    = bw[y_start:y_start + band_h, :]

    col_sum = np.sum(band > 0, axis=0).astype(float)
    total   = col_sum.sum()
    if total < 1.0:
        return 0.0

    indices  = np.arange(W, dtype=float)
    x_target = float(np.dot(col_sum, indices) / total)
    error_px = x_target - W / 2.0
    return float(np.degrees(np.arctan2(error_px, float(band_h))))


# ─────────────────────────────────────────────────────────────────────────────
#  START  (legacy, usato dalla simulazione)
# ─────────────────────────────────────────────────────────────────────────────

class StartAreaError(RuntimeError):
    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


def find_start(binary_img, H, W, edge_margin):
    H, W = binary_img.shape
    roi  = binary_img[H - 30:H, :]

    if not np.any(roi):
        raise StartAreaError("w")

    black_cols = np.any(roi, axis=0)
    areas, start = [], None
    for i, v in enumerate(black_cols):
        if v and start is None:
            start = i
        elif not v and start is not None:
            areas.append((start, i - 1))
            start = None
    if start is not None:
        areas.append((start, W - 1))
    if not areas:
        raise StartAreaError("w")

    img_center = W // 2

    def near(area):
        a, b = area
        return min(max(img_center, a), b)

    a, b = min(areas, key=lambda area: abs(near(area) - img_center))
    cx   = near((a, b))
    cy   = H - (ROI_H // 2)

    CENTER_TOL_PX = 30
    offset = cx - img_center
    if offset > CENTER_TOL_PX:
        raise StartAreaError("d")
    elif offset < -CENTER_TOL_PX:
        raise StartAreaError("s")

    return cy, cx, float(np.arctan2(-1.0, 0.0))


def at_edge(y, x, H, W):
    return y <= EDGE_MARGIN or x <= EDGE_MARGIN or x >= W - 1 - EDGE_MARGIN


# ─────────────────────────────────────────────────────────────────────────────
#  ROI ROBOT-CENTRICA  (legacy / simulazione)
# ─────────────────────────────────────────────────────────────────────────────

def crop_rotated(src, cy, cx, theta_deg, W, H):
    angle = 90.0 + theta_deg
    M     = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    is_color = src.ndim == 3
    border   = (0, 0, 0) if is_color else 0
    rot = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=border)

    x0 = int(cx - ROI_W // 2)
    x1 = x0 + ROI_W
    y1 = int(cy)
    y0 = y1 - ROI_H

    roi = np.zeros((ROI_H, ROI_W, 3), np.uint8) if is_color else np.zeros((ROI_H, ROI_W), np.uint8)

    yy0, yy1 = max(0, y0), min(H, y1)
    xx0, xx1 = max(0, x0), min(W, x1)
    if yy1 > yy0 and xx1 > xx0:
        ry0 = ROI_H - (y1 - yy0)
        ry1 = ry0 + (yy1 - yy0)
        rx0 = xx0 - x0
        rx1 = rx0 + (xx1 - xx0)
        roi[ry0:ry1, rx0:rx1] = rot[yy0:yy1, xx0:xx1]
    return roi


def get_roi_robot(safe_u8, cy, cx, theta_deg, W, H):
    return crop_rotated(safe_u8, cy, cx, theta_deg, W, H)


def get_roi_robot_color(img_bgr, cy, cx, theta_deg, W, H):
    return crop_rotated(img_bgr, cy, cx, theta_deg, W, H)
