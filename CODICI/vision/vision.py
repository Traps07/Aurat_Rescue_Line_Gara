"""
vision.py
=========
Modulo di visione per il robot line-follower.

Funzioni principali esportate:
  - get_frame_from_camera()     → cattura un frame dalla camera
  - load_world(img_bgr)         → crop + binarizzazione + mappa strada
  - find_line_error(road_u8)    → errore sterzo in pixel (+ = linea a destra)
  - detect_green_in_frame(...)  → rileva marcatori verdi e classifica lato
  - is_on_red_area(...)         → True se il centro frame e' su nastro rosso
  - apply_world_roi(img)        → solo il crop, senza binarizzare
"""

import cv2
import numpy as np

from config import (
    THRESH, USE_OTSU, BLUR_K,
    HSV_LOWER_GREEN, HSV_UPPER_GREEN,
    MIN_GREEN_FRAC, MIN_GREEN_AREA_PX, MORPH_CLEAN,
    GREEN_MIN_DIST_PX, GREEN_MAX_DIST_PX, GREEN_MAX_ASPECT,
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
#  VERDE
# ─────────────────────────────────────────────────────────────────────────────

def green_components(roi_bgr):
    """
    Trova i blob verdi nella ROI color.
    Ritorna (mask_verde, lista_componenti).
    Ogni componente: {'bbox':(x0,y0,x1,y1), 'centroid':(cx,cy), 'area':int}

    Filtri applicati:
      - area minima  (MIN_GREEN_AREA_PX): scarta rumore e riflessi piccoli
      - aspect ratio (GREEN_MAX_ASPECT):  scarta blob molto allungati
        (i marker RoboCup sono ~quadrati; riflessi e bordi sono strisce)
    """
    if roi_bgr.size == 0:
        return np.zeros(roi_bgr.shape[:2], np.uint8), []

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
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        # Scarta blob molto allungati (riflessi lineari, bordi pareti)
        if bh > 0 and bw > 0:
            aspect = max(bw / bh, bh / bw)
            if aspect > GREEN_MAX_ASPECT:
                continue
        x  = int(stats[i, cv2.CC_STAT_LEFT])
        y  = int(stats[i, cv2.CC_STAT_TOP])
        cx, cy = int(cents[i, 0]), int(cents[i, 1])
        comps.append({
            'bbox':     (x, y, x + bw - 1, y + bh - 1),
            'centroid': (cx, cy),
            'area':     area,
        })
    return mask, comps


def detect_green_in_frame(img_bgr, road_u8):
    """
    Rileva i marcatori verdi e li classifica rispetto alla linea nera
    (regola RoboCup 3.6):
      verde a SX  → 'left'   (svolta 90° sx)
      verde a DX  → 'right'  (svolta 90° dx)
      entrambi    → 'both'   (inversione 180°)
      nessuno     → None     (vai dritto)

    Filtri di validità blob:
      - distanza dalla linea in [GREEN_MIN_DIST_PX, GREEN_MAX_DIST_PX]
      - area e aspect ratio filtrati in green_components()
    """
    H, W = img_bgr.shape[:2]

    # Zona di rilevamento: meta' inferiore del frame.
    # I marker diventano rilevanti solo quando il robot e' vicino.
    y_start  = H // 2
    sub_bgr  = img_bgr[y_start:, :]
    sub_road = road_u8[y_start:, :]
    sub_H    = sub_bgr.shape[0]

    _, comps = green_components(sub_bgr)
    if not comps:
        return None

    # Posizione x della linea nera nella zona di rilevamento.
    # Prova 3 altezze; prende la prima valida.
    line_x = None
    for frac in (0.25, 0.50, 0.75):
        lx = _central_segment_x(sub_road, int(sub_H * frac))
        if lx is not None:
            line_x = lx
            break

    if line_x is None:
        return None   # nessuna linea → impossibile classificare lato

    left_valid  = False
    right_valid = False

    for c in comps:
        cx_c = float(c['centroid'][0])
        dist = abs(cx_c - line_x)

        # Scarta: troppo vicino (blob sulla linea) o troppo lontano (rumore)
        if dist < GREEN_MIN_DIST_PX or dist > GREEN_MAX_DIST_PX:
            continue

        if cx_c < line_x:
            left_valid  = True
        else:
            right_valid = True

    if left_valid and right_valid:
        return 'both'
    if left_valid:
        return 'left'
    if right_valid:
        return 'right'
    return None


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


