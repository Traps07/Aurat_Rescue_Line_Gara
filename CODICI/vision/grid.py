"""
vision/grid.py
==============
Analisi a griglia 3×3 per il line follower.

L'immagine croppata viene divisa in 9 celle:

    [2,0] [2,1] [2,2]   ← FASCIA ALTA  (lontana, top immagine)
    [1,0] [1,1] [1,2]   ← FASCIA MEDIA
    [0,0] [0,1] [0,2]   ← FASCIA BASSA (vicina, bottom immagine)
      SX   CX    DX

Ogni cella vale:
  1  se la frazione di pixel neri > GRID_BLACK_THR  (c'è la linea)
  0  altrimenti

Notazione usata: il pattern di ogni fascia è letto come stringa '010'
  es. '010' = solo il centro è 1 = linea centrata in quella fascia.

I 10 CASI (dall'utente) e i codici situazione:

  CASO  CODICE              BASSA    MEDIA       ALTA        AZIONE
  ────  ──────────────────  ───────  ──────────  ──────────  ──────────────────────
   1    STRAIGHT            010      010         010         Avanti + allinea fine
   2    MISALIGN_LEFT       100      100|010     010|001     Riallinea da sinistra
   3    MISALIGN_RIGHT      001      001|010     010|100     Riallinea da destra
   4    CURVE_RIGHT         010      011|010     000|011     Curva 90° destra precisa
   5    CURVE_LEFT          010      110|010     000|110     Curva 90° sinistra precisa
   6    GAP                 *≠000    000         *           Gap: vai dritto
   7    JUNCTION_RIGHT      011      010         010         Incrocio dx, prosegui dritto
   8    JUNCTION_LEFT       110      010         010         Incrocio sx, prosegui dritto
   9    X_INTERSECTION      111      010         010         Incrocio X senza verde, dritto
  10    OFF_TRACK           111      000         000         Fuori pista, stop/recupero
"""

import numpy as np
import cv2
from config import GRID_BLACK_THR

# ─────────────────────────────────────────────────────────────────────────────
#  CODICI SITUAZIONE
# ─────────────────────────────────────────────────────────────────────────────
STRAIGHT         = "STRAIGHT"          # caso 1
MISALIGN_LEFT    = "MISALIGN_LEFT"     # caso 2
MISALIGN_RIGHT   = "MISALIGN_RIGHT"    # caso 3
CURVE_RIGHT      = "CURVE_RIGHT"       # caso 4
CURVE_LEFT       = "CURVE_LEFT"        # caso 5
GAP              = "GAP"               # caso 6
JUNCTION_RIGHT   = "JUNCTION_RIGHT"    # caso 7
JUNCTION_LEFT    = "JUNCTION_LEFT"     # caso 8
X_INTERSECTION   = "X_INTERSECTION"   # caso 9
OFF_TRACK        = "OFF_TRACK"         # caso 10
UNKNOWN          = "UNKNOWN"

# Descrizione testuale per il log
SITUATION_DESC = {
    STRAIGHT:       "Rettilineo (caso 1)",
    MISALIGN_LEFT:  "Disallineato a sinistra (caso 2)",
    MISALIGN_RIGHT: "Disallineato a destra (caso 3)",
    CURVE_RIGHT:    "Curva 90° DESTRA (caso 4)",
    CURVE_LEFT:     "Curva 90° SINISTRA (caso 5)",
    GAP:            "Gap nella linea (caso 6)",
    JUNCTION_RIGHT: "Incrocio con ramo destro (caso 7)",
    JUNCTION_LEFT:  "Incrocio con ramo sinistro (caso 8)",
    X_INTERSECTION: "Incrocio a X senza verde (caso 9)",
    OFF_TRACK:      "FUORI PISTA (caso 10)",
    UNKNOWN:        "Situazione sconosciuta",
}

# ─────────────────────────────────────────────────────────────────────────────
#  FUNZIONE PRINCIPALE: compute_grid
# ─────────────────────────────────────────────────────────────────────────────

def compute_grid(road_u8: np.ndarray, threshold: float = None) -> np.ndarray:
    """
    Calcola la griglia 3×3 dalla mappa binaria della linea nera.

    Parametri
    ---------
    road_u8   : immagine binaria (0=bianco, 255=nero/linea),
                con i pixel verdi già rimossi.
    threshold : soglia di nero (default: GRID_BLACK_THR dal config)

    Ritorna
    -------
    grid : np.ndarray shape (3,3) dtype int
        grid[0] = fascia BASSA  (bottom, vicina al robot)
        grid[1] = fascia MEDIA
        grid[2] = fascia ALTA   (top, lontana)
        grid[:,0] = colonna SX, grid[:,1] = CX, grid[:,2] = DX

    Come funziona
    -------------
    La divisione in 3 fasce avviene rispetto alle coordinate Y dell'immagine:
      fascia bassa → y ∈ [2H/3, H]   (in fondo all'immagine = vicino al robot)
      fascia media → y ∈ [H/3, 2H/3]
      fascia alta  → y ∈ [0, H/3]    (in cima all'immagine = lontano)

    La soglia >60% serve ad escludere:
      - macchie di sporco (piccole)
      - variazioni di illuminazione su un singolo tile
      - artefatti di compressione
    """
    if threshold is None:
        threshold = GRID_BLACK_THR

    H, W = road_u8.shape
    grid = np.zeros((3, 3), dtype=int)

    row_h = H // 3
    col_w = W // 3

    for r in range(3):
        # r=0 → fascia BASSA = bottom dell'immagine = y più grandi
        # r=2 → fascia ALTA  = top dell'immagine   = y più piccoli
        y0 = (2 - r) * row_h
        y1 = H if r == 0 else y0 + row_h   # l'ultima fascia prende i pixel rimanenti

        for c in range(3):
            x0 = c * col_w
            x1 = W if c == 2 else x0 + col_w

            cell = road_u8[y0:y1, x0:x1]
            if cell.size == 0:
                continue

            black_frac = float((cell > 127).mean())
            grid[r, c] = 1 if black_frac >= threshold else 0

    return grid


# ─────────────────────────────────────────────────────────────────────────────
#  UTILITÀ: stampa e visualizzazione
# ─────────────────────────────────────────────────────────────────────────────

def row_str(grid: np.ndarray, r: int) -> str:
    """Restituisce la riga r come stringa es. '010'."""
    return ''.join(str(grid[r, c]) for c in range(3))


def grid_str(grid: np.ndarray) -> str:
    """Restituisce la griglia leggibile: 'bot=010 mid=010 top=010'."""
    return f"bot={row_str(grid,0)} mid={row_str(grid,1)} top={row_str(grid,2)}"


def draw_grid_overlay(img_bgr: np.ndarray, grid: np.ndarray,
                      situation: str = "") -> np.ndarray:
    """
    Disegna la griglia sopra l'immagine a colori per il debug.
    Celle = 1 → sfondo rosso semitrasparente.
    """
    H, W = img_bgr.shape[:2]
    out  = img_bgr.copy()
    row_h = H // 3
    col_w = W // 3

    for r in range(3):
        y0 = (2 - r) * row_h
        y1 = H if r == 0 else y0 + row_h
        for c in range(3):
            x0 = c * col_w
            x1 = W if c == 2 else x0 + col_w
            if grid[r, c] == 1:
                overlay = out.copy()
                cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1),
                              (0, 0, 220), -1)
                cv2.addWeighted(overlay, 0.30, out, 0.70, 0, out)
            # Bordo cella
            cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (0, 220, 220), 1)
            # Valore 0/1
            cv2.putText(out, str(grid[r, c]),
                        (x0 + col_w // 2 - 6, y0 + row_h // 2 + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Etichette fasce
    for r, label in enumerate(["BASSA", "MEDIA", "ALTA "]):
        y0 = (2 - r) * row_h
        cv2.putText(out, label, (4, y0 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 200), 1)

    # Situazione
    if situation:
        cv2.putText(out, situation, (4, H - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    return out


# ─────────────────────────────────────────────────────────────────────────────
#  CLASSIFY_GRID  ─  cuore della logica decisionale
# ─────────────────────────────────────────────────────────────────────────────

def classify_grid(grid: np.ndarray) -> str:
    """
    Classifica la griglia 3×3 in uno dei 10 casi definiti dall'utente.

    Regole di priorità (dall'alto verso il basso):
      OFF_TRACK > GAP > X_INTERSECTION > CURVE > JUNCTION > MISALIGN > STRAIGHT

    L'uso delle tuple permette confronti esatti e pattern multipli
    (es. caso 2 accetta sia mid=100 che mid=010).
    """
    bot = (grid[0, 0], grid[0, 1], grid[0, 2])   # (SX, CX, DX)
    mid = (grid[1, 0], grid[1, 1], grid[1, 2])
    top = (grid[2, 0], grid[2, 1], grid[2, 2])

    # ── Caso 10: fuori pista ───────────────────────────────────────────
    # bot=111, mid=000, top=000  → robot finito fuori dal tracciato
    if bot == (1, 1, 1) and mid == (0, 0, 0):
        return OFF_TRACK

    # ── Caso 6: gap nella linea ────────────────────────────────────────
    # mid=000 ma bot non vuoto → buco/interruzione nella linea
    if mid == (0, 0, 0) and bot != (0, 0, 0):
        return GAP

    # ── Caso 9: incrocio X senza verde ────────────────────────────────
    # bot=111, mid=010, top=010 → linea a T o X, prosegui dritto
    if bot == (1, 1, 1) and mid[1] == 1 and mid[0] == 0 and mid[2] == 0:
        return X_INTERSECTION

    # ── Incrocio T in fascia MEDIA — ramo destro (bot=010, mid=011, top con centro)
    # La linea entra centrata, ha un ramo a destra nel mid, e continua
    # centrata in alto: NON e' una curva, e' un incrocio. Vai dritto.
    # Deve essere controllato PRIMA di CURVE_RIGHT perche' lo stesso
    # pattern mid=011 con top vuoto e' curva, con top centro e' incrocio.
    if (bot == (0, 1, 0)
            and mid[1] == 1 and mid[2] == 1 and mid[0] == 0
            and top[1] == 1):
        return JUNCTION_RIGHT

    # ── Incrocio T in fascia MEDIA — ramo sinistro (bot=010, mid=110, top con centro)
    if (bot == (0, 1, 0)
            and mid[1] == 1 and mid[0] == 1 and mid[2] == 0
            and top[1] == 1):
        return JUNCTION_LEFT

    # ── Caso 4: curva 90° DESTRA ──────────────────────────────────────
    # La linea in bot ha il centro acceso, mid si estende a destra,
    # e top NON ha il centro (la linea non continua dritta = non e' incrocio).
    # Rilassato rispetto a prima: non importa se bot ha anche SX o DX accesi
    # (robot leggermente fuori centro) — basta che il centro di bot sia visibile.
    if (bot[1] == 1
            and mid[2] == 1 and mid[0] == 0
            and top[1] == 0):
        return CURVE_RIGHT

    # ── Caso 5: curva 90° SINISTRA ────────────────────────────────────
    if (bot[1] == 1
            and mid[0] == 1 and mid[2] == 0
            and top[1] == 0):
        return CURVE_LEFT

    # ── Caso 7: incrocio con ramo destro (bot=011) ────────────────────
    # Linea principale centrata + ramo a destra nella fascia bassa.
    # Richiede top[1]==1: la linea deve continuare dritta in alto.
    if bot == (0, 1, 1) and mid[1] == 1 and top[1] == 1:
        return JUNCTION_RIGHT

    # ── Caso 8: incrocio con ramo sinistro (bot=110) ──────────────────
    if bot == (1, 1, 0) and mid[1] == 1 and top[1] == 1:
        return JUNCTION_LEFT

    # ── Caso 2: disallineato a sinistra ───────────────────────────────
    # La linea appare sul lato SX della fascia bassa → robot deriva a dx
    # Accetta sia bot=100 che bot=110 (linea parzialmente a sx)
    if bot[0] == 1 and bot[1] == 0 and bot[2] == 0:
        return MISALIGN_LEFT

    # ── Caso 3: disallineato a destra ─────────────────────────────────
    if bot[0] == 0 and bot[1] == 0 and bot[2] == 1:
        return MISALIGN_RIGHT

    # ── Caso 1: rettilineo ────────────────────────────────────────────
    # Condizione principale: centro bassa acceso + mid non vuoto.
    # Non importa dove si trova esattamente la linea nel mid: find_line_error
    # calcola la correzione fine in gradi e il robot si riallinea da solo.
    if bot[1] == 1 and mid != (0, 0, 0):
        return STRAIGHT

    # ── Fallback: linea presente ma pattern non riconosciuto ──────────
    # Se esiste una qualsiasi linea in bot o mid, vai dritto con correzione.
    # UNKNOWN rimane solo se il frame e' completamente privo di linea nera.
    if bot != (0, 0, 0) or mid != (0, 0, 0):
        return STRAIGHT

    return UNKNOWN
