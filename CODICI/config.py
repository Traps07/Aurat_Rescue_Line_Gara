import os
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ──────────────────────────────────────────────────
#  CAMERA / INGRESSO
# ──────────────────────────────────────────────────
CAM_INDEX = 0
WIDTH     = 640
HEIGHT    = 480
CAP       = cv2.VideoCapture(CAM_INDEX)
CAP.set(cv2.CAP_PROP_FRAME_WIDTH,  int(WIDTH))
CAP.set(cv2.CAP_PROP_FRAME_HEIGHT, int(HEIGHT))

PORTA = "/dev/tty.usbserial-1140"

# ──────────────────────────────────────────────────
#  WORLD ROI  (crop su 640×480)
# ──────────────────────────────────────────────────
USE_WORLD_ROI = True
WORLD_X1 = 110
WORLD_Y1 = 100
WORLD_X2 = 520
WORLD_Y2 = 400

# ──────────────────────────────────────────────────
#  BINARIZZAZIONE LINEA NERA
# ──────────────────────────────────────────────────
USE_OTSU = True
THRESH   = 120
BLUR_K   = 0

# ──────────────────────────────────────────────────
#  GRIGLIA 3x3
#  Fascia bassa  = y [2H/3 .. H]   (piu vicina al robot)
#  Fascia media  = y [H/3  .. 2H/3]
#  Fascia alta   = y [0    .. H/3]  (piu lontana)
#  Col sx/cx/dx  = x [0..W/3 / W/3..2W/3 / 2W/3..W]
#  Una cella vale 1 se la % di pixel neri > GRID_BLACK_THR
# ──────────────────────────────────────────────────
GRID_BLACK_THR = 0.60

# ──────────────────────────────────────────────────
#  VERDE (HSV)
# ──────────────────────────────────────────────────
HSV_LOWER_GREEN   = (35, 60,  60)   # saturazione/valore minimi alzati: meno falsi positivi
HSV_UPPER_GREEN   = (85, 255, 255)
MIN_GREEN_FRAC    = 0.04            # almeno 4% del sub-frame deve essere verde
MIN_GREEN_AREA_PX = 500             # blob troppo piccoli = rumore/riflesso
MORPH_CLEAN       = True
# Distanza orizzontale blob<->linea nera (pixel nel frame croppato ~410px)
# Troppo vicino = blob E' sulla linea; troppo lontano = rumore/parete
GREEN_MIN_DIST_PX = 18
GREEN_MAX_DIST_PX = 90
# Aspect ratio blob verde: marker RoboCup 25x25mm e' circa quadrato.
# Blobs molto allungati (es. riflessi lineari) vengono scartati.
GREEN_MAX_ASPECT  = 4.0
GREEN_CONFIRM_FRAMES = 3
GREEN_COOLDOWN_STEPS = 30
GREEN_PRE_CM  = 3
GREEN_POST_CM = 2

# ──────────────────────────────────────────────────
#  CURVA 90 PRECISA
# ──────────────────────────────────────────────────
CURVE_PRE_CM        = 3    # cm di avanzamento prima di girare
CURVE_POST_CM       = 2    # cm di avanzamento dopo aver trovato la linea
CURVE_FIRST_ANGLE   = 45   # gradi del primo mezzo giro
FINE_CORRECTION_DEG = 10   # correzione fine se la linea non e' centrata

# Quanti frame CONSECUTIVI di pattern CURVE_RIGHT/LEFT servono prima di
# eseguire la manovra di scatto a 45°.
# - Curve morbide (S, archi, diagonali): il pattern cambia ogni 1-2 frame
#   -> contatore non raggiunge la soglia -> il robot usa _rt_step (corretto)
# - Angoli netti a 90°: il pattern persiste per molti frame man mano che
#   il robot si avvicina -> contatore raggiunge la soglia -> scatto (corretto)
CURVE_CONFIRM_FRAMES = 3

# Ricerca linea dopo la curva: se dopo i 45° iniziali la linea non e'
# visibile, il robot ruota a passi di CURVE_SEARCH_STEP_DEG nella stessa
# direzione fino a trovarla, per un massimo di CURVE_SEARCH_MAX_DEG gradi.
CURVE_SEARCH_STEP_DEG = 5
CURVE_SEARCH_MAX_DEG  = 90

# ──────────────────────────────────────────────────
#  GUIDA LINEA (realtime)
# ──────────────────────────────────────────────────
LINE_KP            = 0.25   # aumentato da 0.18: risposta piu' pronta su curve morbide/S
LINE_DEAD_ZONE_DEG = 3.0    # abbassata da 4.0: corregge prima che l'errore cresca
LINE_MAX_TURN_DEG  = 35.0   # aumentato da 28.0: permette correzioni piu' ampie su archi stretti
LINE_W_NEAR = 0.25
LINE_W_MID  = 0.35
LINE_W_FAR  = 0.40

# ──────────────────────────────────────────────────
#  ROSSO
# ──────────────────────────────────────────────────
RED_CHECK_RADIUS = 20
RED_MIN_RATIO    = 0.25

# ──────────────────────────────────────────────────
#  COMPORTAMENTO INTERATTIVO
#  True  -> richiede INVIO prima di curve/verde/stop
#  False -> tutto automatico
# ──────────────────────────────────────────────────
REQUIRE_ENTER = True

# ──────────────────────────────────────────────────
#  MACCHINA A STATI
# ──────────────────────────────────────────────────
STATO_LINEA    = 1
STATO_STANZA   = 2
STATO_OSTACOLO = 3
STATO_STOP     = 4

SHOW_DEBUG_WINDOW = True
