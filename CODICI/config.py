import os
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ──────────────────────────────────────────────────
#  CAMERA / INGRESSO
# ──────────────────────────────────────────────────
USE_CAMERA  = True
CAM_INDEX   = 0
WIDTH       = 640
HEIGHT      = 480
CAP         = cv2.VideoCapture(CAM_INDEX)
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
#
#  Una cella vale 1 se la % di pixel neri > GRID_BLACK_THR
# ──────────────────────────────────────────────────
GRID_BLACK_THR = 0.60

# ──────────────────────────────────────────────────
#  VERDE (HSV)
# ──────────────────────────────────────────────────
HSV_LOWER_GREEN   = (35, 40,  40)
HSV_UPPER_GREEN   = (85, 255, 255)
MIN_GREEN_FRAC    = 0.02
MIN_GREEN_AREA_PX = 200
MORPH_CLEAN       = True
ABOVE_PAD_Y          = 6
ABOVE_PAD_X          = 4
FRAC_BLACK_ABOVE_THR = 0.50
GREEN_CONFIRM_FRAMES = 3
GREEN_COOLDOWN_STEPS = 30
GREEN_PRE_CM  = 3
GREEN_POST_CM = 2

# ──────────────────────────────────────────────────
#  CURVA 90 PRECISA (2 mezze rotazioni + foto)
# ──────────────────────────────────────────────────
CURVE_PRE_CM        = 3
CURVE_POST_CM       = 2
CURVE_FIRST_ANGLE   = 45
FINE_CORRECTION_DEG = 10
# cm di avanzamento intermedio quando, dopo i primi 45°, la linea
# risulta sul lato OPPOSTO alla curva (robot leggermente in anticipo)
CURVE_INTER_CM      = 2

# Soglia bypass curva: se il punto iniziale (basso) e il punto finale
# (alto) della linea distano meno di CURVE_BYPASS_PX pixel in orizzontale,
# la curva viene ignorata e il robot va dritto.
# ROI = 410px ≈ 21cm  →  1px ≈ 0.5mm  →  40px ≈ 2cm
# Aumenta se bypassa troppo poco; diminuisci se bypassa troppo.
CURVE_BYPASS_PX = 40

# ──────────────────────────────────────────────────
#  GUIDA LINEA (realtime)
# ──────────────────────────────────────────────────
LINE_KP            = 0.18
LINE_DEAD_ZONE_DEG = 4.0
LINE_MAX_TURN_DEG  = 28.0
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
STATO          = STATO_LINEA

SHOW_DEBUG_WINDOW = True

# Legacy (richiesti da vision.py)
BALL_DIAMETER  = 10
R              = BALL_DIAMETER // 2
START_Y_OFFSET = 30
FONT           = cv2.FONT_HERSHEY_SIMPLEX
ROI_W, ROI_H   = 200, 50
DS_W,  DS_H    = 60,  20
EDGE_MARGIN    = 50
FIELD_W_CM     = 21.0
FIELD_H_CM     = 15.0
LR             = 0.12
L2             = 1e-5
EPOCHS_ON_T    = 8
ANTI_SWING     = True
STRAIGHT_AFTER_ZIGZAG = 1
OVERLAY_FRAMES = 30
CONTROL_Y_TRIGGER = ROI_H - 4
PRE_FWD_PX     = 20.0
POST_FWD_PX    = 0.0
STEP_PX        = 3.0
STEER_DEG      = 6.0
THRESH_VAL     = 120
LOOK_VIS       = False
SHOW_ROAD_ROI  = False
PILOT_WEIGHTS_PATH = os.path.join(BASE_DIR, 'Train', 'pilot_weights.npz')
TELEOP_DATA_PATH   = os.path.join(BASE_DIR, 'Train', 'teleop_data.npz')
