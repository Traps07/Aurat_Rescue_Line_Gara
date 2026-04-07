"""
main_robot.py v4 - Grid-based line follower
RoboCup Rescue Line 2026

GUIDA IN SINTESI
────────────────
• Griglia 3×3 (10 casi) decide il COMPORTAMENTO
• find_line_error decide la CORREZIONE FINE (realtime)
• Curva 90°: avanti → 45° → foto → se linea trovata si riaggancia,
             altrimenti ruota 5° alla volta finché non la trova
• Verde: conferma su N frame → manovra con Enter
• Rosso: stop finale

MODI DI ESECUZIONE
──────────────────
Realtime (no Enter): STRAIGHT, GAP, MISALIGN, JUNCTION, X_INTERSECTION
Confermato (Enter) : CURVE_*, verde, STOP, OFF_TRACK

PROTOCOLLO ARDUINO
──────────────────
  'e'      → avanti ~0.5cm  ACK='1' / '3'=stagnola
  'd{n},'  → destra n°      ACK='1'
  'a{n},'  → sinistra n°    ACK='1'
  'w{n},'  → avanti n cm    ACK='1' / '3'=stagnola
  's{n},'  → indietro n cm  ACK='1'
  'p'      → stop           ACK='1'
  Async: '3'=stagnola→STANZA  '4'=Arduino pronto
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import time
from time import sleep

import config as CFG
from config import (
    PORTA,
    STATO_LINEA, STATO_STANZA, STATO_OSTACOLO, STATO_STOP,
    LINE_KP, LINE_DEAD_ZONE_DEG, LINE_MAX_TURN_DEG,
    GREEN_CONFIRM_FRAMES, GREEN_COOLDOWN_STEPS,
    GREEN_PRE_CM, GREEN_POST_CM,
    GRID_BLACK_THR,
    CURVE_PRE_CM, CURVE_POST_CM,
    CURVE_FIRST_ANGLE, FINE_CORRECTION_DEG, CURVE_CONFIRM_FRAMES,
    CURVE_SEARCH_STEP_DEG, CURVE_SEARCH_MAX_DEG,
    REQUIRE_ENTER,
    SHOW_DEBUG_WINDOW,
)
from vision.vision import (
    get_frame_from_camera, load_world,
    find_line_error, detect_green_in_frame, is_on_red_area,
)
from vision.grid import (
    compute_grid, classify_grid, grid_str, draw_grid_overlay, SITUATION_DESC,
    STRAIGHT, MISALIGN_LEFT, MISALIGN_RIGHT,
    CURVE_RIGHT, CURVE_LEFT, GAP,
    JUNCTION_RIGHT, JUNCTION_LEFT, X_INTERSECTION,
    OFF_TRACK, UNKNOWN,
)
from utils.robot_serial_client import RobotSerialClient, SerialConfig


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _ts(): return time.strftime('%H:%M:%S')
def _log(msg): print(f"  [{_ts()}] {msg}")

def _wait_enter(action_desc: str):
    """Stampa l'azione e aspetta INVIO (se REQUIRE_ENTER=True)."""
    print(f"\n  ┌{'─'*52}┐")
    print(f"  │  AZIONE: {action_desc:<42s}│")
    print(f"  └{'─'*52}┘")
    if REQUIRE_ENTER:
        input("     → Premi INVIO per eseguire... ")
    print()

def _turn_cmd(degrees: float) -> str:
    angle = max(3, int(round(abs(degrees))))
    return f"d{angle:03d}," if degrees > 0 else f"a{angle:03d},"

def _capture(n_skip=5):
    """Cattura frame, binarizza, rimuove verde, calcola griglia.

    n_skip=5 → loop principale (svuota buffer da frame vecchi)
    n_skip=1 → dentro le curve (1 lettura veloce, buffer gia' svuotato)
    """
    frame = get_frame_from_camera(n_skip=n_skip)
    img_bgr, _, road = load_world(frame)
    road_u8 = (road.astype(np.uint8) * 255)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gm  = cv2.inRange(hsv,
                      np.array(CFG.HSV_LOWER_GREEN, dtype=np.uint8),
                      np.array(CFG.HSV_UPPER_GREEN, dtype=np.uint8))
    road_ng = road_u8.copy()
    road_ng[gm > 0] = 0

    grid = compute_grid(road_ng, GRID_BLACK_THR)
    return img_bgr, road_ng, grid


def _line_visible(grid) -> bool:
    """True se la linea e' visibile in QUALSIASI cella della griglia.
    Controlla tutte e 3 le fasce: dopo una rotazione di 45° la linea
    potrebbe comparire prima in mid o top, non ancora in bot.
    """
    return bool(grid.any())


# ─────────────────────────────────────────────────────────────────────────────
#  CONTROLLER
# ─────────────────────────────────────────────────────────────────────────────

class RobotController:
    def __init__(self, client: RobotSerialClient):
        self.client = client
        self.state  = STATO_LINEA
        self.green_frames   = 0
        self.green_side     = None
        self.green_cooldown = 0
        # Contatori per la conferma curva (evita scatti su curve morbide/archi)
        self.curve_frames   = 0
        self.curve_dir      = None
        if SHOW_DEBUG_WINDOW:
            cv2.namedWindow("DEBUG",   cv2.WINDOW_AUTOSIZE)
            cv2.namedWindow("GRIGLIA", cv2.WINDOW_AUTOSIZE)

    # ─────────────────── LOOP ────────────────────────────────────────
    def step(self) -> bool:
        if SHOW_DEBUG_WINDOW:
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                return False

        msg = self.client.read_async()
        if msg == '3':
            _log("STAGNOLA → STATO_STANZA")
            self.state = STATO_STANZA

        if self.state == STATO_LINEA:    return self._linea()
        if self.state == STATO_STANZA:   return self._stanza()
        if self.state == STATO_OSTACOLO: return self._ostacolo()
        if self.state == STATO_STOP:     return self._stop()
        return True

    # ─────────────────── STATO LINEA ─────────────────────────────────
    def _linea(self) -> bool:
        img_bgr, road_ng, grid = _capture()
        H, W = img_bgr.shape[:2]
        sit  = classify_grid(grid)
        _log(f"{grid_str(grid)}  →  {SITUATION_DESC.get(sit, sit)}")

        if SHOW_DEBUG_WINDOW:
            cv2.imshow("DEBUG",   img_bgr)
            cv2.imshow("GRIGLIA", draw_grid_overlay(img_bgr, grid,
                                   SITUATION_DESC.get(sit, '')))

        # ── ROSSO ─────────────────────────────────────────────────────
        if is_on_red_area(img_bgr, H - 20, W // 2):
            _log("ROSSO → STOP")
            _wait_enter("STOP — nastro rosso (fine percorso)")
            self.client.send_and_wait_ok("p")
            self.state = STATO_STOP
            return True

        # ── VERDE ─────────────────────────────────────────────────────
        if self.green_cooldown > 0:
            self.green_cooldown -= 1
        else:
            ga = self._check_green(img_bgr, road_ng)
            if ga is not None:
                self._do_green(ga)
                return True

        # ── GRIGLIA ───────────────────────────────────────────────────
        if sit == OFF_TRACK:
            _log("FUORI PISTA!")
            _wait_enter("FUORI PISTA — indietro 3cm")
            self.client.send_and_wait_ok("s003,")
            return True

        if sit == CURVE_RIGHT or sit == CURVE_LEFT:
            direction = 'right' if sit == CURVE_RIGHT else 'left'
            if self.curve_dir == direction:
                self.curve_frames += 1
            else:
                # Direzione cambiata o primo frame: ricomincia il conteggio
                self.curve_dir    = direction
                self.curve_frames = 1

            if self.curve_frames >= CURVE_CONFIRM_FRAMES:
                # Confermata: esegui lo scatto a 45°
                self.curve_frames = 0
                self.curve_dir    = None
                self._do_curve(direction)
            else:
                # Non ancora confermata: va dritto con correzione fine
                # (gestisce curve morbide, archi, diagonali senza scattare)
                _log(f"Curva {direction} ({self.curve_frames}/{CURVE_CONFIRM_FRAMES}) → rt_step")
                self._rt_step(road_ng, f"Curva in conferma ({direction})")
            return True

        # Situazione non-curva: resetta il contatore di conferma
        self.curve_frames = 0
        self.curve_dir    = None

        # CASI REALTIME (no Enter, loop rapido)
        if sit in (STRAIGHT, JUNCTION_RIGHT, JUNCTION_LEFT, X_INTERSECTION):
            self._rt_step(road_ng, SITUATION_DESC.get(sit, ''))
            return True

        if sit == MISALIGN_LEFT:
            self._rt_step(road_ng, "Riallineamento sx", kp=1.6)
            return True

        if sit == MISALIGN_RIGHT:
            self._rt_step(road_ng, "Riallineamento dx", kp=1.6)
            return True

        if sit == GAP:
            _log("GAP: avanti dritto")
            ok, ack = self.client.send_and_wait_ok("e")
            if ack == '3': self.state = STATO_STANZA
            return True

        # UNKNOWN: passo cauto
        _log("Situazione sconosciuta, un passo")
        ok, ack = self.client.send_and_wait_ok("e")
        if ack == '3': self.state = STATO_STANZA
        return True

    # ─────────────────── REALTIME STEP ───────────────────────────────
    def _rt_step(self, road_ng, label='', kp=1.0):
        """Correzione sterzo + step 'e'."""
        error_px, found = find_line_error(road_ng)
        if found:
            corr = float(np.clip(LINE_KP * kp * error_px,
                                 -LINE_MAX_TURN_DEG, LINE_MAX_TURN_DEG))
            if abs(corr) >= LINE_DEAD_ZONE_DEG:
                dir_s = f"dx +{corr:.1f}°" if corr > 0 else f"sx {corr:.1f}°"
                _log(f"{label} | {dir_s}")
                ok, ack = self.client.send_and_wait_ok(_turn_cmd(corr))
                if ack == '3': self.state = STATO_STANZA; return
            else:
                _log(f"{label} | dritto")
        else:
            _log(f"{label} | linea assente, avanzo")

        ok, ack = self.client.send_and_wait_ok("e")
        if ack == '3': self.state = STATO_STANZA

    # ─────────────────── CURVA 90° ───────────────────────────────────
    def _do_curve(self, direction: str):
        """
        Curva 90° con ricerca automatica della linea.

        Fasi:
          0. avanza CURVE_PRE_CM per centrare sull'incrocio
          1. gira CURVE_FIRST_ANGLE° (45°)
          2. foto (1 frame):
             • linea visibile in fascia bassa → vai alla correzione fine
             • linea NON visibile → ruota CURVE_SEARCH_STEP_DEG (5°) alla
               volta nella stessa direzione, rifai foto, ripeti fino a
               CURVE_SEARCH_MAX_DEG gradi aggiuntivi
          3. correzione fine: se la linea non è centrata, aggiusta di
             FINE_CORRECTION_DEG; se non c'è nulla, avanza di 2 step
          4. avanza CURVE_POST_CM e ritorna al loop principale
        """
        DT = "DESTRA"  if direction == 'right' else "SINISTRA"
        tc = "d"       if direction == 'right' else "a"
        ic = "a"       if direction == 'right' else "d"

        _wait_enter(f"CURVA 90° {DT}")

        # ── 0. centra sull'incrocio ───────────────────────────────────
        _log(f"[CURVA] 0: avanzo {CURVE_PRE_CM}cm")
        ok, ack = self.client.send_and_wait_ok(f"w{CURVE_PRE_CM:03d},")
        if ack == '3': self.state = STATO_STANZA; return

        # ── 1. prima rotazione 45° ────────────────────────────────────
        _log(f"[CURVA] 1: giro {CURVE_FIRST_ANGLE}° {DT.lower()}")
        self.client.send_and_wait_ok(f"{tc}{CURVE_FIRST_ANGLE:03d},")
        sleep(0.15)

        # ── 2. foto + ricerca linea ───────────────────────────────────
        _, road_m, grid_m = _capture(n_skip=1)
        bot_m = tuple(grid_m[0])
        _log(f"[CURVA] 2: foto dopo {CURVE_FIRST_ANGLE}° → bot={''.join(str(x) for x in bot_m)}")

        if not _line_visible(grid_m):
            _log("[CURVA] 2: linea non trovata, avvio ricerca a passi di "
                 f"{CURVE_SEARCH_STEP_DEG}° (max {CURVE_SEARCH_MAX_DEG}°)")
            turned = 0
            while turned < CURVE_SEARCH_MAX_DEG:
                self.client.send_and_wait_ok(
                    f"{tc}{CURVE_SEARCH_STEP_DEG:03d},")
                sleep(0.10)
                turned += CURVE_SEARCH_STEP_DEG
                _, road_m, grid_m = _capture(n_skip=1)
                bot_m = tuple(grid_m[0])
                _log(f"[CURVA]   +{turned}° → bot={''.join(str(x) for x in bot_m)}")
                if _line_visible(grid_m):
                    _log(f"[CURVA]   linea trovata dopo +{turned}° extra")
                    break
            else:
                _log("[CURVA]   ATTENZIONE: linea non trovata dopo "
                     f"{CURVE_SEARCH_MAX_DEG}° di ricerca")

        # ── 3. correzione fine ────────────────────────────────────────
        bot_f = tuple(grid_m[0])
        _log(f"[CURVA] 3: correzione fine → bot={''.join(str(x) for x in bot_f)}")

        if bot_f[1]:
            _log("[CURVA] ✓ Linea centrata")
        elif bot_f[0] and not bot_f[2]:
            # linea a sx → curva dx: troppo girato | curva sx: poco girato
            cmd  = ic if direction == 'right' else tc
            note = "troppo" if direction == 'right' else "poco"
            _log(f"[CURVA]   correzione {FINE_CORRECTION_DEG}° ({note})")
            self.client.send_and_wait_ok(f"{cmd}{FINE_CORRECTION_DEG:03d},")
        elif bot_f[2] and not bot_f[0]:
            # linea a dx → curva dx: poco girato | curva sx: troppo girato
            cmd  = tc if direction == 'right' else ic
            note = "poco" if direction == 'right' else "troppo"
            _log(f"[CURVA]   correzione {FINE_CORRECTION_DEG}° ({note})")
            self.client.send_and_wait_ok(f"{cmd}{FINE_CORRECTION_DEG:03d},")
        else:
            _log("[CURVA]   nessuna linea, avanzo per cercarla")
            self.client.send_and_wait_ok("e")
            self.client.send_and_wait_ok("e")

        # ── 4. riaggancia la nuova linea ──────────────────────────────
        if CURVE_POST_CM > 0:
            _log(f"[CURVA] 4: avanzo {CURVE_POST_CM}cm")
            ok, ack = self.client.send_and_wait_ok(f"w{CURVE_POST_CM:03d},")
            if ack == '3': self.state = STATO_STANZA; return

        _log(f"[CURVA] ✓ Curva {DT} completata")
        self.green_cooldown = GREEN_COOLDOWN_STEPS
        self.green_side     = None
        self.green_frames   = 0

    # ─────────────────── VERDE ───────────────────────────────────────
    def _check_green(self, img_bgr, road_ng) -> str | None:
        side = detect_green_in_frame(img_bgr, road_ng)
        if side is not None:
            if self.green_side != side:
                self.green_side, self.green_frames = side, 1
            else:
                self.green_frames += 1
            if self.green_frames >= GREEN_CONFIRM_FRAMES:
                a = self.green_side
                self.green_side, self.green_frames = None, 0
                return a
        else:
            if self.green_frames > 0: self.green_frames -= 1
            if self.green_frames == 0: self.green_side = None
        return None

    def _do_green(self, side: str):
        desc = {'left':'SINISTRA 90°', 'right':'DESTRA 90°',
                'both':'INVERSIONE 180°'}.get(side, side)
        _wait_enter(f"MARCATORE VERDE — {desc}")

        _log(f"[VERDE] Avanzo {GREEN_PRE_CM}cm")
        ok, ack = self.client.send_and_wait_ok(f"w{GREEN_PRE_CM:03d},")
        if ack == '3': self.state = STATO_STANZA; return

        if side == 'left':
            _log("[VERDE] Giro 90° sx"); self.client.send_and_wait_ok("a090,")
        elif side == 'right':
            _log("[VERDE] Giro 90° dx"); self.client.send_and_wait_ok("d090,")
        elif side == 'both':
            _log("[VERDE] Inversione 180°"); self.client.send_and_wait_ok("d180,")

        if GREEN_POST_CM > 0:
            _log(f"[VERDE] Avanzo {GREEN_POST_CM}cm")
            ok, ack = self.client.send_and_wait_ok(f"w{GREEN_POST_CM:03d},")
            if ack == '3': self.state = STATO_STANZA; return

        _log(f"[VERDE] ✓ {desc} completata")
        self.green_cooldown = GREEN_COOLDOWN_STEPS
        self.green_side, self.green_frames = None, 0

    # ─────────────────── STATI SECONDARI ─────────────────────────────
    def _stanza(self) -> bool:
        self.client.send_and_wait_ok("p")
        _log("ZONA EVACUAZIONE — in attesa...")
        sleep(0.2)
        if self.client.read_async() == '4':
            _log("Torno a STATO_LINEA")
            self.state = STATO_LINEA
        return True

    def _ostacolo(self) -> bool:
        _wait_enter("OSTACOLO — aggiramento sinistro")
        for cmd, desc in [("a045,","sx 45°"),("w010,","avanti 10"),
                          ("d045,","dx 45°"),("w015,","avanti 15"),
                          ("d045,","dx 45°"),("w010,","avanti 10"),
                          ("a045,","sx 45°")]:
            _log(f"[OSTACOLO] {desc}")
            ok, ack = self.client.send_and_wait_ok(cmd)
            if ack == '3': self.state = STATO_STANZA; return True
        self.state = STATO_LINEA
        return True

    def _stop(self) -> bool:
        self.client.send_and_wait_ok("p")
        sleep(0.1)
        return True


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print()
    print("═" * 54)
    print("  Robot Line Follower v4 — RoboCup Rescue Line 2026")
    print("═" * 54)
    print(f"  Porta              : {PORTA}")
    print(f"  GRID_BLACK_THR     : {GRID_BLACK_THR}")
    print(f"  LINE_KP            : {LINE_KP}")
    print(f"  REQUIRE_ENTER      : {REQUIRE_ENTER}")
    print(f"  Curva              : {CURVE_FIRST_ANGLE}° + ricerca {CURVE_SEARCH_STEP_DEG}°/passo (max {CURVE_SEARCH_MAX_DEG}°)")
    print()
    print("  INVIO = conferma azioni  |  Q/ESC nella finestra = esci")
    print()

    cfg = SerialConfig(port=PORTA, baud=115200, ack_timeout_s=3.0, add_newline=True)
    client = RobotSerialClient(cfg)

    try:
        client.open()
    except Exception as e:
        print(f"  [ERRORE] Porta {PORTA}: {e}")
        print("  Controlla config.py → PORTA")
        return

    print("  Attendo Arduino pronto (segnale '4')...")
    t0 = time.time()
    while time.time() - t0 < 6.0:
        if client.read_async() == '4':
            print("  Arduino pronto!")
            break
        time.sleep(0.05)
    else:
        print("  Timeout, procedo comunque...")

    print()
    print("  ▶  AVVIO")
    print()

    ctrl = RobotController(client)
    try:
        while ctrl.step():
            pass
    except KeyboardInterrupt:
        print("\n  Ctrl+C — arresto.")
    finally:
        try: client.send_and_wait_ok("p")
        except: pass
        client.close()
        cv2.destroyAllWindows()
        print("  Robot fermo. Arrivederci!")


if __name__ == "__main__":
    main()
