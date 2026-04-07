# robot_serial_client.py
import time
from dataclasses import dataclass
import serial  # pip install pyserial


@dataclass
class SerialConfig:
    port:          str
    baud:          int   = 115200
    ack_timeout_s: float = 5.0    # timeout per ACK da Arduino
    open_delay_s:  float = 2.0    # pausa dopo apertura (Arduino resetta)
    read_sleep_s:  float = 0.005  # sleep nel loop di lettura
    add_newline:   bool  = True   # aggiunge \n dopo ogni comando


class RobotSerialClient:
    def __init__(self, cfg: SerialConfig):
        self.cfg = cfg
        self.ser: serial.Serial | None = None

    def open(self) -> None:
        self.ser = serial.Serial(self.cfg.port, baudrate=self.cfg.baud, timeout=0)
        time.sleep(self.cfg.open_delay_s)
        self.ser.reset_input_buffer()
        print(f"[SERIAL] Porta aperta: {self.cfg.port} @ {self.cfg.baud} baud")

    def close(self) -> None:
        if self.ser is not None:
            self.ser.close()
            self.ser = None

    def _read_ack_line(self) -> str | None:
        """
        Attende un carattere ACK da Arduino.

        Arduino manda:
          '1' → comando completato OK
          '2' → ostacolo rilevato (TOF)
          '3' → stagnola rilevata (A8)
          '4' → Arduino pronto (startup)

        FIX rispetto alla versione originale:
          La versione originale aveva `while 1: ...` senza MAI uscire
          se Arduino non rispondeva → il programma si bloccava INFINITAMENTE.
          Ora rispetta ack_timeout_s e ritorna None in caso di timeout.
        """
        assert self.ser is not None
        deadline = time.time() + self.cfg.ack_timeout_s

        while time.time() < deadline:
            if self.ser.in_waiting:
                c = self.ser.read(1).decode("utf-8", errors="ignore")
                if c in ("0", "1", "2", "3", "4"):
                    return c
            time.sleep(self.cfg.read_sleep_s)

        print(f"[SERIAL TIMEOUT] Nessun ACK in {self.cfg.ack_timeout_s}s")
        return None

    def read_async(self) -> str | None:
        """
        Legge un carattere dalla seriale SENZA bloccare.
        Usato per ricevere messaggi asincroni da Arduino (es. '3' = stagnola).
        Ritorna il carattere se disponibile, None altrimenti.
        """
        if self.ser is None or not self.ser.in_waiting:
            return None
        c = self.ser.read(1).decode("utf-8", errors="ignore")
        if c in ("0", "1", "2", "3", "4"):
            return c
        return None

    def send_and_wait_ok(self, cmd: str) -> tuple[bool, str | None]:
        """
        Invia un comando e attende ACK.
        Ritorna (True, ack) se ACK == '1', (False, ack) altrimenti.
        """
        assert self.ser is not None
        payload = cmd + ("\n" if self.cfg.add_newline else "")
        self.ser.write(payload.encode("utf-8"))
        self.ser.flush()

        ack = self._read_ack_line()
        if ack is None:
            return False, None
        return ack == "1", ack

    def send_and_read_int(self, cmd: str) -> tuple[bool, int]:
        """
        Invia un comando e legge un intero di risposta (es. distanza ultrasuoni).
        """
        assert self.ser is not None
        payload = cmd + ("\n" if self.cfg.add_newline else "")
        self.ser.write(payload.encode("utf-8"))
        self.ser.flush()

        buffer   = ""
        deadline = time.time() + self.cfg.ack_timeout_s

        while time.time() < deadline:
            if self.ser.in_waiting:
                c = self.ser.read(1).decode("utf-8", errors="ignore")
                if c in "0123456789-\r\n":
                    if c == "\n":
                        value_str = buffer.strip()
                        buffer    = ""
                        if value_str == "-1":
                            return False, -1
                        if value_str and (value_str.isdigit() or
                           (value_str.startswith("-") and value_str[1:].isdigit())):
                            return True, int(value_str)
                    else:
                        buffer += c
            time.sleep(self.cfg.read_sleep_s)

        return False, -1

    def send_blocks(self, blocks: list[str]) -> tuple[bool, str | None, str | None]:
        """Invia una sequenza di comandi, si ferma al primo errore."""
        assert self.ser is not None
        self.ser.reset_input_buffer()
        for cmd in blocks:
            ok, ack = self.send_and_wait_ok(cmd)
            if not ok:
                return False, cmd, ack
        return True, None, None
