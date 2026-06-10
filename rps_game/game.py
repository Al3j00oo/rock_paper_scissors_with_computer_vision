#!/usr/bin/env python3
import cv2
import numpy as np
import random
import time
import math
import os
import sys
from collections import deque
from pathlib import Path

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics no instalado. Modo DEMO activo.")

# ── Dimensions ────────────────────────────────────────────────────────────────
W, H = 1280, 720
FPS  = 60

CLASSES = {0: "papel", 1: "piedra", 2: "tijera"}
NAMES   = {"papel": "PAPEL", "piedra": "PIEDRA", "tijera": "TIJERA"}
WINS    = {"papel": "piedra", "piedra": "tijera", "tijera": "papel"}

# Palette (BGR)
C_BG     = (20,  10,  10)
C_DARK   = (30,  20,  40)
C_PANEL  = (18,  18,  35)
C_ACCENT = (180, 255, 0)
C_PLAYER = (255, 220, 0)
C_AI     = (120, 60,  255)
C_WIN    = (120, 255, 50)
C_LOSE   = (60,  60,  255)
C_DRAW   = (0,   200, 255)
C_WHITE  = (255, 255, 255)
C_GRAY   = (140, 120, 120)

BASE_DIR   = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best.pt"
IMG_PATHS  = {
    "piedra": BASE_DIR / "piedra.png",
    "papel":  BASE_DIR / "papel.png",
    "tijera": BASE_DIR / "tijera.png",
}
DERROTA_PATH = BASE_DIR / "derrota.png"


# ── Asset loader ──────────────────────────────────────────────────────────────
def load_image(path, size=None):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img


def overlay_image(bg, fg, x, y, alpha=1.0):
    """Paste fg onto bg at (x,y). Handles RGBA or RGB."""
    if fg is None:
        return
    fh, fw = fg.shape[:2]
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + fw, bg.shape[1]), min(y + fh, bg.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    bx1, by1 = x1 - x, y1 - y
    bx2, by2 = bx1 + (x2 - x1), by1 + (y2 - y1)

    fg_crop = fg[by1:by2, bx1:bx2]
    bg_crop = bg[y1:y2, x1:x2]

    if fg.shape[2] == 4:
        a = fg_crop[:, :, 3:4].astype(np.float32) / 255.0 * alpha
        fg_rgb = fg_crop[:, :, :3].astype(np.float32)
        bg_rgb = bg_crop.astype(np.float32)
        blended = fg_rgb * a + bg_rgb * (1 - a)
        bg[y1:y2, x1:x2] = blended.astype(np.uint8)
    else:
        if alpha < 1.0:
            cv2.addWeighted(fg_crop, alpha, bg_crop, 1 - alpha, 0, bg[y1:y2, x1:x2])
        else:
            bg[y1:y2, x1:x2] = fg_crop


# ── Particle ──────────────────────────────────────────────────────────────────
class Particle:
    def __init__(self, x, y, color):
        self.x     = float(x)
        self.y     = float(y)
        self.vx    = random.uniform(-5, 5)
        self.vy    = random.uniform(-9, -1)
        self.life  = 1.0
        self.decay = random.uniform(0.018, 0.045)
        self.size  = random.randint(3, 9)
        self.color = color

    def update(self):
        self.x   += self.vx
        self.y   += self.vy
        self.vy  += 0.22
        self.life -= self.decay
        return self.life > 0

    def draw(self, frame):
        a = self.life
        c = tuple(int(v * a) for v in self.color)
        cv2.circle(frame, (int(self.x), int(self.y)), self.size, c, -1)


class FloatText:
    def __init__(self, x, y, text, color):
        self.x, self.y = float(x), float(y)
        self.text  = text
        self.color = color
        self.life  = 1.0

    def update(self):
        self.y    -= 2.2
        self.life -= 0.016
        return self.life > 0

    def draw(self, frame):
        a = self.life
        c = tuple(int(v * a) for v in self.color)
        scale = 1.1 + (1 - self.life) * 0.4
        cv2.putText(frame, self.text, (int(self.x), int(self.y)),
                    cv2.FONT_HERSHEY_DUPLEX, scale, c, 2, cv2.LINE_AA)


# ── Draw utils ────────────────────────────────────────────────────────────────
def put_center(img, text, cx, cy, scale=1.0, color=C_WHITE, thick=2):
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.putText(img, text, (cx - tw//2, cy + th//2), font, scale, color, thick, cv2.LINE_AA)


def glow_text(img, text, x, y, color, scale=1.2, thick=2):
    glow = tuple(min(v + 70, 255) for v in color)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if abs(dx) + abs(dy) <= 3:
                cv2.putText(img, text, (x+dx, y+dy), cv2.FONT_HERSHEY_DUPLEX,
                            scale, glow, thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                scale, color, thick, cv2.LINE_AA)


def draw_rrect(img, pt1, pt2, color, r=14, alpha=1.0):
    ov = img.copy()
    x1, y1, x2, y2 = pt1[0], pt1[1], pt2[0], pt2[1]
    cv2.rectangle(ov, (x1+r, y1), (x2-r, y2), color, -1)
    cv2.rectangle(ov, (x1, y1+r), (x2, y2-r), color, -1)
    for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.circle(ov, (cx, cy), r, color, -1)
    cv2.addWeighted(ov, alpha, img, 1-alpha, 0, img)


def corner_accents(img, x1, y1, x2, y2, color, size=22, thick=3):
    for (ex, ey), (dx, dy) in [
        ((x1,y1),(1,1)),((x2,y1),(-1,1)),
        ((x1,y2),(1,-1)),((x2,y2),(-1,-1))
    ]:
        cv2.line(img, (ex, ey), (ex+dx*size, ey), color, thick)
        cv2.line(img, (ex, ey), (ex, ey+dy*size), color, thick)


def progress_bar(img, x, y, w, h, val, maxv, color):
    cv2.rectangle(img, (x, y), (x+w, y+h), (30,20,40), -1)
    fill = int(w * min(val/max(maxv,1), 1.0))
    if fill > 0:
        cv2.rectangle(img, (x, y), (x+fill, y+h), color, -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (80,80,100), 1)


def scanlines(img, intensity=0.04):
    sl = np.zeros_like(img)
    sl[::2] = int(intensity * 255)
    cv2.subtract(img, sl.astype(np.uint8), img)


# ── States ────────────────────────────────────────────────────────────────────
class S:
    IDLE     = "IDLE"
    COUNTDOWN= "COUNTDOWN"
    REVEAL   = "REVEAL"
    GAMEOVER = "GAMEOVER"


# ── Game ──────────────────────────────────────────────────────────────────────
class Game:
    def __init__(self):
        self.cap   = self._open_cam()
        self.model = self._load_model()
        self.assets = self._load_assets()
        self.state = S.IDLE

        self.p_score  = 0
        self.ai_score = 0
        self.round    = 0
        self.max_r    = 5
        self.streak   = 0
        self.best_str = 0

        self.cd_start   = 0
        self.cd_secs    = 3
        self.p_choice   = None
        self.ai_choice  = None
        self.result     = None
        self.res_timer  = 0
        self.res_dur    = 2.5

        self.det_hist  = deque(maxlen=8)
        self.conf_hist = deque(maxlen=8)
        self.cur_det   = None
        self.cur_conf  = 0.0

        self.particles  = []
        self.floats     = []
        self.frame_n    = 0
        self.flash      = 0.0

    def _open_cam(self):
        for i in range(3):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 60)
                print(f"Camera {i} opened")
                return cap
        return None

    def _load_model(self):
        if not YOLO_AVAILABLE or not MODEL_PATH.exists():
            return None
        try:
            m = YOLO(str(MODEL_PATH))
            print("Model loaded")
            return m
        except Exception as e:
            print(f"Model error: {e}")
            return None

    def _load_assets(self):
        a = {}
        for key, path in IMG_PATHS.items():
            img = load_image(path, (300, 300))
            a[key] = img
            print(f"Asset {key}: {'ok' if img is not None else 'MISSING'}")
        a["derrota"] = load_image(DERROTA_PATH, (700, 700))
        print(f"Asset derrota: {'ok' if a['derrota'] is not None else 'MISSING'}")
        return a

    def _detect(self, frame):
        if self.model:
            res = self.model(frame, verbose=False, conf=0.4)
            if res and len(res[0].boxes):
                b = res[0].boxes
                best = int(b.cls[b.conf.argmax()].item())
                conf = float(b.conf.max().item())
                return CLASSES[best], conf
            return None, 0.0
        return random.choice(list(CLASSES.values())), random.uniform(0.6, 0.99)

    def _smooth(self, raw, conf):
        if raw is None:
            return None, 0.0
        self.det_hist.append(raw)
        self.conf_hist.append(conf)
        from collections import Counter
        best = Counter(self.det_hist).most_common(1)[0][0]
        return best, float(np.mean(list(self.conf_hist)))

    def _judge(self, p, ai):
        if p == ai: return "draw"
        if WINS[p] == ai: return "win"
        return "lose"

    def _particles(self, result):
        cx, cy = W//2, H//2
        cols = {
            "win":  [(50,255,120),(100,255,200),(200,255,100)],
            "lose": [(60,60,255),(80,100,255),(60,60,200)],
            "draw": [(0,200,255),(0,180,220),(50,230,255)],
        }[result]
        for _ in range(130):
            p = Particle(cx + random.randint(-220,220),
                         cy + random.randint(-100,100),
                         random.choice(cols))
            self.particles.append(p)

    def _float(self, text, x, y, color):
        self.floats.append(FloatText(x, y, text, color))

    # ── Draw ──────────────────────────────────────────────────────────────────

    def _bg(self, frame):
        frame[:] = np.array(C_BG, dtype=np.uint8)
        t = self.frame_n * 0.3
        sp = 60
        off = int(t % sp)
        grid_c = (35, 20, 50)
        for x in range(-sp+off, W+sp, sp):
            cv2.line(frame, (x,0), (x,H), grid_c, 1)
        for y in range(-sp+off, H+sp, sp):
            cv2.line(frame, (0,y), (W,y), grid_c, 1)

    def _hud(self, frame):
        bar_h = 70
        ov = frame.copy()
        cv2.rectangle(ov, (0,0), (W, bar_h), (10,5,20), -1)
        cv2.addWeighted(ov, 0.85, frame, 0.15, 0, frame)
        cv2.line(frame, (0,bar_h), (W,bar_h), C_ACCENT, 1)

        glow_text(frame, "MANO A MANO", W//2-150, 47, C_ACCENT, scale=1.4, thick=2)

        rd = f"RONDA {min(self.round+1, self.max_r)}/{self.max_r}"
        put_center(frame, rd, W//2, 20, scale=0.55, color=C_GRAY)

        # Player score
        draw_rrect(frame, (20,80), (280,180), C_DARK, alpha=0.9)
        cv2.putText(frame, "TU", (30,110), cv2.FONT_HERSHEY_DUPLEX, 0.7, C_PLAYER, 1, cv2.LINE_AA)
        glow_text(frame, str(self.p_score), 30, 168, C_PLAYER, scale=2.3, thick=3)

        # AI score
        draw_rrect(frame, (W-280,80), (W-20,180), C_DARK, alpha=0.9)
        cv2.putText(frame, "IA", (W-70,110), cv2.FONT_HERSHEY_DUPLEX, 0.7, C_AI, 1, cv2.LINE_AA)
        ait = str(self.ai_score)
        tw, _ = cv2.getTextSize(ait, cv2.FONT_HERSHEY_DUPLEX, 2.3, 3)
        glow_text(frame, ait, W-40-tw[0], 168, C_AI, scale=2.3, thick=3)

        # VS
        draw_rrect(frame, (W//2-35,88), (W//2+35,172), (60,10,80), r=20, alpha=0.95)
        glow_text(frame, "VS", W//2-22, 152, (200,100,255), scale=1.5, thick=2)

        if self.streak > 1:
            put_center(frame, f"x{self.streak} STREAK", W//2, bar_h+28,
                       scale=0.75, color=C_DRAW)

        # Bottom bar
        cv2.rectangle(frame, (0,H-45), (W,H), (10,5,20), -1)
        cv2.line(frame, (0,H-45), (W,H-45), C_ACCENT, 1)
        put_center(frame, "ESPACIO: Iniciar   |   Q: Salir   |   R: Reiniciar",
                   W//2, H-22, scale=0.55, color=C_GRAY)

    def _cam_zone(self, cam, frame):
        zx, zy, zw, zh = 20, 200, 580, 435
        cam_r = cv2.resize(cam, (zw, zh))
        cam_r = cv2.flip(cam_r, 1)
        frame[zy:zy+zh, zx:zx+zw] = cam_r
        cv2.rectangle(frame, (zx-2,zy-2), (zx+zw+2,zy+zh+2), C_PLAYER, 2)
        corner_accents(frame, zx, zy, zx+zw, zy+zh, C_ACCENT)
        cv2.putText(frame, "TU CAMARA", (zx+4, zy-8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, C_PLAYER, 1, cv2.LINE_AA)
        return zx, zy, zw, zh

    def _det_indicator(self, frame, det, conf, cx, cy):
        if det is None:
            put_center(frame, "Sin gesto detectado", cx, cy, scale=0.6, color=C_GRAY)
            return
        col = C_WIN if conf > 0.75 else C_DRAW if conf > 0.5 else C_LOSE
        name = NAMES.get(det, det.upper())
        cv2.putText(frame, name, (cx-120, cy-5), cv2.FONT_HERSHEY_DUPLEX, 0.9, col, 2, cv2.LINE_AA)
        progress_bar(frame, cx-120, cy+8, 200, 10, conf, 1.0, col)
        cv2.putText(frame, f"{int(conf*100)}%", (cx+90, cy-2),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, col, 1, cv2.LINE_AA)

    def _ai_panel(self, frame):
        px, py, pw, ph = 680, 200, 580, 435
        draw_rrect(frame, (px,py), (px+pw,py+ph), C_DARK, r=16, alpha=0.85)
        cv2.rectangle(frame, (px,py), (px+pw,py+ph), C_AI, 2)
        corner_accents(frame, px, py, px+pw, py+ph, C_ACCENT)
        cv2.putText(frame, "INTELIGENCIA ARTIFICIAL", (px+10, py-8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, C_AI, 1, cv2.LINE_AA)

        cx, cy = px + pw//2, py + ph//2

        if self.state == S.IDLE:
            glow_text(frame, "?", cx-18, cy+30, C_AI, scale=3.5, thick=4)
            put_center(frame, "Esperando...", cx, cy+80, scale=0.7, color=C_GRAY)

        elif self.state == S.COUNTDOWN:
            t  = time.time()
            sc = 2.5 + 0.5 * math.sin(t * 6)
            glow_text(frame, "?", cx-25, cy+30, C_AI, scale=sc, thick=4)
            put_center(frame, "Calculando...", cx, cy+90, scale=0.8, color=C_AI)

        elif self.state in (S.REVEAL, S.GAMEOVER):
            if self.ai_choice:
                img = self.assets.get(self.ai_choice)
                if img is not None:
                    ih, iw = img.shape[:2]
                    overlay_image(frame, img, cx - iw//2, cy - ih//2 - 20)
                else:
                    glow_text(frame, NAMES[self.ai_choice],
                              cx-60, cy+10, C_AI, scale=1.5, thick=3)
                name = NAMES.get(self.ai_choice, self.ai_choice.upper())
                glow_text(frame, name, cx - len(name)*14//2, cy+170, C_AI, scale=1.1, thick=2)

    def _countdown(self, frame):
        elapsed   = time.time() - self.cd_start
        remaining = self.cd_secs - elapsed
        if remaining < 0:
            return
        num  = int(remaining) + 1
        frac = remaining - int(remaining)
        sc   = 2.0 + (1-frac) * 2.0
        ring_r = int(120 + (1-frac)*80)
        cv2.circle(frame, (W//2, H//2), ring_r, C_ACCENT, max(2, int(8*frac)), cv2.LINE_AA)
        text  = str(num) if num > 0 else "YA!"
        color = C_WIN if num <= 1 else C_DRAW if num == 2 else C_WHITE
        
        # CAMBIO AQUÍ: (tw, th) guardará el ancho y alto. '_' ignora el baseline.
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, sc, 4)
        
        # CAMBIO AQUÍ: Ahora tw y th son enteros directos, ya no usas [0]
        glow_text(frame, text, W//2 - tw//2, H//2 + th//2, color, scale=sc, thick=4)

    def _result_overlay(self, frame):
        if self.state != S.REVEAL or self.result is None:
            return

        # Show player's chosen image on the left panel area
        if self.p_choice:
            img = self.assets.get(self.p_choice)
            if img is not None:
                ih, iw = img.shape[:2]
                ox = 20 + 580//2 - iw//2
                oy = 200 + 435//2 - ih//2 - 20
                overlay_image(frame, img, ox, oy)
                name = NAMES.get(self.p_choice, self.p_choice.upper())
                glow_text(frame, name, ox + iw//2 - len(name)*14//2,
                          oy + ih + 20, C_PLAYER, scale=1.1, thick=2)

        col  = C_WIN if self.result=="win" else C_LOSE if self.result=="lose" else C_DRAW
        text = {"win":"GANASTE!", "lose":"PERDISTE!", "draw":"EMPATE!"}[self.result]

        elapsed = time.time() - self.res_timer
        frac    = min(elapsed / 0.4, 1.0)
        sc      = 1.5 * frac

        ov = frame.copy()
        cv2.rectangle(ov, (0, H//2-65), (W, H//2+65), col, -1)
        cv2.addWeighted(ov, 0.15, frame, 0.85, 0, frame)

        tw, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, sc, 3)
        glow_text(frame, text, W//2 - tw[0]//2, H//2+18, col, scale=sc, thick=3)

    def _gameover(self, frame):
        ov = frame.copy()
        cv2.rectangle(ov, (0,0), (W,H), (5,5,15), -1)
        cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)

        if self.p_score > self.ai_score:
            msg   = "VICTORIA!"
            color = C_WIN
            sub   = "DOMINASTE A LA IA"
        elif self.ai_score > self.p_score:
            # Show derrota image fullscreen-ish
            derrota = self.assets.get("derrota")
            if derrota is not None:
                dh, dw = derrota.shape[:2]
                overlay_image(frame, derrota, W//2 - dw//2, H//2 - dh//2, alpha=0.92)
            msg   = "DERROTA"
            color = C_LOSE
            sub   = "LA IA TE VENCIO"
        else:
            msg   = "EMPATE EPICO"
            color = C_DRAW
            sub   = "NADIE PUDO GANAR"

        # Score box at bottom
        draw_rrect(frame, (W//2-200, H-140), (W//2+200, H-50), (10,5,25), r=14, alpha=0.9)
        score = f"{self.p_score}  -  {self.ai_score}"
        glow_text(frame, score, W//2 - 80, H-75, C_WHITE, scale=2.0, thick=3)
        put_center(frame, "TU     IA", W//2, H-55, scale=0.6, color=C_GRAY)
        put_center(frame, "R: reiniciar   |   Q: salir", W//2, H-22,
                   scale=0.6, color=C_GRAY)

    def _idle_prompt(self, frame):
        if self.state != S.IDLE:
            return
        t = time.time()
        pulse = 0.85 + 0.15 * math.sin(t * 3)
        col   = tuple(int(c * pulse) for c in C_ACCENT)
        put_center(frame, "Pon tu mano frente a la camara", W//2, H//2+30,
                   scale=0.8, color=C_GRAY)
        put_center(frame, "y presiona  ESPACIO  para jugar", W//2, H//2+65,
                   scale=0.9, color=col)

    # ── State transitions ─────────────────────────────────────────────────────

    def start_round(self):
        if self.state == S.GAMEOVER:
            return
        self.ai_choice = random.choice(list(CLASSES.values()))  # IA elige ANTES
        self.state     = S.COUNTDOWN
        self.cd_start  = time.time()
        self.p_choice  = None
        self.result    = None
        self.det_hist.clear()
        self.conf_hist.clear()

    def _reveal(self):
        player = self.cur_det or random.choice(list(CLASSES.values()))
        self.p_choice = player
        self.result   = self._judge(player, self.ai_choice)
        self.res_timer= time.time()
        self.round   += 1

        if self.result == "win":
            self.p_score += 1
            self.streak  += 1
            self.best_str = max(self.best_str, self.streak)
            self._float("+1  WIN", W//4, H//2, C_WIN)
        elif self.result == "lose":
            self.ai_score += 1
            self.streak    = 0
            self._float("+1  IA", 3*W//4, H//2, C_LOSE)
        else:
            self.streak = 0
            self._float("EMPATE", W//2-60, H//2-60, C_DRAW)

        self._particles(self.result)
        self.flash = 0.6
        self.state = S.REVEAL

    def reset(self):
        self.p_score = self.ai_score = self.round = self.streak = 0
        self.state   = S.IDLE
        self.particles.clear()
        self.floats.clear()

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self):
        cv2.namedWindow("MANO A MANO", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("MANO A MANO", W, H)
        prev = time.time()

        while True:
            now = time.time()
            self.frame_n += 1

            if self.cap and self.cap.isOpened():
                ret, cam = self.cap.read()
                if not ret:
                    cam = np.zeros((480,640,3), dtype=np.uint8)
            else:
                cam = np.zeros((480,640,3), dtype=np.uint8)
                cv2.putText(cam, "Sin camara", (120,240),
                            cv2.FONT_HERSHEY_DUPLEX, 1, (100,100,100), 2)

            raw, conf = self._detect(cam)
            self.cur_det, self.cur_conf = self._smooth(raw, conf)

            if self.state == S.COUNTDOWN:
                if now - self.cd_start >= self.cd_secs:
                    self._reveal()
            elif self.state == S.REVEAL:
                if now - self.res_timer > self.res_dur:
                    self.state = S.GAMEOVER if self.round >= self.max_r else S.IDLE

            # Build frame
            frame = np.zeros((H,W,3), dtype=np.uint8)
            self._bg(frame)
            zx, zy, zw, zh = self._cam_zone(cam, frame)
            self._hud(frame)
            self._ai_panel(frame)
            self._det_indicator(frame, self.cur_det, self.cur_conf,
                                cx=zx+zw//2, cy=zy+zh+28)
            self._idle_prompt(frame)
            if self.state == S.COUNTDOWN:
                self._countdown(frame)
            self._result_overlay(frame)
            if self.state == S.GAMEOVER:
                self._gameover(frame)

            # Flash
            if self.flash > 0:
                ov = np.ones_like(frame) * 255
                cv2.addWeighted(ov, self.flash*0.3, frame, 1.0, 0, frame)
                self.flash = max(0, self.flash - 0.06)

            # FX
            self.particles = [p for p in self.particles if p.update()]
            for p in self.particles:
                p.draw(frame)
            self.floats = [f for f in self.floats if f.update()]
            for f in self.floats:
                f.draw(frame)

            scanlines(frame, 0.04)
            cv2.imshow("MANO A MANO", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord(' '):
                if self.state == S.IDLE:
                    self.start_round()
            elif key in (ord('r'), ord('R')):
                self.reset()

            wait = max(1/FPS - (time.time()-prev), 0)
            if wait > 0:
                time.sleep(wait)
            prev = time.time()

        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Hasta la proxima!")


if __name__ == "__main__":
    Game().run()
