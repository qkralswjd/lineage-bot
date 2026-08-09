"""
collect_data_gui.py - 화면 녹화 데이터 수집기 (GUI 버전)
==========================================================
tkinter GUI로 캡처 영역 설정 + 실시간 미리보기 + 수집 제어
"""

import cv2
import numpy as np
import time
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

try:
    from pynput import mouse as pmouse, keyboard as pkeyboard
    PYNPUT_OK = True
except ImportError:
    PYNPUT_OK = False

try:
    import mss
    MSS_OK = True
except ImportError:
    MSS_OK = False

try:
    from PIL import Image, ImageTk
    PIL_OK = True
except ImportError:
    PIL_OK = False

# ══════════════════════════════════════════════════════
#  기본 설정값
# ══════════════════════════════════════════════════════

TRAIN_WIDTH  = 480
TRAIN_HEIGHT = 270
SAVE_DIR     = Path("datasets/capture")
CHUNK_SIZE   = 500
FPS_TARGET   = 8
NON_CLICK_SAVE_RATIO = 0.20

BAR1_DEFAULT = {"x": 62,  "y": 680, "w": 170, "h": 12}
BAR2_DEFAULT = {"x": 248, "y": 680, "w": 170, "h": 12}


# ══════════════════════════════════════════════════════
#  입력 상태 (기존 collect_data.py 와 동일)
# ══════════════════════════════════════════════════════

class InputState:
    UI_TOGGLE_KEYS = {"I": "창1", "K": "창2", "C": "창3", "P": "창4", "M": "창5"}
    UI_ONESHOT_KEYS = {"ESC": "ESC"}

    def __init__(self, screen_x, screen_y):
        self._lock        = threading.Lock()
        self._screen_x    = screen_x
        self._screen_y    = screen_y
        self.mouse_x      = 0
        self.mouse_y      = 0
        self.just_clicked = False
        self.manual_pause = False
        self.ui_pause     = False
        self.quit_flag    = False
        self._ui_open     = set()
        self._listeners   = []

    def _on_key(self, key):
        try:
            ch = key.char.upper() if hasattr(key, "char") and key.char else ""
        except Exception:
            ch = ""
        special = ""
        try:
            if key == pkeyboard.Key.esc:
                special = "ESC"
        except Exception:
            pass

        with self._lock:
            if ch == "Q":
                self.quit_flag = True
                return
            if ch == "T":
                self.manual_pause = not self.manual_pause
                return
            if ch in self.UI_TOGGLE_KEYS:
                if ch in self._ui_open:
                    self._ui_open.discard(ch)
                    self.ui_pause = len(self._ui_open) > 0
                else:
                    self._ui_open.add(ch)
                    self.ui_pause = True
                return
            if special in self.UI_ONESHOT_KEYS:
                if not self.ui_pause:
                    self._ui_open.add(special)
                    self.ui_pause = True

    def _on_move(self, x, y):
        with self._lock:
            self.mouse_x = int(x) - self._screen_x
            self.mouse_y = int(y) - self._screen_y

    def _on_click(self, x, y, button, pressed):
        if button == pmouse.Button.left and pressed:
            with self._lock:
                self.just_clicked = True
                self.mouse_x = int(x) - self._screen_x
                self.mouse_y = int(y) - self._screen_y

    def start(self):
        if not PYNPUT_OK:
            return
        ml = pmouse.Listener(on_move=self._on_move, on_click=self._on_click)
        kl = pkeyboard.Listener(on_press=self._on_key)
        ml.daemon = True
        kl.daemon = True
        ml.start()
        kl.start()
        self._listeners = [ml, kl]

    def stop(self):
        for l in self._listeners:
            try: l.stop()
            except Exception: pass

    def pop_click(self):
        with self._lock:
            v = self.just_clicked
            self.just_clicked = False
        return v

    def get_pos(self):
        with self._lock:
            return self.mouse_x, self.mouse_y

    @property
    def paused(self):
        with self._lock:
            return self.manual_pause or self.ui_pause

    @property
    def should_quit(self):
        with self._lock:
            return self.quit_flag


# ══════════════════════════════════════════════════════
#  GUI 앱
# ══════════════════════════════════════════════════════

class CollectGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Click AI Bot - 데이터 수집기")
        self.root.resizable(False, False)

        # 수집 상태
        self._running    = False
        self._paused     = False
        self._thread     = None
        self._state      = None
        self._sct        = None

        # 통계
        self.total_frames = 0
        self.total_clicks = 0
        self.total_skip   = 0
        self.file_idx     = 1
        self.buffer       = []

        self._build_ui()
        self._update_preview_loop()

    # ── UI 구성 ──────────────────────────────────────

    def _build_ui(self):
        PAD = {"padx": 8, "pady": 4}

        # ── 상단: 캡처 영역 설정 ────────────────────
        frm_cap = ttk.LabelFrame(self.root, text="📐 캡처 영역 설정")
        frm_cap.grid(row=0, column=0, columnspan=2, sticky="ew", **PAD)

        labels = ["X", "Y", "너비(W)", "높이(H)"]
        defaults = [0, 0, 1280, 720]
        self._cap_vars = []
        for i, (lbl, val) in enumerate(zip(labels, defaults)):
            ttk.Label(frm_cap, text=lbl).grid(row=0, column=i*2, padx=4, pady=4)
            var = tk.IntVar(value=val)
            ttk.Entry(frm_cap, textvariable=var, width=7).grid(row=0, column=i*2+1, padx=4, pady=4)
            self._cap_vars.append(var)

        ttk.Button(frm_cap, text="🖥 전체화면", command=self._set_fullscreen).grid(
            row=0, column=8, padx=8)
        ttk.Button(frm_cap, text="✅ 적용", command=self._apply_settings).grid(
            row=0, column=9, padx=4)

        # ── 상태 바 설정 ─────────────────────────────
        frm_bar = ttk.LabelFrame(self.root, text="📊 상태 바 좌표 (선택)")
        frm_bar.grid(row=1, column=0, columnspan=2, sticky="ew", **PAD)

        bar_labels = ["BAR1 X", "BAR1 Y", "BAR1 W", "BAR1 H",
                      "BAR2 X", "BAR2 Y", "BAR2 W", "BAR2 H"]
        bar_defaults = [BAR1_DEFAULT["x"], BAR1_DEFAULT["y"],
                        BAR1_DEFAULT["w"], BAR1_DEFAULT["h"],
                        BAR2_DEFAULT["x"], BAR2_DEFAULT["y"],
                        BAR2_DEFAULT["w"], BAR2_DEFAULT["h"]]
        self._bar_vars = []
        for i, (lbl, val) in enumerate(zip(bar_labels, bar_defaults)):
            row = i // 4
            col = (i % 4) * 2
            ttk.Label(frm_bar, text=lbl).grid(row=row, column=col, padx=4, pady=2)
            var = tk.IntVar(value=val)
            ttk.Entry(frm_bar, textvariable=var, width=6).grid(row=row, column=col+1, padx=2)
            self._bar_vars.append(var)

        # ── 수집 설정 ─────────────────────────────────
        frm_opt = ttk.LabelFrame(self.root, text="⚙️ 수집 설정")
        frm_opt.grid(row=2, column=0, columnspan=2, sticky="ew", **PAD)

        ttk.Label(frm_opt, text="FPS").grid(row=0, column=0, padx=6, pady=4)
        self._fps_var = tk.IntVar(value=FPS_TARGET)
        ttk.Spinbox(frm_opt, from_=1, to=30, textvariable=self._fps_var, width=5).grid(
            row=0, column=1, padx=4)

        ttk.Label(frm_opt, text="비클릭 저장%").grid(row=0, column=2, padx=6)
        self._ratio_var = tk.DoubleVar(value=NON_CLICK_SAVE_RATIO * 100)
        ttk.Spinbox(frm_opt, from_=5, to=100, increment=5,
                    textvariable=self._ratio_var, width=5).grid(row=0, column=3, padx=4)
        ttk.Label(frm_opt, text="%").grid(row=0, column=4)

        ttk.Label(frm_opt, text="청크 크기").grid(row=0, column=5, padx=6)
        self._chunk_var = tk.IntVar(value=CHUNK_SIZE)
        ttk.Spinbox(frm_opt, from_=100, to=5000, increment=100,
                    textvariable=self._chunk_var, width=6).grid(row=0, column=6, padx=4)

        # ── 미리보기 ──────────────────────────────────
        frm_prev = ttk.LabelFrame(self.root, text="🖥 화면 미리보기")
        frm_prev.grid(row=3, column=0, sticky="nsew", **PAD)

        self._preview_label = ttk.Label(frm_prev)
        self._preview_label.pack(padx=4, pady=4)

        # ── 상태 패널 ─────────────────────────────────
        frm_stat = ttk.LabelFrame(self.root, text="📈 수집 현황")
        frm_stat.grid(row=3, column=1, sticky="nsew", **PAD)

        stat_items = [
            ("저장 프레임", "total_frames"),
            ("클릭 프레임", "total_clicks"),
            ("비클릭 프레임", "non_clicks"),
            ("스킵 프레임", "total_skip"),
            ("클릭 비율", "click_ratio"),
            ("커서 위치", "cursor_pos"),
            ("BAR1", "bar1_val"),
            ("BAR2", "bar2_val"),
            ("상태", "status"),
        ]
        self._stat_labels = {}
        for i, (name, key) in enumerate(stat_items):
            ttk.Label(frm_stat, text=name + " :").grid(
                row=i, column=0, sticky="w", padx=8, pady=3)
            lbl = ttk.Label(frm_stat, text="-", width=18, anchor="w")
            lbl.grid(row=i, column=1, sticky="w", padx=4)
            self._stat_labels[key] = lbl

        # ── 컨트롤 버튼 ───────────────────────────────
        frm_btn = ttk.Frame(self.root)
        frm_btn.grid(row=4, column=0, columnspan=2, pady=8)

        self._btn_start = ttk.Button(frm_btn, text="▶  시작",
                                     command=self._start, width=14)
        self._btn_start.grid(row=0, column=0, padx=6)

        self._btn_pause = ttk.Button(frm_btn, text="⏸  일시정지",
                                     command=self._toggle_pause, width=14,
                                     state="disabled")
        self._btn_pause.grid(row=0, column=1, padx=6)

        self._btn_stop = ttk.Button(frm_btn, text="■  종료/저장",
                                    command=self._stop, width=14,
                                    state="disabled")
        self._btn_stop.grid(row=0, column=2, padx=6)

        # ── 키 안내 ───────────────────────────────────
        hint = ("키보드: T=일시정지  I/K/C/P/M=UI창 감지  ESC=일시정지  Q=종료")
        ttk.Label(self.root, text=hint, foreground="gray").grid(
            row=5, column=0, columnspan=2, pady=(0, 6))

    # ── 설정 ─────────────────────────────────────────

    def _set_fullscreen(self):
        try:
            import pyautogui
            w, h = pyautogui.size()
            self._cap_vars[0].set(0)
            self._cap_vars[1].set(0)
            self._cap_vars[2].set(w)
            self._cap_vars[3].set(h)
        except Exception:
            messagebox.showwarning("경고", "pyautogui가 없습니다.\n수동으로 입력하세요.")

    def _apply_settings(self):
        messagebox.showinfo("적용", "설정이 적용되었습니다.\n미리보기를 확인하세요.")

    def _get_region(self):
        return {
            "x":  self._cap_vars[0].get(),
            "y":  self._cap_vars[1].get(),
            "w":  self._cap_vars[2].get(),
            "h":  self._cap_vars[3].get(),
        }

    def _get_bars(self):
        v = self._bar_vars
        bar1 = {"x": v[0].get(), "y": v[1].get(), "w": v[2].get(), "h": v[3].get()}
        bar2 = {"x": v[4].get(), "y": v[5].get(), "w": v[6].get(), "h": v[7].get()}
        return bar1, bar2

    # ── 미리보기 루프 ─────────────────────────────────

    def _update_preview_loop(self):
        if not self._running:
            self._refresh_preview()
        self.root.after(300, self._update_preview_loop)

    def _refresh_preview(self):
        if not MSS_OK or not PIL_OK:
            return
        try:
            r = self._get_region()
            with mss.mss() as sct:
                region = {"left": r["x"], "top": r["y"],
                          "width": r["w"], "height": r["h"]}
                raw = np.array(sct.grab(region))
            img = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)

            # BAR1, BAR2 표시
            bar1, bar2 = self._get_bars()
            for bar, color in [(bar1, (255, 80, 80)), (bar2, (80, 80, 255))]:
                bx, by, bw, bh = bar["x"], bar["y"], bar["w"], bar["h"]
                cv2.rectangle(img, (bx, by), (bx+bw, by+bh), color, 2)

            # 미리보기 크기 축소 (최대 480px)
            h, w = img.shape[:2]
            scale = min(480 / w, 270 / h)
            pw, ph = int(w * scale), int(h * scale)
            preview = cv2.resize(img, (pw, ph))

            pil_img = Image.fromarray(preview)
            tk_img  = ImageTk.PhotoImage(pil_img)
            self._preview_label.configure(image=tk_img)
            self._preview_label.image = tk_img
        except Exception:
            pass

    # ── 수집 시작/정지/종료 ───────────────────────────

    def _start(self):
        if not PYNPUT_OK:
            messagebox.showerror("오류", "pynput이 없습니다.\npip install pynput")
            return
        if not MSS_OK:
            messagebox.showerror("오류", "mss가 없습니다.\npip install mss")
            return

        SAVE_DIR.mkdir(parents=True, exist_ok=True)

        # file_idx 계속 이어서
        self.file_idx = 1
        while (SAVE_DIR / f"data_{self.file_idx}.npy").exists():
            self.file_idx += 1

        self.total_frames = 0
        self.total_clicks = 0
        self.total_skip   = 0
        self.buffer       = []

        r = self._get_region()
        self._state = InputState(r["x"], r["y"])
        self._state.start()

        self._running = True
        self._paused  = False

        self._btn_start.configure(state="disabled")
        self._btn_pause.configure(state="normal")
        self._btn_stop.configure(state="normal")

        self._thread = threading.Thread(target=self._collect_loop, daemon=True)
        self._thread.start()

        self._stat_update_loop()

    def _toggle_pause(self):
        if not self._running:
            return
        self._paused = not self._paused
        if self._state:
            with self._state._lock:
                self._state.manual_pause = self._paused
        self._btn_pause.configure(
            text="▶  재개" if self._paused else "⏸  일시정지")

    def _stop(self):
        if self._state:
            with self._state._lock:
                self._state.quit_flag = True
        self._running = False
        self._btn_start.configure(state="normal")
        self._btn_pause.configure(state="disabled")
        self._btn_stop.configure(state="disabled")
        self._btn_pause.configure(text="⏸  일시정지")

    # ── 수집 루프 (별도 스레드) ───────────────────────

    def _collect_loop(self):
        r     = self._get_region()
        bar1, bar2 = self._get_bars()
        fps   = self._fps_var.get()
        ratio = self._ratio_var.get() / 100.0
        chunk = self._chunk_var.get()
        rng   = np.random.default_rng()

        region = {"left": r["x"], "top": r["y"],
                  "width": r["w"], "height": r["h"]}
        interval = 1.0 / max(fps, 1)

        self._bar1_val = 1.0
        self._bar2_val = 1.0
        self._cursor_pos = (0, 0)
        self._status_text = "▶ 수집 중"

        with mss.mss() as sct:
            while self._running and not self._state.should_quit:
                t0 = time.perf_counter()

                if self._state.paused:
                    self._status_text = "⏸ 일시정지"
                    time.sleep(0.1)
                    continue

                self._status_text = "▶ 수집 중"

                raw      = np.array(sct.grab(region))
                full_img = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
                train_img = cv2.resize(full_img, (TRAIN_WIDTH, TRAIN_HEIGHT),
                                       interpolation=cv2.INTER_AREA)

                mx, my  = self._state.get_pos()
                clicked = self._state.pop_click()

                # 상태 바 계산
                def bar_ratio(img, b, lo, hi):
                    x, y, w, h = b["x"], b["y"], b["w"], b["h"]
                    roi = img[y:min(y+h, img.shape[0]), x:min(x+w, img.shape[1])]
                    if roi.size == 0: return 1.0
                    mask = cv2.inRange(roi, np.array(lo), np.array(hi))
                    r2 = np.count_nonzero(mask) / (roi.shape[0] * roi.shape[1])
                    return float(np.clip(r2 / 0.6, 0.0, 1.0))

                self._bar1_val   = bar_ratio(full_img, bar1, (0,0,120), (80,80,255))
                self._bar2_val   = bar_ratio(full_img, bar2, (120,0,0), (255,80,80))
                self._cursor_pos = (mx, my)

                if clicked:
                    should_save = True
                    self.total_clicks += 1
                else:
                    should_save = rng.random() < ratio
                    if not should_save:
                        self.total_skip += 1

                if should_save:
                    act = np.zeros(3, dtype=np.float32)
                    act[0] = float(np.clip(mx / r["w"], 0.0, 1.0))
                    act[1] = float(np.clip(my / r["h"], 0.0, 1.0))
                    act[2] = 1.0 if clicked else 0.0
                    self.buffer.append((train_img.copy(), act))
                    self.total_frames += 1

                if len(self.buffer) >= chunk:
                    self._save_chunk(chunk)

                elapsed = time.perf_counter() - t0
                wait = interval - elapsed
                if wait > 0:
                    time.sleep(wait)

        # 루프 종료 후 남은 버퍼 저장
        if self.buffer:
            self._save_chunk(len(self.buffer))
        self._status_text = "■ 종료됨"

    def _save_chunk(self, chunk_size):
        buf = self.buffer[:chunk_size]
        self.buffer = self.buffer[chunk_size:]
        path    = SAVE_DIR / f"data_{self.file_idx}.npy"
        frames  = np.array([b[0] for b in buf], dtype=np.uint8)
        actions = np.array([b[1] for b in buf], dtype=np.float32)
        np.save(path, {"frames": frames, "actions": actions}, allow_pickle=True)
        self.file_idx += 1

    # ── 통계 업데이트 (GUI 스레드) ────────────────────

    def _stat_update_loop(self):
        if not self._running and not self._thread:
            return

        nc = self.total_frames - self.total_clicks
        cr = (self.total_clicks / self.total_frames * 100
              if self.total_frames > 0 else 0)

        vals = {
            "total_frames": f"{self.total_frames:,}",
            "total_clicks": f"{self.total_clicks:,}",
            "non_clicks":   f"{nc:,}",
            "total_skip":   f"{self.total_skip:,}",
            "click_ratio":  f"{cr:.1f}%",
            "cursor_pos":   str(getattr(self, "_cursor_pos", "-")),
            "bar1_val":     f"{getattr(self, '_bar1_val', 0):.0%}",
            "bar2_val":     f"{getattr(self, '_bar2_val', 0):.0%}",
            "status":       getattr(self, "_status_text", "-"),
        }
        for key, val in vals.items():
            self._stat_labels[key].configure(text=val)

        # 수집 중이면 계속 업데이트
        if self._running or (self._thread and self._thread.is_alive()):
            self.root.after(500, self._stat_update_loop)


# ══════════════════════════════════════════════════════
#  메인
# ══════════════════════════════════════════════════════

def main():
    # PIL 체크
    if not PIL_OK:
        import subprocess, sys
        print("[안내] Pillow 설치 중...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow"])
        print("[안내] 설치 완료. 다시 실행하세요.")
        return

    root = tk.Tk()
    app  = CollectGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
