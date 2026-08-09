"""
collect_data.py - 화면 녹화 데이터 수집기
==========================================
화면을 캡처하고 마우스 클릭 위치를 녹화합니다.
AI 학습용 데이터를 생성하는 도구입니다.

저장 구조 (프레임당):
  frame  : (270, 480, 3) uint8  - 화면 캡처
  action : (3,) float32
    [0] mouse_x  0.0~1.0 정규화 좌표
    [1] mouse_y  0.0~1.0 정규화 좌표
    [2] clicked  클릭=1.0, 비클릭=0.0

데이터 불균형 해결:
  클릭 프레임   → 100% 저장
  비클릭 프레임 → NON_CLICK_SAVE_RATIO 비율만 저장

자동 일시정지:
  I / K / C / P / M 키 → 토글 일시정지/재개
  ESC                   → 일시정지 (T키로 재개)
  T키                   → 수동 일시정지/재개
  Q키                   → 종료 및 저장
"""

import cv2
import numpy as np
import time
import threading
from pathlib import Path

try:
    from pynput import mouse as pmouse, keyboard as pkeyboard
    PYNPUT_OK = True
except ImportError:
    PYNPUT_OK = False
    print("[오류] pynput 없음: pip install pynput")

try:
    import mss
    MSS_OK = True
except ImportError:
    MSS_OK = False
    print("[오류] mss 없음: pip install mss")

# ══════════════════════════════════════════════════════
#  설정  ← 본인 환경에 맞게 수정
# ══════════════════════════════════════════════════════

# 캡처할 화면 영역
SCREEN_X      = 0
SCREEN_Y      = 0
SCREEN_WIDTH  = 1280
SCREEN_HEIGHT = 720

# AI 학습용 리사이즈 크기
TRAIN_WIDTH  = 480
TRAIN_HEIGHT = 270

# 저장 경로 및 설정
SAVE_DIR   = Path("datasets/capture")
CHUNK_SIZE = 500
FPS_TARGET = 8

# 비클릭 프레임 저장 비율 (0.2 = 20%만 저장)
NON_CLICK_SAVE_RATIO = 0.20

# 상태 바 영역 (화면 하단 UI 영역)
BAR1 = {"x": 62,  "y": 680, "w": 170, "h": 12}
BAR2 = {"x": 248, "y": 680, "w": 170, "h": 12}

# ══════════════════════════════════════════════════════


class InputState:
    """마우스/키 상태 스레드 안전 공유"""

    UI_TOGGLE_KEYS = {
        "I": "창1",
        "K": "창2",
        "C": "창3",
        "P": "창4",
        "M": "창5",
    }
    UI_ONESHOT_KEYS = {
        "ESC": "ESC",
    }

    def __init__(self):
        self._lock         = threading.Lock()
        self.mouse_x       = SCREEN_WIDTH  // 2
        self.mouse_y       = SCREEN_HEIGHT // 2
        self.just_clicked  = False
        self.manual_pause  = False
        self.ui_pause      = False
        self.quit_flag     = False
        self._ui_open      = set()
        self._listeners    = []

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
            if ch == "T":
                self.manual_pause = not self.manual_pause
                status = "⏸ 일시정지" if self.manual_pause else "▶ 재개"
                print(f"\n  {status}")
                return
            if ch == "Q":
                self.quit_flag = True
                return

            if ch in self.UI_TOGGLE_KEYS:
                name = self.UI_TOGGLE_KEYS[ch]
                if ch in self._ui_open:
                    self._ui_open.discard(ch)
                    self.ui_pause = len(self._ui_open) > 0
                    if not self.ui_pause:
                        print(f"\n  ▶ [{name}] 닫힘 → 재개")
                else:
                    self._ui_open.add(ch)
                    self.ui_pause = True
                    print(f"\n  ⏸ [{name}] 열림 → 일시정지")
                return

            if special in self.UI_ONESHOT_KEYS:
                name = self.UI_ONESHOT_KEYS[special]
                if not self.ui_pause:
                    self._ui_open.add(special)
                    self.ui_pause = True
                    print(f"\n  ⏸ [{name}] → 일시정지 (T키로 재개)")

    def _on_move(self, x, y):
        with self._lock:
            self.mouse_x = int(x) - SCREEN_X
            self.mouse_y = int(y) - SCREEN_Y

    def _on_click(self, x, y, button, pressed):
        if button == pmouse.Button.left and pressed:
            with self._lock:
                self.just_clicked = True
                self.mouse_x = int(x) - SCREEN_X
                self.mouse_y = int(y) - SCREEN_Y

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

    def pop_click(self) -> bool:
        with self._lock:
            v = self.just_clicked
            self.just_clicked = False
        return v

    def get_pos(self):
        with self._lock:
            return self.mouse_x, self.mouse_y

    @property
    def paused(self) -> bool:
        with self._lock:
            return self.manual_pause or self.ui_pause

    @property
    def pause_reason(self) -> str:
        with self._lock:
            if self.manual_pause: return "수동(T키)"
            if self.ui_pause:
                names = [self.UI_TOGGLE_KEYS.get(k) or
                         self.UI_ONESHOT_KEYS.get(k, k)
                         for k in self._ui_open]
                return f"UI({', '.join(names)})"
            return ""

    @property
    def should_quit(self) -> bool:
        with self._lock:
            return self.quit_flag


class ScreenCapture:
    def __init__(self):
        self._sct    = mss.mss() if MSS_OK else None
        self._region = {"left": SCREEN_X, "top": SCREEN_Y,
                        "width": SCREEN_WIDTH, "height": SCREEN_HEIGHT}

    def grab_full(self) -> np.ndarray:
        if self._sct:
            raw = np.array(self._sct.grab(self._region))
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        return np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)

    def resize_for_train(self, img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (TRAIN_WIDTH, TRAIN_HEIGHT),
                          interpolation=cv2.INTER_AREA)

    @staticmethod
    def _bar_ratio(img, region, lo, hi) -> float:
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        roi = img[y:min(y+h, img.shape[0]), x:min(x+w, img.shape[1])]
        if roi.size == 0: return 1.0
        mask  = cv2.inRange(roi, np.array(lo), np.array(hi))
        ratio = np.count_nonzero(mask) / (roi.shape[0] * roi.shape[1])
        return float(np.clip(ratio / 0.6, 0.0, 1.0))

    def get_bar1(self, img): return self._bar_ratio(img, BAR1, (0,0,120),  (80,80,255))
    def get_bar2(self, img): return self._bar_ratio(img, BAR2, (120,0,0),  (255,80,80))


def encode_action(mouse_x, mouse_y, clicked) -> np.ndarray:
    a = np.zeros(3, dtype=np.float32)
    a[0] = float(np.clip(mouse_x / SCREEN_WIDTH,  0.0, 1.0))
    a[1] = float(np.clip(mouse_y / SCREEN_HEIGHT, 0.0, 1.0))
    a[2] = 1.0 if clicked else 0.0
    return a


def _save_chunk(buffer: list, idx: int):
    path    = SAVE_DIR / f"data_{idx}.npy"
    frames  = np.array([b[0] for b in buffer], dtype=np.uint8)
    actions = np.array([b[1] for b in buffer], dtype=np.float32)
    np.save(path, {"frames": frames, "actions": actions}, allow_pickle=True)
    clicks  = int(actions[:, 2].sum())
    print(f"  💾 저장: {path.name}  "
          f"({len(buffer)}프레임 / 클릭 {clicks} / 비클릭 {len(buffer)-clicks})")


def main():
    print("=" * 52)
    print("  화면 클릭 데이터 수집기")
    print("=" * 52)
    print(f"  캡처 해상도  : {SCREEN_WIDTH} x {SCREEN_HEIGHT}")
    print(f"  저장 비율    : 클릭 100% / 비클릭 {NON_CLICK_SAVE_RATIO:.0%}")
    print(f"  저장 경로    : {SAVE_DIR}")
    print()
    print("  I/K/C/P/M : 창 열/닫 → 자동 일시정지/재개")
    print("  ESC       : 일시정지 (T키로 재개)")
    print("  T         : 수동 일시정지 / 재개")
    print("  Q         : 종료 및 저장")
    print("=" * 52)

    if not PYNPUT_OK or not MSS_OK:
        print("[오류] pip install pynput mss")
        return

    ans = input("\n  준비됐나요? (y/n): ").strip().lower()
    if ans != "y":
        print("  준비 후 다시 실행하세요!")
        return

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    screen = ScreenCapture()
    state  = InputState()
    state.start()

    buffer        = []
    total_frames  = 0
    total_clicks  = 0
    total_skip    = 0
    total_paused  = 0
    file_idx      = 1

    while (SAVE_DIR / f"data_{file_idx}.npy").exists():
        file_idx += 1

    print("\n3초 후 시작...")
    for i in (3, 2, 1):
        print(f"  {i}..."); time.sleep(1)
    print("▶ 녹화 시작!\n")

    interval = 1.0 / FPS_TARGET
    rng      = np.random.default_rng()

    try:
        while not state.should_quit:
            t0 = time.perf_counter()

            if state.paused:
                total_paused += 1
                if total_paused % (FPS_TARGET * 10) == 1:
                    print(f"  ⏸ 일시정지 중 [{state.pause_reason}]  "
                          f"(저장: {total_frames:,}프레임)")
                time.sleep(0.1)
                continue

            full_img  = screen.grab_full()
            train_img = screen.resize_for_train(full_img)
            mx, my    = state.get_pos()
            clicked   = state.pop_click()
            b1        = screen.get_bar1(full_img)
            b2        = screen.get_bar2(full_img)

            if clicked:
                should_save = True
                total_clicks += 1
            else:
                should_save = rng.random() < NON_CLICK_SAVE_RATIO
                if not should_save:
                    total_skip += 1

            if should_save:
                action = encode_action(mx, my, clicked)
                buffer.append((train_img.copy(), action))
                total_frames += 1

            if (total_frames + total_skip) % 80 == 0 and total_frames > 0:
                ratio     = total_clicks / total_frames
                click_str = "🖱 클릭!" if clicked else "      "
                print(f"  [{total_frames:5d}프레임] "
                      f"커서({mx:4d},{my:4d}) {click_str} "
                      f"클릭비율:{ratio:.1%}  "
                      f"BAR1:{b1:.0%} BAR2:{b2:.0%}")

            if len(buffer) >= CHUNK_SIZE:
                _save_chunk(buffer, file_idx)
                file_idx += 1
                buffer = []

            elapsed = time.perf_counter() - t0
            wait    = interval - elapsed
            if wait > 0:
                time.sleep(wait)

    except KeyboardInterrupt:
        print("\nCtrl+C 종료")
    finally:
        if buffer:
            _save_chunk(buffer, file_idx)
        state.stop()

        print("\n" + "=" * 40)
        print(f"  수집 완료!")
        print(f"  저장 프레임   : {total_frames:,}")
        print(f"  클릭 프레임   : {total_clicks:,}")
        print(f"  비클릭 프레임 : {total_frames - total_clicks:,}")
        print(f"  스킵 프레임   : {total_skip:,}")
        print(f"  일시정지      : {total_paused:,}프레임")
        if total_frames > 0:
            print(f"  클릭 비율     : {total_clicks/total_frames:.1%}")
        print("=" * 40)


if __name__ == "__main__":
    main()
