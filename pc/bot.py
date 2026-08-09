"""
bot.py - 화면 클릭 AI 봇 (Pico HID)
=========================================
동작 방식:
  좌클릭 한 번으로 이동 및 동작 실행
  (방향키 이동 없음, 우클릭 없음)

동작 흐름:
  1. 화면 캡처
  2. 상태 바 확인 → 임계값 이하 시 단축키 입력 (TAP 명령)
  3. AI 예측 → 클릭할 화면 좌표 계산
  4. Pico에 MOUSE_MOVE 전송 → OS 커서 이동
  5. Pico에 MOUSE_CLICK:LEFT 전송 → 좌클릭

사용법:
  python bot.py --model models/click_ai_best.pth
  python bot.py --model models/click_ai_best.pth --port COM3
  python bot.py --model models/click_ai_best.pth --dry-run  (Pico 없이 테스트)
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

try:
    import torchvision.models as tvm
    TV_OK = True
except ImportError:
    TV_OK = False

try:
    import mss
    MSS_OK = True
except ImportError:
    MSS_OK = False

# pico_serial은 같은 폴더에 있음
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pico_serial as pico

# ══════════════════════════════════════════════════════
#  설정  ← 본인 환경에 맞게 수정
# ══════════════════════════════════════════════════════

SCREEN_X      = 0
SCREEN_Y      = 0
SCREEN_WIDTH  = 1280
SCREEN_HEIGHT = 720
TRAIN_WIDTH   = 480
TRAIN_HEIGHT  = 270
NUM_OUT       = 3

# 상태 바 위치 (collect_data.py 와 동일하게)
BAR1 = {"x": 62,  "y": 680, "w": 170, "h": 12}
BAR2 = {"x": 248, "y": 680, "w": 170, "h": 12}

BAR1_DANGER  = 0.35   # BAR1 35% 이하 → 단축키
BAR2_DANGER  = 0.20   # BAR2 20% 이하 → 단축키
BAR1_CD      = 3.0    # BAR1 단축키 쿨다운 (초)
BAR2_CD      = 5.0    # BAR2 단축키 쿨다운 (초)
BAR1_KEY     = "F9"
BAR2_KEY     = "F10"

CLICK_THRESH = 0.5    # 클릭 확률이 이 값 초과여야 실제 클릭
BOT_FPS      = 8      # 봇 루프 초당 횟수

# ══════════════════════════════════════════════════════
#  모델 (train_model.py 와 동일 구조)
# ══════════════════════════════════════════════════════

class ClickAI(nn.Module):
    def __init__(self):
        super().__init__()
        if TV_OK:
            backbone = tvm.efficientnet_b0(weights=None)
            feat_dim = backbone.classifier[1].in_features
            backbone.classifier = nn.Identity()
            self.backbone = backbone
        else:
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            )
            feat_dim = 128 * 4 * 4

        self.mouse_head = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.SiLU(), nn.Dropout(0.3),
            nn.Linear(256, 64),  nn.SiLU(),
            nn.Linear(64, 2),    nn.Sigmoid(),
        )
        self.click_head = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.SiLU(), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        f = self.backbone(x)
        return torch.cat([self.mouse_head(f),
                          self.click_head(f)], dim=1)


# ══════════════════════════════════════════════════════
#  화면 캡처 & 상태 바 감지
# ══════════════════════════════════════════════════════

class Screen:
    def __init__(self):
        self._sct    = mss.mss() if MSS_OK else None
        self._region = {"left": SCREEN_X, "top": SCREEN_Y,
                        "width": SCREEN_WIDTH, "height": SCREEN_HEIGHT}

    def grab(self) -> np.ndarray:
        if self._sct:
            raw = np.array(self._sct.grab(self._region))
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        return np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)

    @staticmethod
    def _bar(img, region, lo, hi):
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        roi = img[y:min(y+h, img.shape[0]), x:min(x+w, img.shape[1])]
        if roi.size == 0:
            return 1.0
        mask  = cv2.inRange(roi, np.array(lo), np.array(hi))
        ratio = np.count_nonzero(mask) / (roi.shape[0] * roi.shape[1])
        return float(np.clip(ratio / 0.6, 0.0, 1.0))

    def bar1(self, img): return self._bar(img, BAR1, (0,0,120),   (80,80,255))
    def bar2(self, img): return self._bar(img, BAR2, (120,0,0),   (255,80,80))


# ══════════════════════════════════════════════════════
#  봇 엔진
# ══════════════════════════════════════════════════════

class ClickBot:
    def __init__(self, model_path: str, dry_run: bool = False):
        self.dry_run = dry_run
        self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── 모델 로드 ──────────────────────────────
        print(f"[모델] 로드: {model_path}")
        ckpt = torch.load(model_path, map_location=self.device,
                          weights_only=False)
        self.model = ClickAI().to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        print(f"[모델] ✅ 로드 완료  (디바이스: {self.device})")

        # ── 화면 캡처 ──────────────────────────────
        self.screen = Screen()

        # ── 상태 바 타이머 ────────────────────────────
        self._bar1_cd = 0.0
        self._bar2_cd = 0.0

        # ── 클릭 스무딩용 ──────────────────────────
        self._prev_x = SCREEN_WIDTH  // 2
        self._prev_y = SCREEN_HEIGHT // 2

        # ── 2프레임 연속 확인 로직 ───────────────────
        # 1프레임만 높아도 클릭하면 오탐 많음
        # 연속 N프레임 이상 CLICK_THRESH 초과해야 실제 클릭
        self._click_confirm = 0      # 연속 클릭 카운터
        self._click_need    = 2      # 몇 프레임 연속이어야 클릭

        # ── 클릭 쿨다운 ──────────────────────────────
        # 클릭 직후 일정 시간 동안 재클릭 금지
        # (동일 대상 중복 클릭 방지)
        self._last_click_t  = 0.0
        self._click_cd      = 0.4    # 초

    # ── 전처리 ────────────────────────────────────────

    def _preprocess(self, bgr: np.ndarray) -> "torch.Tensor":
        small = cv2.resize(bgr, (TRAIN_WIDTH, TRAIN_HEIGHT),
                           interpolation=cv2.INTER_AREA)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        t     = torch.from_numpy(rgb.astype(np.float32) / 255.0)
        return t.permute(2, 0, 1).unsqueeze(0).to(self.device)

    # ── 예측 ──────────────────────────────────────────

    def predict(self, bgr: np.ndarray):
        """
        반환값:
          click_x, click_y : 클릭할 화면 절대 좌표 (픽셀)
          do_click         : True면 클릭 실행
          click_prob       : 클릭 확률 (0~1)
        """
        with torch.no_grad():
            out   = self.model(self._preprocess(bgr))[0].cpu()
            # mouse_head 는 Sigmoid → 0~1 이미 적용됨
            norm_x     = float(out[0])
            norm_y     = float(out[1])
            click_prob = float(torch.sigmoid(out[2]))

        # 정규화 좌표 → 화면 절대 픽셀
        abs_x = int(norm_x * SCREEN_WIDTH)
        abs_y = int(norm_y * SCREEN_HEIGHT)

        # 화면 바깥 이탈 방지
        abs_x = max(0, min(abs_x, SCREEN_WIDTH  - 1))
        abs_y = max(0, min(abs_y, SCREEN_HEIGHT - 1))

        # 클릭 여부는 여기서 바로 결정하지 않고
        # 연속 프레임 카운터에서 최종 결정
        return abs_x, abs_y, click_prob > CLICK_THRESH, click_prob

    # ── 스무딩 (급격한 커서 점프 방지) ──────────────

    def _smooth(self, tx: int, ty: int, alpha: float = 0.7):
        """
        이전 위치와 선형 보간.
        alpha=1.0 이면 스무딩 없이 바로 이동.
        alpha=0.7: 빠른 반응이 중요하므로 높게 설정.
        """
        sx = int(self._prev_x + alpha * (tx - self._prev_x))
        sy = int(self._prev_y + alpha * (ty - self._prev_y))
        self._prev_x = sx
        self._prev_y = sy
        return sx, sy

    # ── 상태 바 체크 ─────────────────────────────────

    def _check_bars(self, bgr: np.ndarray):
        now  = time.time()
        bar1 = self.screen.bar1(bgr)
        bar2 = self.screen.bar2(bgr)

        if bar1 < BAR1_DANGER and now - self._bar1_cd > BAR1_CD:
            print(f"  ⚗ BAR1 위험 {bar1:.0%} → {BAR1_KEY}")
            self._send_tap(BAR1_KEY)
            self._bar1_cd = now

        if bar2 < BAR2_DANGER and now - self._bar2_cd > BAR2_CD:
            print(f"  ⚗ BAR2 위험 {bar2:.0%} → {BAR2_KEY}")
            self._send_tap(BAR2_KEY)
            self._bar2_cd = now

        return bar1, bar2

    # ── Pico 명령 전송 ────────────────────────────────

    def _send_tap(self, key: str):
        """키 탭 (누르고 뗌) — 단축키 입력용"""
        if self.dry_run:
            print(f"  [DRY] TAP:{key}")
            return
        pico._send(f"TAP:{key}")

    def _send_click(self, abs_x: int, abs_y: int):
        """
        화면 절대 좌표로 이동 후 좌클릭.

        pico_serial.mouse_move_to_and_click() 이
        내부적으로:
          1. pyautogui.position() 으로 현재 커서 읽기
          2. delta 계산 → Pico 전송
          3. 이동 완료 대기
          4. 실제 위치 재확인 + 오차 보정
          5. 클릭
        까지 모두 처리해줌.
        """
        if self.dry_run:
            print(f"  [DRY] CLICK ({abs_x}, {abs_y})")
            return
        # SCREEN_X/Y 더해서 모니터 절대 좌표로 변환
        pico.mouse_move_to_and_click(abs_x + SCREEN_X, abs_y + SCREEN_Y)

    # ── 메인 루프 ─────────────────────────────────────

    def run(self):
        print("\n" + "═" * 54)
        print("  Click AI Bot 시작")
        print("  Ctrl+C 로 종료")
        print("═" * 54 + "\n")

        interval  = 1.0 / BOT_FPS
        frame_cnt = 0

        try:
            while True:
                t0 = time.perf_counter()

                bgr = self.screen.grab()

                # 1. 상태 바 체크
                b1, b2 = self._check_bars(bgr)

                # 2. AI 예측
                cx, cy, do_click, prob = self.predict(bgr)

                # 3. 스무딩 적용
                sx, sy = self._smooth(cx, cy)

                # 4. 2프레임 연속 확인 + 쿨다운 체크 후 클릭
                now = time.perf_counter()
                actually_clicked = False

                if do_click:
                    self._click_confirm += 1
                else:
                    self._click_confirm = 0   # 연속이 끊기면 리셋

                cd_ok      = (now - self._last_click_t) > self._click_cd
                confirm_ok = self._click_confirm >= self._click_need

                if confirm_ok and cd_ok:
                    self._send_click(sx, sy)
                    self._last_click_t  = now
                    self._click_confirm = 0   # 클릭 후 카운터 리셋
                    actually_clicked    = True

                frame_cnt += 1

                # 로그 (매 30프레임마다)
                if frame_cnt % 30 == 0:
                    if actually_clicked:
                        click_str = f"🖱 CLICK({sx},{sy})"
                    elif do_click:
                        click_str = f"  확인중({self._click_confirm}/{self._click_need})"
                    else:
                        click_str = "      대기중"
                    fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
                    print(f"  [{frame_cnt:5d}] B1:{b1:.0%} B2:{b2:.0%}  "
                          f"예측:({cx},{cy}) p={prob:.2f}  "
                          f"{click_str}  FPS:{fps:.1f}")

                # FPS 조절
                elapsed = time.perf_counter() - t0
                wait    = interval - elapsed
                if wait > 0:
                    time.sleep(wait)

        except KeyboardInterrupt:
            print("\n종료 요청")
        finally:
            if not self.dry_run:
                pico.release_all()
            print("✅ 봇 종료")


# ══════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Click AI Bot (Pico HID)")
    parser.add_argument("--model",   default="models/click_ai_best.pth",
                        help="학습된 모델 경로")
    parser.add_argument("--port",    default=None,
                        help="Pico COM 포트 (예: COM3). 생략하면 자동감지")
    parser.add_argument("--dry-run", action="store_true",
                        help="Pico 없이 동작 확인 (실제 입력 안 보냄)")
    args = parser.parse_args()

    if not TORCH_OK:
        print("[오류] PyTorch 없음: pip install torch torchvision")
        return 1
    if not MSS_OK:
        print("[오류] mss 없음: pip install mss")
        return 1

    # pyautogui 체크 (마우스 절대좌표 이동에 필요)
    if not args.dry_run:
        try:
            import pyautogui
            pyautogui.FAILSAFE = False  # 코너로 마우스 이동해도 종료 안 됨
        except ImportError:
            print("[경고] pyautogui 없음 → 마우스 이동이 작동 안 합니다!")
            print("  pip install pyautogui  를 실행하세요.")
            print("  (클릭은 되지만 이동 없이 제자리 클릭됩니다)")

    if not Path(args.model).exists():
        print(f"[오류] 모델 없음: {args.model}")
        print("  → python train_model.py 로 먼저 학습하세요")
        return 1

    # Pico 연결
    if not args.dry_run:
        print("Pico 연결 중...")
        if not pico.connect(port=args.port):
            print("[오류] Pico 연결 실패. --dry-run 으로 테스트하거나 USB 확인하세요.")
            print()
            print("  COM 포트 확인 명령:")
            print('  py -3.11 -c "import serial.tools.list_ports; '
                  '[print(p.device, p.description) for p in serial.tools.list_ports.comports()]"')
            return 1
        print(f"  ✅ Pico 연결 성공!")
        print(f"  📡 이제 실제 키보드/마우스 입력이 전송됩니다.")
    else:
        print("  [DRY-RUN 모드] 실제 Pico 연결 없음 - 명령만 출력합니다.")

    bot = ClickBot(model_path=args.model, dry_run=args.dry_run)

    print("\n화면 캡처 영역으로 이동하세요!")
    for i in (5, 4, 3, 2, 1):
        print(f"  {i}초 후 시작...")
        time.sleep(1)

    try:
        bot.run()
    finally:
        if not args.dry_run:
            pico.disconnect()

    return 0


if __name__ == "__main__":
    sys.exit(main())
