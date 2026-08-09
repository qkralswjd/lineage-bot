"""
debug_viewer.py - AI 실시간 시각화 디버거
==========================================
AI가 보는 화면, 클릭 위치, BAR 상태를 실시간으로 보여줍니다.

사용법:
  py -3.11 debug_viewer.py --model models/click_ai_best.pth
  
창 설명:
  - 빨간 원  : AI가 클릭하려는 위치
  - 파란 바  : BAR1 감지 영역
  - 초록 바  : BAR2 감지 영역
  - 상단 텍스트 : 클릭 확률, FPS, BAR 비율
  
Q키 또는 창 닫기 → 종료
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

# ══════════════════════════════════════════════════════
#  설정 (bot.py 와 동일하게)
# ══════════════════════════════════════════════════════

SCREEN_X      = 0
SCREEN_Y      = 0
SCREEN_WIDTH  = 1280
SCREEN_HEIGHT = 720
TRAIN_WIDTH   = 480
TRAIN_HEIGHT  = 270

BAR1 = {"x": 62,  "y": 680, "w": 170, "h": 12}
BAR2 = {"x": 248, "y": 680, "w": 170, "h": 12}

BAR1_COLOR_LO = np.array([0,   0,   120])
BAR1_COLOR_HI = np.array([80,  80,  255])
BAR2_COLOR_LO = np.array([120, 0,   0])
BAR2_COLOR_HI = np.array([255, 80,  80])

BAR1_DANGER = 0.35
BAR2_DANGER = 0.20
CLICK_THRESH = 0.5


# ══════════════════════════════════════════════════════
#  모델 (bot.py 와 동일 구조)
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
        return torch.cat([self.mouse_head(f), self.click_head(f)], dim=1)


# ══════════════════════════════════════════════════════
#  화면 캡처
# ══════════════════════════════════════════════════════

def grab_screen():
    with mss.MSS() as sct:
        region = {"left": SCREEN_X, "top": SCREEN_Y,
                  "width": SCREEN_WIDTH, "height": SCREEN_HEIGHT}
        raw = np.array(sct.grab(region))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)


def calc_bar(img, region, lo, hi):
    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
    roi = img[y:min(y+h, img.shape[0]), x:min(x+w, img.shape[1])]
    if roi.size == 0:
        return 0.0
    mask  = cv2.inRange(roi, lo, hi)
    ratio = np.count_nonzero(mask) / (roi.shape[0] * roi.shape[1])
    return float(np.clip(ratio / 0.6, 0.0, 1.0))


# ══════════════════════════════════════════════════════
#  시각화 함수
# ══════════════════════════════════════════════════════

def draw_overlay(img, cx, cy, prob, b1, b2, fps, click_confirm, click_need):
    """
    img : 원본 화면 (1280x720)
    cx, cy : AI 예측 클릭 좌표
    prob   : 클릭 확률
    b1, b2 : BAR 비율
    """
    vis = img.copy()

    # ── BAR 영역 표시 ──────────────────────────────
    # BAR1 (파란 테두리)
    b1r = BAR1
    cv2.rectangle(vis,
                  (b1r["x"], b1r["y"]),
                  (b1r["x"]+b1r["w"], b1r["y"]+b1r["h"]),
                  (255, 100, 0), 2)
    # BAR1 채움 비율
    fill_w1 = int(b1r["w"] * b1)
    cv2.rectangle(vis,
                  (b1r["x"], b1r["y"]),
                  (b1r["x"]+fill_w1, b1r["y"]+b1r["h"]),
                  (255, 200, 0), -1)
    cv2.putText(vis, f"B1:{b1:.0%}", (b1r["x"], b1r["y"]-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 80, 255) if b1 < BAR1_DANGER else (255, 200, 0), 1)

    # BAR2 (빨간 테두리)
    b2r = BAR2
    cv2.rectangle(vis,
                  (b2r["x"], b2r["y"]),
                  (b2r["x"]+b2r["w"], b2r["y"]+b2r["h"]),
                  (0, 100, 255), 2)
    fill_w2 = int(b2r["w"] * b2)
    cv2.rectangle(vis,
                  (b2r["x"], b2r["y"]),
                  (b2r["x"]+fill_w2, b2r["y"]+b2r["h"]),
                  (0, 180, 255), -1)
    cv2.putText(vis, f"B2:{b2:.0%}", (b2r["x"], b2r["y"]-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 80, 255) if b2 < BAR2_DANGER else (0, 180, 255), 1)

    # ── 클릭 위치 표시 ──────────────────────────────
    will_click = prob > CLICK_THRESH
    circle_color = (0, 255, 0) if will_click else (0, 100, 255)

    # 외곽 원 (클릭 확률 크기)
    radius = int(20 + prob * 30)
    cv2.circle(vis, (cx, cy), radius, circle_color, 2)
    # 중심 점
    cv2.circle(vis, (cx, cy), 5, circle_color, -1)
    # 십자선
    cv2.line(vis, (cx-20, cy), (cx+20, cy), circle_color, 1)
    cv2.line(vis, (cx, cy-20), (cx, cy+20), circle_color, 1)

    # 클릭 확률 텍스트
    label = f"CLICK! p={prob:.2f}" if will_click else f"p={prob:.2f} (대기)"
    cv2.putText(vis, label, (cx+10, cy-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, circle_color, 2)

    # 연속 확인 카운터
    if will_click:
        cv2.putText(vis, f"확인: {click_confirm}/{click_need}",
                    (cx+10, cy+15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    # ── 상단 정보 바 ──────────────────────────────
    # 반투명 배경
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (SCREEN_WIDTH, 35), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, vis, 0.4, 0, vis)

    # 텍스트
    info = (f"FPS:{fps:.1f}  |  "
            f"클릭좌표:({cx},{cy})  |  "
            f"확률:{prob:.2f}  |  "
            f"BAR1:{b1:.0%}  BAR2:{b2:.0%}  |  "
            f"Q=종료")
    cv2.putText(vis, info, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # ── 캡처 영역 테두리 ──────────────────────────
    cv2.rectangle(vis, (0, 0), (SCREEN_WIDTH-1, SCREEN_HEIGHT-1),
                  (200, 200, 200), 1)

    return vis


# ══════════════════════════════════════════════════════
#  메인
# ══════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="AI 실시간 시각화 디버거")
    parser.add_argument("--model", default="models/click_ai_best.pth",
                        help="모델 경로")
    parser.add_argument("--scale", type=float, default=0.7,
                        help="창 크기 비율 (기본 0.7 = 70%%)")
    args = parser.parse_args()

    if not TORCH_OK:
        print("[오류] PyTorch 없음: pip install torch")
        return
    if not MSS_OK:
        print("[오류] mss 없음: pip install mss")
        return
    if not Path(args.model).exists():
        print(f"[오류] 모델 없음: {args.model}")
        return

    # 모델 로드
    print(f"[모델] 로드: {args.model}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(args.model, map_location=device, weights_only=False)
    model  = ClickAI().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[모델] ✅ 로드 완료 (디바이스: {device})")

    # 창 크기
    win_w = int(SCREEN_WIDTH  * args.scale)
    win_h = int(SCREEN_HEIGHT * args.scale)

    print("\n시각화 창이 뜹니다. Q키 또는 창 닫기로 종료")
    print("─" * 50)

    click_confirm = 0
    click_need    = 2
    prev_x = SCREEN_WIDTH  // 2
    prev_y = SCREEN_HEIGHT // 2

    while True:
        t0 = time.perf_counter()

        # 화면 캡처
        bgr = grab_screen()

        # BAR 계산
        b1 = calc_bar(bgr, BAR1, BAR1_COLOR_LO, BAR1_COLOR_HI)
        b2 = calc_bar(bgr, BAR2, BAR2_COLOR_LO, BAR2_COLOR_HI)

        # AI 예측
        small = cv2.resize(bgr, (TRAIN_WIDTH, TRAIN_HEIGHT),
                           interpolation=cv2.INTER_AREA)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        t     = torch.from_numpy(rgb.astype(np.float32) / 255.0)
        inp   = t.permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            out        = model(inp)[0].cpu()
            norm_x     = float(out[0])
            norm_y     = float(out[1])
            click_prob = float(torch.sigmoid(out[2]))

        abs_x = int(norm_x * SCREEN_WIDTH)
        abs_y = int(norm_y * SCREEN_HEIGHT)
        abs_x = max(0, min(abs_x, SCREEN_WIDTH  - 1))
        abs_y = max(0, min(abs_y, SCREEN_HEIGHT - 1))

        # 스무딩
        sx = int(prev_x + 0.7 * (abs_x - prev_x))
        sy = int(prev_y + 0.7 * (abs_y - prev_y))
        prev_x, prev_y = sx, sy

        # 연속 확인 카운터
        if click_prob > CLICK_THRESH:
            click_confirm = min(click_confirm + 1, click_need)
        else:
            click_confirm = 0

        fps = 1.0 / max(time.perf_counter() - t0, 1e-6)

        # 시각화
        vis = draw_overlay(bgr, sx, sy, click_prob, b1, b2,
                           fps, click_confirm, click_need)

        # 창 크기 조절
        vis_small = cv2.resize(vis, (win_w, win_h))
        cv2.imshow("AI Debug Viewer  [Q=종료]", vis_small)

        # 콘솔 로그
        bar1_warn = " ⚠BAR1!" if b1 < BAR1_DANGER else ""
        bar2_warn = " ⚠BAR2!" if b2 < BAR2_DANGER else ""
        click_str = "🖱CLICK" if click_prob > CLICK_THRESH else "대기중"
        print(f"\r  B1:{b1:.0%}{bar1_warn}  B2:{b2:.0%}{bar2_warn}  "
              f"→({sx},{sy}) p={click_prob:.2f} {click_str}  FPS:{fps:.1f}  ",
              end="", flush=True)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        # 창 닫기 버튼
        if cv2.getWindowProperty("AI Debug Viewer  [Q=종료]",
                                  cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()
    print("\n\n종료")


if __name__ == "__main__":
    main()
