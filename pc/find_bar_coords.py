"""
find_bar_coords.py
==================
BAR1 / BAR2 좌표를 찾는 도우미 툴

사용법:
  py -3.11 find_bar_coords.py          ← 현재 화면 저장 후 색상 분석
  py -3.11 find_bar_coords.py --live   ← 실시간으로 BAR 비율 출력

이 툴로 올바른 좌표를 찾은 뒤 bot.py 상단의 BAR1/BAR2 값을 수정하세요.
"""

import argparse
import sys
import time

import cv2
import numpy as np

try:
    import mss
    MSS_OK = True
except ImportError:
    print("[오류] mss 없음: pip install mss")
    sys.exit(1)


# ──────────────────────────────────────────────────────────
#  현재 bot.py 설정값 (확인용)
# ──────────────────────────────────────────────────────────
SCREEN_X      = 0
SCREEN_Y      = 0
SCREEN_WIDTH  = 1280
SCREEN_HEIGHT = 720

# bot.py 현재 BAR 설정
BAR1_CURRENT = {"x": 62,  "y": 680, "w": 170, "h": 12}
BAR2_CURRENT = {"x": 248, "y": 680, "w": 170, "h": 12}

# BAR 색상 범위 (bot.py와 동일)
BAR1_COLOR_LO = np.array([0,   0,   120])   # 파란색 계열 (HP?)
BAR1_COLOR_HI = np.array([80,  80,  255])
BAR2_COLOR_LO = np.array([120, 0,   0])     # 빨간색 계열 (MP?)
BAR2_COLOR_HI = np.array([255, 80,  80])


def grab_screen():
    with mss.mss() as sct:
        region = {"left": SCREEN_X, "top": SCREEN_Y,
                  "width": SCREEN_WIDTH, "height": SCREEN_HEIGHT}
        raw = np.array(sct.grab(region))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)


def calc_bar_ratio(img, region, lo, hi):
    """특정 좌표 영역의 색상 비율 계산"""
    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
    roi = img[y:min(y+h, img.shape[0]), x:min(x+w, img.shape[1])]
    if roi.size == 0:
        return 0.0, roi
    mask  = cv2.inRange(roi, lo, hi)
    ratio = np.count_nonzero(mask) / (roi.shape[0] * roi.shape[1])
    return float(np.clip(ratio / 0.6, 0.0, 1.0)), roi


def save_debug_image(img):
    """현재 BAR 좌표 영역을 시각화해서 저장"""
    debug = img.copy()

    # BAR1 영역 표시 (파란 테두리)
    b1 = BAR1_CURRENT
    cv2.rectangle(debug,
                  (b1["x"], b1["y"]),
                  (b1["x"]+b1["w"], b1["y"]+b1["h"]),
                  (255, 0, 0), 2)
    cv2.putText(debug, "BAR1", (b1["x"], b1["y"]-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # BAR2 영역 표시 (빨간 테두리)
    b2 = BAR2_CURRENT
    cv2.rectangle(debug,
                  (b2["x"], b2["y"]),
                  (b2["x"]+b2["w"], b2["y"]+b2["h"]),
                  (0, 0, 255), 2)
    cv2.putText(debug, "BAR2", (b2["x"], b2["y"]-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # 하단부 크롭해서 별도 저장 (BAR가 보통 하단에 있음)
    bottom = img[600:720, :].copy()

    cv2.imwrite("screen_debug.png", debug)
    cv2.imwrite("screen_bottom.png", bottom)

    print("\n✅ 스크린샷 저장 완료!")
    print("  screen_debug.png  ← 전체 화면 (BAR 위치 표시됨)")
    print("  screen_bottom.png ← 하단부 크롭 (BAR 보통 여기 있음)")
    print()
    print("📌 screen_bottom.png를 열어서 BAR의 실제 위치를 확인하세요.")
    print("   좌표는 전체 화면 기준 픽셀입니다.")


def scan_bottom_for_bars(img):
    """
    화면 하단 60px 구간에서 BAR 색상이 있는 구간 자동 탐색
    → 실제 BAR 위치 추정
    """
    print("\n🔍 화면 하단 스캔 중...")
    print("=" * 50)

    # y=620~720 구간 스캔
    y_start = max(0, SCREEN_HEIGHT - 100)
    for y in range(y_start, SCREEN_HEIGHT, 4):
        for color_name, lo, hi in [
            ("파란색(BAR1)", BAR1_COLOR_LO, BAR1_COLOR_HI),
            ("빨간색(BAR2)", BAR2_COLOR_LO, BAR2_COLOR_HI),
        ]:
            row = img[y:y+4, :]
            mask = cv2.inRange(row, lo, hi)
            count = np.count_nonzero(mask)
            if count > 20:  # 20픽셀 이상 감지되면
                # x 방향으로 시작/끝 찾기
                cols = np.where(mask.sum(axis=0) > 0)[0]
                if len(cols) > 0:
                    x_start = int(cols[0])
                    x_end   = int(cols[-1])
                    print(f"  y={y:3d} | {color_name} | x={x_start}~{x_end} | 픽셀수:{count}")

    print("=" * 50)
    print()
    print("💡 위 결과를 보고 bot.py의 BAR1/BAR2 좌표를 수정하세요:")
    print()
    print("  BAR1 = {'x': <x시작>, 'y': <y값>, 'w': <x끝-x시작>, 'h': 12}")
    print("  BAR2 = {'x': <x시작>, 'y': <y값>, 'w': <x끝-x시작>, 'h': 12}")


def live_mode():
    """실시간 BAR 비율 출력"""
    print("\n🔴 실시간 BAR 모니터링 시작 (Ctrl+C로 종료)")
    print("현재 설정된 BAR 좌표:")
    print(f"  BAR1: {BAR1_CURRENT}")
    print(f"  BAR2: {BAR2_CURRENT}")
    print()
    print("BAR 비율이 계속 0%면 좌표가 틀린 것입니다!")
    print("-" * 50)

    try:
        while True:
            img = grab_screen()
            b1, roi1 = calc_bar_ratio(img, BAR1_CURRENT, BAR1_COLOR_LO, BAR1_COLOR_HI)
            b2, roi2 = calc_bar_ratio(img, BAR2_CURRENT, BAR2_COLOR_LO, BAR2_COLOR_HI)

            bar1_fill = "█" * int(b1 * 20) + "░" * (20 - int(b1 * 20))
            bar2_fill = "█" * int(b2 * 20) + "░" * (20 - int(b2 * 20))

            status1 = "⚠ 위험!" if b1 < 0.35 else "✅ 정상"
            status2 = "⚠ 위험!" if b2 < 0.20 else "✅ 정상"

            print(f"\r  BAR1:[{bar1_fill}] {b1:.0%} {status1}  "
                  f"BAR2:[{bar2_fill}] {b2:.0%} {status2}  ", end="", flush=True)

            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\n\n종료")


def main():
    parser = argparse.ArgumentParser(description="BAR 좌표 찾기 도우미")
    parser.add_argument("--live", action="store_true",
                        help="실시간 모니터링 모드")
    parser.add_argument("--scan", action="store_true",
                        help="화면에서 BAR 색상 자동 탐색")
    args = parser.parse_args()

    if args.live:
        live_mode()
        return

    # 기본: 스크린샷 저장 + 색상 스캔
    print("현재 화면 캡처 중...")
    img = grab_screen()

    # 현재 설정으로 비율 계산
    b1, _ = calc_bar_ratio(img, BAR1_CURRENT, BAR1_COLOR_LO, BAR1_COLOR_HI)
    b2, _ = calc_bar_ratio(img, BAR2_CURRENT, BAR2_COLOR_LO, BAR2_COLOR_HI)

    print(f"\n현재 bot.py 설정으로 측정한 BAR 비율:")
    print(f"  BAR1 ({BAR1_CURRENT}): {b1:.1%}")
    print(f"  BAR2 ({BAR2_CURRENT}): {b2:.1%}")

    if b1 == 0.0 and b2 == 0.0:
        print("\n  ❌ 둘 다 0% → 좌표가 틀렸습니다!")
        print("  → 게임을 실행하고 다시 시도하거나,")
        print("  → screen_bottom.png 를 확인해서 좌표를 직접 측정하세요.")
    else:
        print("\n  ✅ 색상이 감지됨! 좌표가 맞는 것 같습니다.")

    # 스크린샷 저장
    save_debug_image(img)

    # 자동 스캔
    scan_bottom_for_bars(img)


if __name__ == "__main__":
    main()
