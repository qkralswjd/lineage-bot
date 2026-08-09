"""
code.py - Raspberry Pi Pico CircuitPython HID 명령 수신기
----------------------------------------------------------
PC로부터 시리얼 명령을 받아 HID 키보드/마우스로 실행

설치 방법:
1. Pico에 CircuitPython UF2 설치 (circuitpython.org → Raspberry Pi Pico)
2. 이 파일을 Pico 루트에 code.py로 저장
3. boot.py도 Pico 루트에 저장 (USB 재연결 후 적용)
4. lib/ 폴더에 adafruit_hid 번들 복사

필요 라이브러리 (https://circuitpython.org/libraries):
- adafruit_hid/keyboard.mpy
- adafruit_hid/keycode.mpy
- adafruit_hid/mouse.mpy
"""

import usb_hid
import usb_cdc
import time
import board
import digitalio

from adafruit_hid.keyboard import Keyboard
from adafruit_hid.keycode import Keycode
from adafruit_hid.mouse import Mouse

# ──────────────────────────────────────────
#  HID 초기화
# ──────────────────────────────────────────
kbd   = Keyboard(usb_hid.devices)
mouse = Mouse(usb_hid.devices)

# ──────────────────────────────────────────
#  키 코드 매핑
# ──────────────────────────────────────────
KEY_MAP = {
    # 알파벳
    "W":      Keycode.W,
    "A":      Keycode.A,
    "S":      Keycode.S,
    "D":      Keycode.D,
    "T":      Keycode.T,
    "Q":      Keycode.Q,
    "E":      Keycode.E,
    "R":      Keycode.R,
    "F":      Keycode.F,
    "G":      Keycode.G,
    "I":      Keycode.I,
    "P":      Keycode.P,
    "Z":      Keycode.Z,
    "X":      Keycode.X,
    "C":      Keycode.C,
    # 특수키
    "SPACE":  Keycode.SPACEBAR,
    "SHIFT":  Keycode.LEFT_SHIFT,
    "CTRL":   Keycode.LEFT_CONTROL,
    "ALT":    Keycode.LEFT_ALT,
    "TAB":    Keycode.TAB,
    "ESC":    Keycode.ESCAPE,
    "ENTER":  Keycode.ENTER,
    "DEL":    Keycode.DELETE,
    # 방향키
    "UP":     Keycode.UP_ARROW,
    "DOWN":   Keycode.DOWN_ARROW,
    "LEFT":   Keycode.LEFT_ARROW,
    "RIGHT":  Keycode.RIGHT_ARROW,
    # 숫자키
    "1":      Keycode.ONE,
    "2":      Keycode.TWO,
    "3":      Keycode.THREE,
    "4":      Keycode.FOUR,
    "5":      Keycode.FIVE,
    "6":      Keycode.SIX,
    "7":      Keycode.SEVEN,
    "8":      Keycode.EIGHT,
    "9":      Keycode.NINE,
    "0":      Keycode.ZERO,
    # F키 (단축키)
    "F1":     Keycode.F1,
    "F2":     Keycode.F2,
    "F3":     Keycode.F3,
    "F4":     Keycode.F4,
    "F5":     Keycode.F5,
    "F6":     Keycode.F6,
    "F7":     Keycode.F7,
    "F8":     Keycode.F8,
    "F9":     Keycode.F9,
    "F10":    Keycode.F10,
    "F11":    Keycode.F11,
    "F12":    Keycode.F12,
}

MOUSE_BUTTON_MAP = {
    "LEFT":   Mouse.LEFT_BUTTON,
    "RIGHT":  Mouse.RIGHT_BUTTON,
    "MIDDLE": Mouse.MIDDLE_BUTTON,
}

# 현재 눌린 키 추적
_pressed_keys = set()


# ──────────────────────────────────────────
#  키보드 제어
# ──────────────────────────────────────────

def press_key(key_str: str):
    """키 누르기"""
    key_str = key_str.strip().upper()
    keycode = KEY_MAP.get(key_str)
    if keycode and key_str not in _pressed_keys:
        try:
            kbd.press(keycode)
            _pressed_keys.add(key_str)
        except Exception:
            pass


def release_key(key_str: str):
    """키 떼기"""
    key_str = key_str.strip().upper()
    keycode = KEY_MAP.get(key_str)
    if keycode and key_str in _pressed_keys:
        try:
            kbd.release(keycode)
            _pressed_keys.discard(key_str)
        except Exception:
            pass


def tap_key(key_str: str, hold_ms: int = 50):
    """키 탭 (누르고 바로 뗌)"""
    key_str = key_str.strip().upper()
    keycode = KEY_MAP.get(key_str)
    if keycode:
        try:
            kbd.press(keycode)
            time.sleep(hold_ms / 1000.0)
            kbd.release(keycode)
            _pressed_keys.discard(key_str)
        except Exception:
            pass


def release_all_keys():
    """모든 키 해제"""
    try:
        kbd.release_all()
        _pressed_keys.clear()
    except Exception:
        pass


# ──────────────────────────────────────────
#  마우스 제어
# ──────────────────────────────────────────

def handle_mouse_move(args_str: str):
    """
    마우스 상대 이동: 'x,y' 형식
    PC(pico_serial.py)에서 이미 100 단위로 쪼개서 보내지만
    혹시 큰 값이 와도 안전하게 처리.
    """
    try:
        parts = args_str.split(",")
        x = int(parts[0])
        y = int(parts[1])
        # USB HID 스펙: 한 번에 -127 ~ 127
        while abs(x) > 0 or abs(y) > 0:
            mx = max(-127, min(127, x))
            my = max(-127, min(127, y))
            mouse.move(mx, my)
            x -= mx
            y -= my
            if abs(x) > 0 or abs(y) > 0:
                # OS가 HID 리포트를 처리할 시간 확보
                # 너무 빠르면 중간 이동이 씹혀서 최종 위치 오차 발생
                time.sleep(0.004)
    except Exception:
        pass


def handle_mouse_click(button_str: str):
    """마우스 단일 클릭"""
    btn = MOUSE_BUTTON_MAP.get(button_str.strip().upper())
    if btn:
        try:
            mouse.click(btn)
        except Exception:
            pass


def handle_mouse_dblclick(button_str: str):
    """마우스 더블클릭"""
    btn = MOUSE_BUTTON_MAP.get(button_str.strip().upper())
    if btn:
        try:
            mouse.click(btn)
            time.sleep(0.08)
            mouse.click(btn)
        except Exception:
            pass


def handle_mouse_press(button_str: str):
    """마우스 버튼 누르기 (드래그용)"""
    btn = MOUSE_BUTTON_MAP.get(button_str.strip().upper())
    if btn:
        try:
            mouse.press(btn)
        except Exception:
            pass


def handle_mouse_release(button_str: str):
    """마우스 버튼 떼기"""
    btn = MOUSE_BUTTON_MAP.get(button_str.strip().upper())
    if btn:
        try:
            mouse.release(btn)
        except Exception:
            pass


def handle_mouse_scroll(amount_str: str):
    """마우스 스크롤 (양수=위, 음수=아래)"""
    try:
        amount = int(amount_str.strip())
        amount = max(-127, min(127, amount))
        mouse.move(wheel=amount)
    except Exception:
        pass


# ──────────────────────────────────────────
#  명령 파서
# ──────────────────────────────────────────

def process_command(line: str):
    """
    PC로부터 받은 명령 처리

    명령 프로토콜:
    ┌───────────────────────────┬──────────────────────────────┐
    │ 명령                      │ 동작                         │
    ├───────────────────────────┼──────────────────────────────┤
    │ PING                      │ PONG 응답                    │
    │ PRESS:F9                  │ F9 누르기                    │
    │ RELEASE:F9                │ F9 떼기                      │
    │ TAP:F9                    │ F9 탭 (눌렀다 뗌)            │
    │ RELEASE_ALL               │ 모든 키/버튼 해제            │
    │ MOUSE_MOVE:dx,dy          │ 마우스 상대 이동             │
    │ MOUSE_CLICK:LEFT          │ 좌클릭                       │
    │ MOUSE_CLICK:RIGHT         │ 우클릭                       │
    │ MOUSE_DBLCLICK:LEFT       │ 더블클릭                     │
    │ MOUSE_PRESS:LEFT          │ 버튼 누르기                  │
    │ MOUSE_RELEASE:LEFT        │ 버튼 떼기                    │
    │ MOUSE_SCROLL:3            │ 스크롤                       │
    └───────────────────────────┴──────────────────────────────┘
    """
    line = line.strip()
    if not line:
        return

    # PING 응답
    if line == "PING":
        usb_cdc.console.write(b"PONG\n")
        return

    # 전체 해제
    if line == "RELEASE_ALL":
        release_all_keys()
        mouse.release_all()
        return

    # 콜론 분리 명령
    if ":" in line:
        cmd, args = line.split(":", 1)
        cmd = cmd.strip().upper()

        if cmd == "PRESS":
            press_key(args)

        elif cmd == "RELEASE":
            release_key(args)

        elif cmd == "TAP":
            tap_key(args)

        elif cmd == "MOUSE_MOVE":
            handle_mouse_move(args)

        elif cmd == "MOUSE_CLICK":
            handle_mouse_click(args)

        elif cmd == "MOUSE_DBLCLICK":
            handle_mouse_dblclick(args)

        elif cmd == "MOUSE_PRESS":
            handle_mouse_press(args)

        elif cmd == "MOUSE_RELEASE":
            handle_mouse_release(args)

        elif cmd == "MOUSE_SCROLL":
            handle_mouse_scroll(args)


# ──────────────────────────────────────────
#  LED 상태 표시 헬퍼
# ──────────────────────────────────────────

led = digitalio.DigitalInOut(board.LED)
led.direction = digitalio.Direction.OUTPUT


def blink(n: int = 1, on_ms: int = 100, off_ms: int = 100):
    """LED n번 깜빡임"""
    for _ in range(n):
        led.value = True
        time.sleep(on_ms / 1000.0)
        led.value = False
        time.sleep(off_ms / 1000.0)


# ──────────────────────────────────────────
#  메인 루프
# ──────────────────────────────────────────

# 부팅 완료 신호 (3번 깜빡)
blink(3, on_ms=150, off_ms=100)

print("=== Pico HID 준비 완료 ===")
print("PC 명령 대기중...")

# 시리얼 수신 버퍼
_buf = bytearray()

while True:
    # 시리얼 데이터 수신
    if usb_cdc.console.in_waiting > 0:
        data = usb_cdc.console.read(usb_cdc.console.in_waiting)
        _buf.extend(data)

        # 줄 단위 처리
        while b"\n" in _buf:
            idx  = _buf.index(b"\n")
            line = _buf[:idx].decode("utf-8", errors="ignore")
            _buf = _buf[idx + 1:]
            process_command(line)

    # CPU 과부하 방지
    time.sleep(0.001)
