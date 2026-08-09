"""
pico_serial.py - Pico HID 통신 모듈
=====================================

핵심 개념:
  Pico HID = 상대 이동(delta)만 가능
  → pyautogui.position() 으로 현재 커서 위치를 읽고
  → 목표 좌표까지의 delta를 계산해서 Pico로 전송
  → 이동 완료 후 pyautogui.position() 재확인으로 오차 보정
  → 그 다음 클릭

주요 함수:
  connect(port)                     Pico 연결
  mouse_move_to(x, y)               절대 좌표로 커서 이동
  mouse_move_to_and_click(x, y)     이동 + 좌클릭 한번에
  mouse_click("LEFT")               클릭만
  _send("TAP:F9")                   단축키 탭 입력
"""

import time
import threading
import logging

import serial
import serial.tools.list_ports

# ── pyautogui: 현재 커서 위치 읽기 전용 ──────────────────
try:
    import pyautogui
    pyautogui.FAILSAFE = False   # 모서리 이동시 예외 방지
    _HAS_PYAUTOGUI = True
except ImportError:
    _HAS_PYAUTOGUI = False

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ── F키 상수 ─────────────────────────────────────────────
F1  = "F1";  F2  = "F2";  F3  = "F3"
F4  = "F4";  F5  = "F5";  F6  = "F6"
F7  = "F7";  F8  = "F8"
F9  = "F9"
F10 = "F10"
F11 = "F11";  F12 = "F12"
ESC = "ESC";  ENTER = "ENTER"

# ── 전역 시리얼 ──────────────────────────────────────────
_pico: serial.Serial = None
_lock = threading.Lock()

# ── 커서 위치 추적 ───────────────────────────────────────
# Pico가 실제로 커서를 움직인 위치를 여기에 기록
_cur_x: int = 0
_cur_y: int = 0
_cur_lock = threading.Lock()


# ════════════════════════════════════════════════════════
#  연결 관리
# ════════════════════════════════════════════════════════

def find_pico_port() -> str:
    """CircuitPython Pico COM 포트 자동 감지"""
    for p in serial.tools.list_ports.comports():
        desc = p.description or ""
        if any(k in desc for k in ["CircuitPython", "Pico", "USB Serial"]):
            logger.info(f"Pico 발견: {p.device} ({desc})")
            return p.device
    # 자동 감지 실패 → COM 포트 중 첫 번째 시도
    for p in serial.tools.list_ports.comports():
        if "COM" in p.device:
            logger.warning(f"자동 감지 실패, 시도: {p.device}")
            return p.device
    raise RuntimeError("Pico를 찾을 수 없음. USB 연결 확인하세요.")


def connect(port: str = None, baudrate: int = 9600) -> bool:
    """Pico 시리얼 연결"""
    global _pico, _cur_x, _cur_y
    try:
        if port is None:
            port = find_pico_port()
        _pico = serial.Serial(port, baudrate=baudrate, timeout=1.0)
        time.sleep(1.5)   # Pico 부팅 대기
        _pico.write(b"PING\n")
        time.sleep(0.1)

        # 초기 커서 위치 동기화
        _sync_cursor()

        logger.info(f"Pico 연결 성공: {port} @ {baudrate}bps")
        return True
    except Exception as e:
        logger.error(f"Pico 연결 실패: {e}")
        return False


def disconnect():
    """Pico 연결 해제"""
    global _pico
    if _pico and _pico.is_open:
        release_all()
        time.sleep(0.1)
        _pico.close()
        logger.info("Pico 연결 해제")


# ════════════════════════════════════════════════════════
#  내부 전송
# ════════════════════════════════════════════════════════

def _send(command: str):
    """시리얼 명령 전송"""
    with _lock:
        if _pico and _pico.is_open:
            try:
                _pico.write(f"{command}\n".encode("utf-8"))
            except Exception as e:
                logger.error(f"전송 실패: {e}")
        else:
            logger.debug(f"[DRY] {command}")


# ════════════════════════════════════════════════════════
#  커서 위치 동기화
# ════════════════════════════════════════════════════════

def _sync_cursor():
    """
    pyautogui.position() 으로 실제 커서 위치를 읽어서
    내부 추적 변수(_cur_x, _cur_y)를 동기화.

    Pico가 커서를 움직인 직후엔 OS가 반영하는 데
    수 ms 딜레이가 있으므로 재시도 루프를 사용.
    """
    global _cur_x, _cur_y
    if not _HAS_PYAUTOGUI:
        return

    # 최대 5번 재시도 (OS HID 처리 딜레이 대기)
    for _ in range(5):
        try:
            pos = pyautogui.position()
            with _cur_lock:
                _cur_x = pos.x
                _cur_y = pos.y
            return
        except Exception:
            time.sleep(0.01)


def _get_cur() -> tuple:
    with _cur_lock:
        return _cur_x, _cur_y


def _set_cur(x: int, y: int):
    global _cur_x, _cur_y
    with _cur_lock:
        _cur_x = x
        _cur_y = y


# ════════════════════════════════════════════════════════
#  키보드
# ════════════════════════════════════════════════════════

def PressKey(key: str):   _send(f"PRESS:{key}")
def ReleaseKey(key: str): _send(f"RELEASE:{key}")
def release_all():        _send("RELEASE_ALL")

def tap_key(key: str):
    """키 탭 (누르고 즉시 뗌)"""
    _send(f"TAP:{key}")


# ════════════════════════════════════════════════════════
#  마우스 기본
# ════════════════════════════════════════════════════════

def mouse_move(dx: int, dy: int):
    """상대 이동 (내부용)"""
    _send(f"MOUSE_MOVE:{dx},{dy}")


def mouse_click(button: str = "LEFT"):
    _send(f"MOUSE_CLICK:{button}")


def mouse_press(button: str = "LEFT"):
    _send(f"MOUSE_PRESS:{button}")


def mouse_release(button: str = "LEFT"):
    _send(f"MOUSE_RELEASE:{button}")


def mouse_scroll(amount: int):
    _send(f"MOUSE_SCROLL:{amount}")


# ════════════════════════════════════════════════════════
#  절대 좌표 이동
# ════════════════════════════════════════════════════════

# Pico HID 최대 단위 이동 (USB HID 스펙: -127 ~ 127)
_MAX_STEP = 100   # 127보다 약간 작게 잡아야 안정적

# 이동 완료 후 커서 위치 재확인까지 대기 시간 (ms)
_MOVE_SETTLE_MS = 20


def mouse_move_to(abs_x: int, abs_y: int):
    """
    화면 절대 좌표로 커서 이동

    동작 순서:
      1. pyautogui.position() 으로 현재 커서 위치 읽기
      2. 목표까지의 delta 계산
      3. delta를 _MAX_STEP 단위로 쪼개서 Pico에 전송
      4. 이동 완료 후 pyautogui.position() 재확인
      5. 오차 있으면 보정 재전송

    Args:
        abs_x: 화면 절대 X (모니터 전체 기준)
        abs_y: 화면 절대 Y
    """
    # ── Step 1: 현재 커서 위치 읽기 ──────────────────
    _sync_cursor()
    cur_x, cur_y = _get_cur()

    # ── Step 2: delta 계산 ────────────────────────────
    dx = abs_x - cur_x
    dy = abs_y - cur_y

    if abs(dx) <= 1 and abs(dy) <= 1:
        # 이미 목표 위치에 있음
        return

    # ── Step 3: 단계 나눠서 전송 ─────────────────────
    # delta가 크면 _MAX_STEP 단위로 쪼개서 보냄
    # 예: dx=300 → 100, 100, 100 으로 3번 전송
    remaining_x = dx
    remaining_y = dy

    while abs(remaining_x) > 0 or abs(remaining_y) > 0:
        step_x = max(-_MAX_STEP, min(_MAX_STEP, remaining_x))
        step_y = max(-_MAX_STEP, min(_MAX_STEP, remaining_y))
        _send(f"MOUSE_MOVE:{step_x},{step_y}")
        remaining_x -= step_x
        remaining_y -= step_y
        if abs(remaining_x) > 0 or abs(remaining_y) > 0:
            time.sleep(0.005)   # 연속 전송 간 딜레이

    # ── Step 4: Pico 처리 완료 대기 ──────────────────
    # Pico가 HID 이동을 OS에 보고하고 OS가 커서 위치를
    # 업데이트하는 데 약간의 시간 필요
    time.sleep(_MOVE_SETTLE_MS / 1000.0)

    # ── Step 5: 실제 위치 재확인 + 오차 보정 ─────────
    if _HAS_PYAUTOGUI:
        try:
            actual = pyautogui.position()
            err_x  = abs_x - actual.x
            err_y  = abs_y - actual.y

            # 오차 3px 이상이면 보정 재전송
            if abs(err_x) > 3 or abs(err_y) > 3:
                _send(f"MOUSE_MOVE:{err_x},{err_y}")
                time.sleep(_MOVE_SETTLE_MS / 1000.0)
                # 최종 위치 재읽기
                actual = pyautogui.position()

            _set_cur(actual.x, actual.y)
        except Exception:
            _set_cur(abs_x, abs_y)
    else:
        _set_cur(abs_x, abs_y)


def mouse_move_to_and_click(abs_x: int, abs_y: int,
                             button: str = "LEFT"):
    """
    절대 좌표로 이동 후 좌클릭

    이동 완료 확인 후 클릭하므로 엉뚱한 곳 클릭 방지.
    """
    mouse_move_to(abs_x, abs_y)
    # 이동 완료 확인 후 클릭
    time.sleep(0.01)
    mouse_click(button)


# ════════════════════════════════════════════════════════
#  테스트
# ════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=== Pico 절대좌표 이동 테스트 ===")
    if not _HAS_PYAUTOGUI:
        print("[경고] pyautogui 없음 → pip install pyautogui")
        print("  pyautogui 없으면 커서 위치 보정 불가!")

    if connect():
        print("3초 후 화면 중앙 클릭 테스트...")
        time.sleep(3)
        # 1920x1080 기준 화면 중앙
        mouse_move_to_and_click(960, 540)
        print(f"완료! 커서 위치: {_get_cur()}")
        disconnect()
    else:
        print("Pico 연결 실패")
