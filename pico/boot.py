"""
boot.py - Raspberry Pi Pico 부팅 설정
--------------------------------------
HID(키보드+마우스) + CDC(시리얼 통신) 동시 활성화

⚠️ 주의: 이 파일 수정 후 반드시 Pico를 재연결(USB 뽑았다 꽂기)해야 적용됩니다.

설치 순서:
1. boot.py를 Pico 루트 경로에 저장
2. code.py를 Pico 루트 경로에 저장
3. Pico USB 재연결 → boot.py 적용
4. PC에서 COM 포트 인식 확인 → pico_serial.py로 연결
"""

import usb_hid
import usb_cdc

# ── HID 장치 활성화 (키보드 + 마우스) ─────────────────
usb_hid.enable(
    (
        usb_hid.Device.KEYBOARD,   # 키보드 (단축키 F키, ESC 등)
        usb_hid.Device.MOUSE,      # 마우스 (클릭, 이동)
    )
)

# ── CDC 시리얼 활성화 (PC ↔ Pico 통신) ───────────────
# console=True : Pico가 시리얼 콘솔(COM 포트)로 잡힘
# data=False   : 데이터 전용 CDC는 비활성화 (불필요)
usb_cdc.enable(console=True, data=False)

# ※ boot.py는 CircuitPython이 시작되기 전에 실행됩니다.
#   여기서는 print()가 출력되지 않습니다.
#   실제 동작 메시지는 code.py의 메인 루프에서 출력됩니다.
