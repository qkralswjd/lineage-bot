══════════════════════════════════════════════════════════════
  Click AI Bot (Raspberry Pi Pico HID)
══════════════════════════════════════════════════════════════

■ 동작 방식
  - 좌클릭 한 번으로 이동 및 동작 실행
  - 방향키 이동 없음, 우클릭 없음
  - 상태 바 감지 → 임계값 이하 시 F키 자동 입력 (F9/F10)

■ 동작 원리
  PC 화면 캡처 → AI 예측(어디를 클릭할지)
  → Pico로 시리얼 명령 전송
  → Pico가 USB HID로 마우스 좌클릭 실행
  → OS는 하드웨어 입력으로 인식

■ 폴더 구조
  click_ai_bot/
  ├── pc/
  │   ├── collect_data.py   ← 1단계: 직접 조작하며 데이터 수집
  │   ├── train_model.py    ← 2단계: AI 모델 학습
  │   ├── bot.py            ← 3단계: 봇 실행
  │   └── pico_serial.py    ← Pico 통신 모듈
  ├── pico/
  │   ├── boot.py           → Pico에 복사 (HID+CDC 활성화)
  │   └── code.py           → Pico에 복사 (명령 수신 실행)
  └── requirements.txt

══════════════════════════════════════════════════════════════
  STEP 0. Pico 셋업
══════════════════════════════════════════════════════════════

1. CircuitPython UF2 설치
   https://circuitpython.org/board/raspberry_pi_pico/
   → UF2 파일 다운로드 → Pico를 BOOTSEL 누른 채 USB 연결
   → RPI-RP2 드라이브에 UF2 파일 복사

2. adafruit_hid 라이브러리 설치
   https://circuitpython.org/libraries
   → adafruit-circuitpython-bundle 다운로드
   → bundle/lib/adafruit_hid/ 폴더를 Pico의 /lib/ 에 복사

3. Pico에 코드 복사
   pico/boot.py → Pico 루트 /boot.py
   pico/code.py → Pico 루트 /code.py

4. Pico USB 재연결 (boot.py 적용)
   → 장치관리자에서 COM 포트 번호 확인 (예: COM3)

══════════════════════════════════════════════════════════════
  STEP 1. PC 환경 셋업
══════════════════════════════════════════════════════════════

  pip install -r requirements.txt

  PyTorch GPU 버전 (권장):
  → https://pytorch.org/get-started/locally/ 에서 CUDA 버전 확인 후 설치

══════════════════════════════════════════════════════════════
  STEP 2. 데이터 수집
══════════════════════════════════════════════════════════════

  cd pc
  python collect_data.py

  - collect_data.py 상단 설정 수정 필요:
    SCREEN_X, SCREEN_Y, SCREEN_WIDTH, SCREEN_HEIGHT  ← 캡처 영역 위치/크기
    BAR1, BAR2                                        ← 상태 바 픽셀 좌표

  - "준비됐나요? y/n" 확인 후 녹화 시작
  - 직접 조작 (좌클릭으로 이동/동작)
  - I/K/C/P/M 키: 창 열릴 때 일시정지 (토글)
  - ESC 키: 즉시 일시정지 (원샷)
  - Q 키: 저장 후 종료
  - 목표: 최소 5,000프레임 (약 10분)
  - 저장 위치: datasets/capture/data_1.npy, data_2.npy ...

══════════════════════════════════════════════════════════════
  STEP 3. AI 학습
══════════════════════════════════════════════════════════════

  python train_model.py
  python train_model.py --epochs 30 --batch 32

  - GPU 있으면 자동으로 CUDA 사용
  - 학습 완료: models/click_ai_best.pth
  - 학습 그래프: models/loss_curve.png

══════════════════════════════════════════════════════════════
  STEP 4. 봇 실행
══════════════════════════════════════════════════════════════

  python bot.py
  python bot.py --port COM3          ← Pico 포트 지정
  python bot.py --dry-run            ← Pico 없이 동작 테스트

  - 실행 후 5초 카운트다운
  - Ctrl+C 로 종료

■ bot.py 설정값 (상단 수정)
  SCREEN_X/Y/WIDTH/HEIGHT  ← collect_data.py 와 동일하게
  BAR1_DANGER = 0.35       ← BAR1 35% 이하면 단축키 (조정 가능)
  BAR2_DANGER = 0.20       ← BAR2 20% 이하면 단축키
  BAR1_KEY = "F9"          ← 상태 바1 단축키
  BAR2_KEY = "F10"         ← 상태 바2 단축키
  CLICK_THRESH = 0.5       ← AI 클릭 확률 임계값

══════════════════════════════════════════════════════════════
  상태 바 좌표 찾는 방법
══════════════════════════════════════════════════════════════

  python -c "
  import mss, cv2, numpy as np
  with mss.mss() as s:
      img = np.array(s.grab(s.monitors[1]))
      cv2.imwrite('screen.png', cv2.cvtColor(img, cv2.COLOR_BGRA2BGR))
  print('screen.png 저장됨')
  "
  → screen.png를 이미지 편집기에서 열고
    상태 바 좌상단 픽셀 좌표와 가로/세로 크기 측정

══════════════════════════════════════════════════════════════
  주의사항
══════════════════════════════════════════════════════════════

  ※ 이 프로젝트는 학습/연구 목적입니다.
  ※ 사용 전 해당 소프트웨어의 이용약관을 확인하세요.
  ※ Pico HID 방식은 USB 하드웨어 입력으로 처리됩니다.
