"""
train_model.py - 화면 클릭 AI 학습
========================================
collect_data.py로 수집한 데이터로 모델을 학습합니다.

모델 출력 (3개):
  [0] mouse_x  : 클릭할 X 좌표 (0~1 정규화)
  [1] mouse_y  : 클릭할 Y 좌표 (0~1 정규화)
  [2] do_click : 클릭 여부 로짓 (sigmoid 후 0.5 초과 = 클릭)

학습 완료 후 저장:
  models/click_ai_best.pth   ← 검증 손실 최저 모델
  models/click_ai_final.pth  ← 마지막 에폭 모델
  models/loss_curve.png      ← 학습 그래프 (matplotlib)

사용법:
  python train_model.py
  python train_model.py --epochs 30 --batch 32
"""

import argparse
import time
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader, random_split
    TORCH_OK = True
except ImportError:
    TORCH_OK = False
    print("[오류] PyTorch 없음: pip install torch torchvision")

try:
    import torchvision.models as tvm
    TV_OK = True
except ImportError:
    TV_OK = False

try:
    import matplotlib
    matplotlib.use("Agg")   # GUI 없이 파일 저장
    import matplotlib.pyplot as plt
    MPL_OK = True
except ImportError:
    MPL_OK = False

# ══════════════════════════════════════════════════════
#  설정
# ══════════════════════════════════════════════════════

DATA_DIR     = Path("datasets/capture")
MODEL_DIR    = Path("models")
MODEL_NAME   = "click_ai"
TRAIN_WIDTH  = 480
TRAIN_HEIGHT = 270
NUM_OUT      = 3

DEFAULT_EPOCHS = 20
DEFAULT_BATCH  = 16
DEFAULT_LR     = 1e-4
VAL_RATIO      = 0.1


# ══════════════════════════════════════════════════════
#  데이터셋
# ══════════════════════════════════════════════════════

class ClickDataset(Dataset):
    def __init__(self, data_dir: Path):
        self.frames  = []
        self.actions = []

        files = sorted(data_dir.glob("data_*.npy"))
        if not files:
            raise FileNotFoundError(
                f"데이터 없음: {data_dir}\n"
                "먼저 collect_data.py 로 데이터를 수집하세요.")

        print(f"  파일 {len(files)}개 로드 중...")
        for f in files:
            try:
                d = np.load(f, allow_pickle=True).item()
                self.frames.append(d["frames"])
                self.actions.append(d["actions"])
            except Exception as e:
                print(f"  [경고] {f.name} 스킵: {e}")

        if not self.frames:
            raise ValueError("유효한 데이터 없음")

        self.frames  = np.concatenate(self.frames,  axis=0)
        self.actions = np.concatenate(self.actions, axis=0)

        click_ratio = self.actions[:, 2].mean()
        print(f"  총 {len(self.frames):,}프레임  "
              f"클릭:{click_ratio:.1%}  비클릭:{1-click_ratio:.1%}")

        if click_ratio < 0.05:
            print("  [경고] 클릭 비율이 너무 낮습니다! "
                  "collect_data.py의 NON_CLICK_SAVE_RATIO를 낮추세요.")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        img = torch.from_numpy(
            self.frames[idx].astype(np.float32) / 255.0
        ).permute(2, 0, 1)
        act = torch.from_numpy(self.actions[idx])
        return img, act


# ══════════════════════════════════════════════════════
#  모델
# ══════════════════════════════════════════════════════

class ClickAI(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()

        if TV_OK:
            w = "IMAGENET1K_V1" if pretrained else None
            backbone = tvm.efficientnet_b0(weights=w)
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
#  손실 함수
# ══════════════════════════════════════════════════════

class ClickLoss(nn.Module):
    def __init__(self, mouse_w: float = 5.0, pos_weight: float = 3.0):
        super().__init__()
        self.mouse_w = mouse_w
        self.bce     = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight])
        )

    def forward(self, pred, target):
        p_xy    = pred[:, :2]
        p_click = pred[:, 2:3]
        t_xy    = target[:, :2]
        t_click = target[:, 2:3]

        # 클릭한 프레임만 마우스 위치 손실 계산
        click_mask = (t_click > 0.5).float()
        mouse_loss = (((p_xy - t_xy) ** 2).mean(dim=1, keepdim=True)
                      * click_mask).mean()
        click_loss = self.bce(p_click, t_click.to(p_click.device))

        total = self.mouse_w * mouse_loss + click_loss
        return total, mouse_loss, click_loss


# ══════════════════════════════════════════════════════
#  Loss 그래프 저장
# ══════════════════════════════════════════════════════

def save_loss_graph(train_losses: list, val_losses: list,
                    mouse_losses: list, click_losses: list,
                    save_path: Path):
    """학습 loss 곡선을 PNG로 저장"""
    if not MPL_OK:
        print("  [경고] matplotlib 없음 → pip install matplotlib")
        return

    epochs = list(range(1, len(train_losses) + 1))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Click AI Training Loss", fontsize=13)

    # 전체 Loss
    axes[0].plot(epochs, train_losses, label="Train",  color="steelblue")
    axes[0].plot(epochs, val_losses,   label="Val",    color="tomato",
                 linestyle="--")
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 마우스 위치 Loss
    axes[1].plot(epochs, mouse_losses, color="mediumseagreen")
    axes[1].set_title("Mouse Position Loss (MSE)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)

    # 클릭 여부 Loss
    axes[2].plot(epochs, click_losses, color="mediumpurple")
    axes[2].set_title("Click Loss (BCE)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Loss")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"  📊 그래프 저장: {save_path}")


# ══════════════════════════════════════════════════════
#  학습
# ══════════════════════════════════════════════════════

def train(epochs: int = DEFAULT_EPOCHS,
          batch:  int = DEFAULT_BATCH,
          lr:   float = DEFAULT_LR):

    if not TORCH_OK:
        print("[오류] PyTorch 없음")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ── 데이터 ──────────────────────────────────────
    print("\n[1] 데이터 로드")
    try:
        dataset = ClickDataset(DATA_DIR)
    except (FileNotFoundError, ValueError) as e:
        print(f"  오류: {e}")
        return

    n_val   = max(1, int(len(dataset) * VAL_RATIO))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=batch,
                              shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch,
                              shuffle=False, num_workers=0, pin_memory=True)
    print(f"  학습: {n_train:,}  검증: {n_val:,}")

    # ── 모델 ────────────────────────────────────────
    print("\n[2] 모델 초기화")
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = ClickAI(pretrained=True).to(device)
    criterion = ClickLoss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr * 10,
        steps_per_epoch=len(train_loader), epochs=epochs
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  디바이스: {device}  파라미터: {n_params:,}")

    # ── Loss 기록 ────────────────────────────────────
    hist = {"train": [], "val": [], "mouse": [], "click": []}

    # ── 에폭 루프 ────────────────────────────────────
    print(f"\n[3] 학습 시작 ({epochs} 에폭)\n" + "─" * 54)
    best_val = float("inf")

    for ep in range(1, epochs + 1):
        # train
        model.train()
        t_loss = m_loss = c_loss = 0.0
        t0 = time.time()

        for imgs, acts in train_loader:
            imgs, acts = imgs.to(device), acts.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss, ml, cl = criterion(out, acts)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            t_loss += loss.item()
            m_loss += ml.item()
            c_loss += cl.item()

        # val
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for imgs, acts in val_loader:
                imgs, acts = imgs.to(device), acts.to(device)
                out = model(imgs)
                loss, _, _ = criterion(out, acts)
                v_loss += loss.item()

        avg_t = t_loss / len(train_loader)
        avg_v = v_loss / len(val_loader)
        avg_m = m_loss / len(train_loader)
        avg_c = c_loss / len(train_loader)
        elapsed = time.time() - t0

        hist["train"].append(avg_t)
        hist["val"].append(avg_v)
        hist["mouse"].append(avg_m)
        hist["click"].append(avg_c)

        star = ""
        if avg_v < best_val:
            best_val = avg_v
            _save_model(model, optimizer, ep, avg_v,
                        MODEL_DIR / f"{MODEL_NAME}_best.pth")
            star = " ★ best"

        print(f"  에폭 {ep:3d}/{epochs}  "
              f"train={avg_t:.4f}  val={avg_v:.4f}  "
              f"mouse={avg_m:.4f}  click={avg_c:.4f}  "
              f"({elapsed:.1f}s){star}")

        # 5에폭마다 그래프 중간 저장
        if ep % 5 == 0:
            save_loss_graph(hist["train"], hist["val"],
                            hist["mouse"], hist["click"],
                            MODEL_DIR / "loss_curve.png")

    # ── 최종 저장 ────────────────────────────────────
    _save_model(model, optimizer, epochs, avg_v,
                MODEL_DIR / f"{MODEL_NAME}_final.pth")

    save_loss_graph(hist["train"], hist["val"],
                    hist["mouse"], hist["click"],
                    MODEL_DIR / "loss_curve.png")

    print("\n" + "─" * 54)
    print("✅ 학습 완료!")
    print(f"  최고 모델  : models/{MODEL_NAME}_best.pth")
    print(f"  최종 모델  : models/{MODEL_NAME}_final.pth")
    print(f"  Loss 그래프: models/loss_curve.png")
    print()
    print("  ※ loss_curve.png 에서 그래프를 확인하세요.")
    print("    train/val 이 같이 내려가면 정상 학습 중")
    print("    val 만 올라가면 과적합 → 데이터 더 수집 필요")


def _save_model(model, optimizer, epoch, val_loss, path: Path):
    torch.save({
        "epoch":       epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "val_loss":    val_loss,
        "num_out":     NUM_OUT,
        "img_w":       TRAIN_WIDTH,
        "img_h":       TRAIN_HEIGHT,
    }, path)


# ══════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Click AI 학습")
    parser.add_argument("--epochs", type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--batch",  type=int,   default=DEFAULT_BATCH)
    parser.add_argument("--lr",     type=float, default=DEFAULT_LR)
    args = parser.parse_args()
    train(args.epochs, args.batch, args.lr)


if __name__ == "__main__":
    main()
