import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18

import torchaudio
from transformers import AutoModel, Wav2Vec2Config, Wav2Vec2Model


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class DummyConfig:
    num_samples: int = 32
    sample_rate: int = 16000
    duration_sec: int = 5

    @property
    def num_audio_points(self) -> int:
        return self.sample_rate * self.duration_sec


class DummyAudioRegressionDataset(Dataset):
    """生成模拟音频和0-100连续标签的Dataset。"""

    def __init__(self, cfg: DummyConfig) -> None:
        self.cfg = cfg
        self.waveforms = torch.randn(cfg.num_samples, 1, cfg.num_audio_points)
        self.labels = torch.rand(cfg.num_samples) * 100.0

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.waveforms[idx], self.labels[idx]


def build_dataloader(cfg: DummyConfig, batch_size: int = 4) -> DataLoader:
    dataset = DummyAudioRegressionDataset(cfg)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


# -----------------------------
# 第一梯队：传统声学 Baseline
# -----------------------------
def extract_mfcc_features(
    waveforms: torch.Tensor,
    sample_rate: int,
    n_mfcc: int = 20,
) -> np.ndarray:
    """
    waveforms: [B, 1, T]
    return: [B, n_mfcc]
    """
    mfcc_transform = torchaudio.transforms.MFCC(
        sample_rate=sample_rate,
        n_mfcc=n_mfcc,
        melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 64},
    )
    with torch.no_grad():
        mfcc = mfcc_transform(waveforms)  # [B, 1, n_mfcc, time]
        mfcc = mfcc.mean(dim=-1).squeeze(1)  # [B, n_mfcc]
    return mfcc.cpu().numpy()


def compute_pearsonr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.std() < 1e-8 or y_pred.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def run_sklearn_baseline(dataset: DummyAudioRegressionDataset, epochs: int = 5) -> List[float]:
    all_x: List[np.ndarray] = []
    all_y: List[np.ndarray] = []

    for i in range(len(dataset)):
        waveform, label = dataset[i]
        feat = extract_mfcc_features(
            waveforms=waveform.unsqueeze(0),
            sample_rate=dataset.cfg.sample_rate,
        )
        all_x.append(feat[0])
        all_y.append(np.array(label.item(), dtype=np.float32))

    X = np.stack(all_x, axis=0)
    y = np.array(all_y, dtype=np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=20,
                    warm_start=True,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    epoch_losses: List[float] = []
    for epoch in range(epochs):
        # 逐步增加树数量，形成可观测的“epoch loss”。
        model.named_steps["rf"].set_params(n_estimators=20 * (epoch + 1))
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        train_mse = mean_squared_error(y_train, train_pred)
        epoch_losses.append(float(train_mse))
        print(f"  Epoch {epoch + 1}/{epochs} - Train MSE: {train_mse:.4f}")

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    pearson_r = compute_pearsonr(y_test, y_pred)

    print("[Tier-1 | Scikit-Learn]")
    print(f"  X shape: {X.shape}, y shape: {y.shape}")
    print(f"  Test MSE: {mse:.4f}")
    print(f"  Pearson r: {pearson_r:.4f}")
    return epoch_losses


# -----------------------------
# 第二梯队：基础深度学习 Baseline
# -----------------------------
class MelResNetRegressor(nn.Module):
    def __init__(self, sample_rate: int, n_mels: int = 128) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=320,
            n_mels=n_mels,
        )
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power")

        self.backbone = resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: [B, 1, T]
        x = self.mel(waveform)  # [B, 1, n_mels, time]
        x = self.db(x)
        pred = self.backbone(x)  # [B, 1]
        return pred.squeeze(-1)  # [B]


def train_torch_epochs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    max_steps_per_epoch: int = 2,
) -> List[float]:
    model.train()

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epoch_losses: List[float] = []
    for epoch in range(epochs):
        running_loss = 0.0
        steps = 0
        for step, (waveforms, labels) in enumerate(loader):
            waveforms = waveforms.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            preds = model(waveforms)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            steps += 1
            if max_steps_per_epoch > 0 and (step + 1) >= max_steps_per_epoch:
                break

        avg_loss = running_loss / max(steps, 1)
        epoch_losses.append(avg_loss)
        print(f"  Epoch {epoch + 1}/{epochs} - Train Loss: {avg_loss:.4f}")

    return epoch_losses


# -----------------------------
# 第三梯队：预训练大模型 Baseline
# -----------------------------
class FrozenHFRegressor(nn.Module):
    def __init__(self, model_name: str = "facebook/wav2vec2-base") -> None:
        super().__init__()
        self.model_name = model_name
        self.backbone = self._load_backbone(model_name)

        for p in self.backbone.parameters():
            p.requires_grad = False

        hidden_size = self.backbone.config.hidden_size
        self.reg_head = nn.Linear(hidden_size, 1)

    @staticmethod
    def _load_backbone(model_name: str) -> nn.Module:
        try:
            backbone = AutoModel.from_pretrained(model_name)
            print(f"[Tier-3] Loaded pretrained model: {model_name}")
            return backbone
        except Exception as e:
            print(f"[Tier-3] Warning: failed to load pretrained model ({e})")
            print("[Tier-3] Fallback to a randomly initialized tiny Wav2Vec2Config for demo run.")
            tiny_cfg = Wav2Vec2Config(
                hidden_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=256,
                conv_dim=(64, 64, 64),
                conv_stride=(5, 2, 2),
                conv_kernel=(10, 3, 3),
            )
            return Wav2Vec2Model(tiny_cfg)

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        # input_values: [B, T]
        with torch.no_grad():
            outputs = self.backbone(input_values=input_values)
        hidden_states = outputs.last_hidden_state  # [B, time, hidden]
        pooled = hidden_states.mean(dim=1)  # mean pooling over time
        pred = self.reg_head(pooled)  # [B, 1]
        return pred.squeeze(-1)


def train_hf_epochs(
    model: FrozenHFRegressor,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    max_steps_per_epoch: int = 1,
) -> List[float]:
    model.train()

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.reg_head.parameters(), lr=1e-3)

    epoch_losses: List[float] = []
    for epoch in range(epochs):
        running_loss = 0.0
        steps = 0
        for step, (waveforms, labels) in enumerate(loader):
            # HF wav2vec2 expects [B, T]
            input_values = waveforms.squeeze(1).to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            preds = model(input_values)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            steps += 1
            if max_steps_per_epoch > 0 and (step + 1) >= max_steps_per_epoch:
                break

        avg_loss = running_loss / max(steps, 1)
        epoch_losses.append(avg_loss)
        print(f"  Epoch {epoch + 1}/{epochs} - Train Loss: {avg_loss:.4f}")

    return epoch_losses


def plot_loss_curves(losses: Dict[str, List[float]], save_path: str) -> None:
    plt.figure(figsize=(8, 5))
    for name, curve in losses.items():
        epochs = list(range(1, len(curve) + 1))
        plt.plot(epochs, curve, marker="o", linewidth=2, label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Audio Regression Baselines: Training Loss Curves")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()

if __name__ == "__main__":
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = DummyConfig(num_samples=20, sample_rate=16000, duration_sec=5)
    loader = build_dataloader(cfg, batch_size=4)
    dataset = loader.dataset

    print("=" * 72)
    print("Dummy Data Check")
    sample_wav, sample_label = dataset[0]
    print(f"waveform shape: {tuple(sample_wav.shape)} (expect: (1, 80000))")
    print(f"label value: {float(sample_label):.4f} (expect: 0~100)")

    print("=" * 72)
    epochs = 5
    tier1_losses = run_sklearn_baseline(dataset, epochs=epochs)

    print("=" * 72)
    print("[Tier-2 | PyTorch Mel + ResNet18]")
    dl_model = MelResNetRegressor(sample_rate=cfg.sample_rate).to(device)
    tier2_losses = train_torch_epochs(
        dl_model,
        loader,
        device,
        epochs=epochs,
        max_steps_per_epoch=2,
    )
    print(f"  Final epoch loss: {tier2_losses[-1]:.4f}")

    print("=" * 72)
    print("[Tier-3 | Frozen HuggingFace Backbone + Linear Head]")
    hf_model = FrozenHFRegressor(model_name="facebook/wav2vec2-base").to(device)
    tier3_losses = train_hf_epochs(
        hf_model,
        loader,
        device,
        epochs=epochs,
        max_steps_per_epoch=1,
    )

    trainable_params = sum(p.numel() for p in hf_model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in hf_model.parameters() if not p.requires_grad)

    print(f"  Final epoch loss: {tier3_losses[-1]:.4f}")
    print(f"  Trainable params (should be head only): {trainable_params}")
    print(f"  Frozen params (backbone): {frozen_params}")

    plot_path = os.path.join(os.path.dirname(__file__), "baseline_loss_curves.png")
    plot_loss_curves(
        {
            "Tier-1 RF(MFCC)": tier1_losses,
            "Tier-2 Mel+ResNet18": tier2_losses,
            "Tier-3 Frozen Wav2Vec2": tier3_losses,
        },
        save_path=plot_path,
    )
    print(f"Loss curve figure saved to: {plot_path}")

    print("=" * 72)
    print("All three baseline tiers ran through successfully on dummy data.")
