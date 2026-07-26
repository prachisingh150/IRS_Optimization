"""Evaluation utilities for trained IRS-DNN checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from config import (
    CHECKPOINT_DIR,
    DEVICE,
    NOISE_POWER,
    NUM_AP_ANTENNAS,
    SISO_RESIDUAL_PHASE_SCALE,
    TRANSMIT_POWER,
    USE_SISO_ANALYTIC_WARM_START,
)
from euler_layer import EulerLayer
from model import IRSDNN
from phase_utils import apply_siso_warm_start
from physics_layer import PhysicsLayer


def _torch_load(path: str | Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


@dataclass
class EvaluationResults:
    channel_gain: float
    received_power: float
    snr: float
    achievable_rate: float
    sum_rate: float


class Evaluator:
    def __init__(self, checkpoint_path: str | Path | None = None) -> None:
        self.device = DEVICE
        self.model = IRSDNN().to(self.device)
        self.euler_layer = EulerLayer().to(self.device)
        self.physics_layer = PhysicsLayer().to(self.device)
        self.feature_mean = None
        self.feature_std = None

        if checkpoint_path is None:
            checkpoint_path = Path(CHECKPOINT_DIR) / "best_model.pth"
        self.load_model(checkpoint_path)

    def load_model(self, checkpoint_path: str | Path) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = _torch_load(checkpoint_path, self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.feature_mean = checkpoint.get("feature_mean")
        self.feature_std = checkpoint.get("feature_std")

        print("=" * 70)
        print(f"Evaluator loaded checkpoint: {checkpoint_path}")
        print("=" * 70)

    @staticmethod
    def compute_received_power(
        channel_gain: torch.Tensor,
        transmit_power: float,
    ) -> torch.Tensor:
        return transmit_power * channel_gain

    @staticmethod
    def compute_snr(
        received_power: torch.Tensor,
        noise_power: float,
    ) -> torch.Tensor:
        return received_power / noise_power

    @staticmethod
    def compute_achievable_rate(snr: torch.Tensor) -> torch.Tensor:
        return torch.log2(1.0 + snr)

    @torch.no_grad()
    def evaluate_batch(
        self,
        batch: dict,
        transmit_power: float = TRANSMIT_POWER,
        noise_power: float = NOISE_POWER,
    ) -> dict[str, torch.Tensor]:
        feature = batch["feature"].to(self.device)
        H_BI = batch["H_BI"].to(self.device)
        h_IU = batch["h_IU"].to(self.device)
        h_BU = batch["h_BU"].to(self.device)

        theta = self.model(feature)
        if USE_SISO_ANALYTIC_WARM_START and NUM_AP_ANTENNAS == 1:
            theta = apply_siso_warm_start(
                theta,
                H_BI,
                h_IU,
                h_BU,
                SISO_RESIDUAL_PHASE_SCALE,
            )
        Theta = self.euler_layer(theta)
        output = self.physics_layer(H_BI, Theta, h_IU, h_BU)
        gain = output["channel_gain"]
        received_power = self.compute_received_power(gain, transmit_power)
        snr = self.compute_snr(received_power, noise_power)
        rate = self.compute_achievable_rate(snr)
        return {
            "theta": theta,
            "channel_gain": gain,
            "received_power": received_power,
            "snr": snr,
            "achievable_rate": rate,
            "sum_rate": rate,
        }

    @torch.no_grad()
    def evaluate_dataset(
        self,
        dataloader,
        transmit_power: float = TRANSMIT_POWER,
        noise_power: float = NOISE_POWER,
    ) -> EvaluationResults:
        totals = {
            "channel_gain": 0.0,
            "received_power": 0.0,
            "snr": 0.0,
            "achievable_rate": 0.0,
            "sum_rate": 0.0,
        }
        total_samples = 0

        self.model.eval()
        for batch in dataloader:
            batch_size = batch["feature"].size(0)
            output = self.evaluate_batch(batch, transmit_power, noise_power)
            for key in totals:
                totals[key] += output[key].mean().item() * batch_size
            total_samples += batch_size

        return EvaluationResults(
            channel_gain=totals["channel_gain"] / total_samples,
            received_power=totals["received_power"] / total_samples,
            snr=totals["snr"] / total_samples,
            achievable_rate=totals["achievable_rate"] / total_samples,
            sum_rate=totals["sum_rate"] / total_samples,
        )

    @torch.no_grad()
    def predict_phase_shifts(self, feature: torch.Tensor) -> torch.Tensor:
        return self.model(feature.to(self.device))

    @torch.no_grad()
    def predict_reflection_matrix(self, feature: torch.Tensor) -> torch.Tensor:
        return self.euler_layer(self.predict_phase_shifts(feature))


if __name__ == "__main__":
    from dataset import create_dataloaders

    _, _, test_loader, _, _ = create_dataloaders()
    evaluator = Evaluator()
    print(evaluator.evaluate_dataset(test_loader))
