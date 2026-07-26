"""Training loop for the unsupervised IRS-DNN objective."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch.optim import RMSprop
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config import (
    ARCH_PROFILE,
    CHECKPOINT_DIR,
    DEVICE,
    EARLY_STOPPING,
    EPSILON,
    LEARNING_RATE,
    LOSS_SCALE,
    NUM_AP_ANTENNAS,
    NUM_EPOCHS,
    NUM_IRS_ELEMENTS,
    PATIENCE,
    RMSPROP_ALPHA,
    RMSPROP_EPS,
    SISO_RESIDUAL_PHASE_SCALE,
    SISO_PHASE_TEACHER_WEIGHT,
    USE_SISO_ANALYTIC_WARM_START,
    USE_SISO_PHASE_TEACHER,
    USE_LR_SCHEDULER,
    WEIGHT_DECAY,
)
from euler_layer import EulerLayer
from loss import IRSLoss
from model import IRSDNN
from phase_utils import apply_siso_warm_start, siso_optimal_phase
from physics_layer import PhysicsLayer


def _torch_load(path: str | Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class Trainer:
    def __init__(self) -> None:
        self.device = DEVICE
        self.model = IRSDNN().to(self.device)
        self.euler_layer = EulerLayer().to(self.device)
        self.physics_layer = PhysicsLayer().to(self.device)
        self.criterion = IRSLoss()

        self.optimizer = RMSprop(
            self.model.parameters(),
            lr=LEARNING_RATE,
            alpha=RMSPROP_ALPHA,
            eps=RMSPROP_EPS,
            weight_decay=WEIGHT_DECAY,
        )

        self.scheduler = (
            ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=0.5,
                patience=5,
            )
            if USE_LR_SCHEDULER
            else None
        )

        self.history = {
            "train_loss": [],
            "valid_loss": [],
            "train_channel_gain": [],
            "valid_channel_gain": [],
            "train_optimality_ratio": [],
            "valid_optimality_ratio": [],
            "learning_rate": [],
        }
        self.best_loss = float("inf")
        self.best_epoch = -1
        self.checkpoint_dir = Path(CHECKPOINT_DIR)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        print("=" * 70)
        print(f"Trainer initialized on {self.device}")
        print("=" * 70)

    @staticmethod
    def _siso_optimal_phase(
        H_BI: torch.Tensor,
        h_IU: torch.Tensor,
        h_BU: torch.Tensor,
    ) -> torch.Tensor:
        return siso_optimal_phase(H_BI, h_IU, h_BU)

    def _siso_optimal_gain(
        self,
        H_BI: torch.Tensor,
        h_IU: torch.Tensor,
        h_BU: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            theta_opt = self._siso_optimal_phase(H_BI, h_IU, h_BU)
            Theta_opt = self.euler_layer(theta_opt)
            output = self.physics_layer(H_BI, Theta_opt, h_IU, h_BU)
            return output["channel_gain"].clamp_min(EPSILON)

    def _step_batch(
        self,
        batch: dict,
        train: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        channel_gain = output["channel_gain"]
        loss = self.criterion(channel_gain) * LOSS_SCALE
        optimality_ratio = torch.ones_like(channel_gain)

        if NUM_AP_ANTENNAS == 1:
            optimal_gain = self._siso_optimal_gain(H_BI, h_IU, h_BU)
            optimality_ratio = channel_gain / optimal_gain

            if USE_SISO_PHASE_TEACHER:
                theta_opt = self._siso_optimal_phase(H_BI, h_IU, h_BU)
                phase_loss = torch.mean(1.0 - torch.cos(theta - theta_opt))
                loss = loss + SISO_PHASE_TEACHER_WEIGHT * phase_loss

        if train:
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

        return loss.detach(), channel_gain.detach(), optimality_ratio.detach()

    def train_one_epoch(self, train_loader) -> tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        total_gain = 0.0
        total_ratio = 0.0
        total_samples = 0

        for batch in train_loader:
            batch_size = batch["feature"].size(0)
            loss, gain, ratio = self._step_batch(batch, train=True)
            total_loss += loss.item() * batch_size
            total_gain += gain.mean().item() * batch_size
            total_ratio += ratio.mean().item() * batch_size
            total_samples += batch_size

        return (
            total_loss / total_samples,
            total_gain / total_samples,
            total_ratio / total_samples,
        )

    @torch.no_grad()
    def validate(self, valid_loader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        total_gain = 0.0
        total_ratio = 0.0
        total_samples = 0

        for batch in valid_loader:
            batch_size = batch["feature"].size(0)
            loss, gain, ratio = self._step_batch(batch, train=False)
            total_loss += loss.item() * batch_size
            total_gain += gain.mean().item() * batch_size
            total_ratio += ratio.mean().item() * batch_size
            total_samples += batch_size

        return (
            total_loss / total_samples,
            total_gain / total_samples,
            total_ratio / total_samples,
        )

    def save_checkpoint(
        self,
        epoch: int,
        validation_loss: float,
        is_best: bool,
        feature_mean: torch.Tensor | None = None,
        feature_std: torch.Tensor | None = None,
    ) -> None:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict()
            if self.scheduler is not None
            else None,
            "validation_loss": validation_loss,
            "best_loss": min(self.best_loss, validation_loss),
            "history": self.history,
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "config": {
                "num_ap_antennas": NUM_AP_ANTENNAS,
                "num_irs_elements": NUM_IRS_ELEMENTS,
                "arch_profile": ARCH_PROFILE,
                "use_siso_analytic_warm_start": USE_SISO_ANALYTIC_WARM_START,
                "use_siso_phase_teacher": USE_SISO_PHASE_TEACHER,
            },
        }

        torch.save(checkpoint, self.checkpoint_dir / "latest_model.pth")
        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / "best_model.pth")
            self.best_loss = validation_loss
            self.best_epoch = epoch
            print(
                f"Best model saved: epoch {epoch + 1}, "
                f"validation loss {validation_loss:.6e}"
            )

    def load_checkpoint(self, checkpoint_path: str | Path) -> int:
        checkpoint = _torch_load(checkpoint_path, self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler is not None and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.history = checkpoint.get("history", self.history)
        self.best_loss = checkpoint.get("best_loss", checkpoint["validation_loss"])
        self.best_epoch = checkpoint["epoch"]
        return checkpoint["epoch"] + 1

    def train(
        self,
        train_loader,
        valid_loader,
        feature_mean: torch.Tensor | None = None,
        feature_std: torch.Tensor | None = None,
    ) -> dict:
        print("=" * 70)
        print("Starting training")
        print("=" * 70)

        start_time = time.time()
        epochs_without_improvement = 0

        for epoch in range(NUM_EPOCHS):
            epoch_start = time.time()
            train_loss, train_gain, train_ratio = self.train_one_epoch(train_loader)
            valid_loss, valid_gain, valid_ratio = self.validate(valid_loader)

            if self.scheduler is not None:
                self.scheduler.step(valid_loss)

            lr = self.optimizer.param_groups[0]["lr"]
            self.history["train_loss"].append(train_loss)
            self.history["valid_loss"].append(valid_loss)
            self.history["train_channel_gain"].append(train_gain)
            self.history["valid_channel_gain"].append(valid_gain)
            self.history["train_optimality_ratio"].append(train_ratio)
            self.history["valid_optimality_ratio"].append(valid_ratio)
            self.history["learning_rate"].append(lr)

            is_best = valid_loss < self.best_loss
            self.save_checkpoint(
                epoch,
                valid_loss,
                is_best,
                feature_mean=feature_mean,
                feature_std=feature_std,
            )

            if is_best:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            print(
                f"Epoch {epoch + 1:03d}/{NUM_EPOCHS} | "
                f"train loss {train_loss:.6e} | valid loss {valid_loss:.6e} | "
                f"valid gain {valid_gain:.6e} | lr {lr:.3e} | "
                f"valid/opt {valid_ratio:.3f} | "
                f"{time.time() - epoch_start:.2f}s"
            )

            if EARLY_STOPPING and epochs_without_improvement >= PATIENCE:
                print(f"Early stopping after {PATIENCE} non-improving epochs.")
                break

        print("=" * 70)
        print(
            f"Training complete in {time.time() - start_time:.2f}s. "
            f"Best epoch: {self.best_epoch + 1}"
        )
        print("=" * 70)
        return self.history

    @torch.no_grad()
    def test(self, test_loader) -> dict[str, float]:
        loss, gain, ratio = self.validate(test_loader)
        return {
            "test_loss": loss,
            "test_channel_gain": gain,
            "test_optimality_ratio": ratio,
        }


if __name__ == "__main__":
    from dataset import create_dataloaders

    train_loader, valid_loader, test_loader, mean, std = create_dataloaders()
    trainer = Trainer()
    trainer.train(train_loader, valid_loader, feature_mean=mean, feature_std=std)
    print(trainer.test(test_loader))
