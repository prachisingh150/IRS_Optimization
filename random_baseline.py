"""Random IRS phase baseline."""

from __future__ import annotations

import math

import torch

from config import DEVICE, NOISE_POWER, NUM_IRS_ELEMENTS, TRANSMIT_POWER
from euler_layer import EulerLayer
from physics_layer import PhysicsLayer


class RandomBaseline:
    def __init__(self, num_irs_elements: int = NUM_IRS_ELEMENTS) -> None:
        self.device = DEVICE
        self.num_irs_elements = num_irs_elements
        self.euler = EulerLayer().to(self.device)
        self.physics = PhysicsLayer().to(self.device)
        self.euler.eval()
        self.physics.eval()

    def generate_random_theta(self, batch_size: int) -> torch.Tensor:
        return 2 * math.pi * torch.rand(
            batch_size,
            self.num_irs_elements,
            device=self.device,
        )

    @torch.no_grad()
    def evaluate(
        self,
        H_BI: torch.Tensor,
        h_IU: torch.Tensor,
        h_BU: torch.Tensor,
        transmit_power: float = TRANSMIT_POWER,
        noise_power: float = NOISE_POWER,
    ) -> dict:
        H_BI = H_BI.to(self.device)
        h_IU = h_IU.to(self.device)
        h_BU = h_BU.to(self.device)
        theta = self.generate_random_theta(H_BI.size(0))
        Theta = self.euler(theta)
        output = self.physics(H_BI, Theta, h_IU, h_BU)
        gain = output["channel_gain"]
        snr = transmit_power * gain / noise_power
        rate = torch.log2(1.0 + snr)
        return {
            "theta": theta,
            "channel_gain": gain.mean().item(),
            "achievable_rate": rate.mean().item(),
            "raw_channel_gain": gain,
        }

    @torch.no_grad()
    def channel_gain(self, H_BI: torch.Tensor, h_IU: torch.Tensor, h_BU: torch.Tensor):
        return self.evaluate(H_BI, h_IU, h_BU)["channel_gain"]


if __name__ == "__main__":
    from dataset import create_dataloaders

    _, _, test_loader, _, _ = create_dataloaders()
    batch = next(iter(test_loader))
    baseline = RandomBaseline()
    print(baseline.evaluate(batch["H_BI"], batch["h_IU"], batch["h_BU"]))
