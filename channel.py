"""Wireless channel generation for the IRS-DNN model.

The generated tensors follow the paper notation:

* H_BI: AP-to-IRS channel, shape (M, N)
* h_IU: IRS-to-user channel, shape (N, 1)
* h_BU: AP-to-user direct channel, shape (M, 1)

The Fig. 2 geometry places the AP at (0, 0), the IRS at (80, 0), and the
user at (d1, -d0).  The paper text appears to contain a typo for d_IU; this
implementation follows the drawing:

    d_BU = sqrt(d1^2 + d0^2)
    d_IU = sqrt((d_BI - d1)^2 + d0^2)
"""

from __future__ import annotations

import random
from typing import Optional

import torch

from config import (
    DISTANCE_AP_IRS,
    DISTANCE_AP_USER_OFFSET,
    NUM_AP_ANTENNAS,
    NUM_IRS_ELEMENTS,
    PATHLOSS_EXPONENT,
    REFERENCE_DISTANCE,
    REFERENCE_PATHLOSS,
    USER_DISTANCE_RANGE,
)


class ChannelModel:
    """Generate AP-IRS, IRS-user, and AP-user flat-fading channels."""

    def __init__(
        self,
        num_ap_antennas: int = NUM_AP_ANTENNAS,
        num_irs_elements: int = NUM_IRS_ELEMENTS,
        device: torch.device | str = "cpu",
    ) -> None:
        self.M = num_ap_antennas
        self.N = num_irs_elements
        self.device = torch.device(device)

    def path_loss(self, distance: float | torch.Tensor) -> torch.Tensor:
        distance_tensor = torch.as_tensor(
            distance, dtype=torch.float32, device=self.device
        ).clamp_min(REFERENCE_DISTANCE)
        beta = REFERENCE_PATHLOSS * (
            distance_tensor / REFERENCE_DISTANCE
        ).pow(-PATHLOSS_EXPONENT)
        return beta

    def rayleigh(self, shape: tuple[int, ...]) -> torch.Tensor:
        real = torch.randn(shape, device=self.device)
        imag = torch.randn(shape, device=self.device)
        return torch.complex(real, imag) / torch.sqrt(
            torch.tensor(2.0, device=self.device)
        )

    @staticmethod
    def user_link_distances(user_distance: float) -> tuple[float, float]:
        """Return d_BU and d_IU for the Fig. 2 simulation geometry."""
        d1 = float(user_distance)
        d0 = DISTANCE_AP_USER_OFFSET
        d_bi = DISTANCE_AP_IRS
        d_bu = (d0**2 + d1**2) ** 0.5
        d_iu = ((d_bi - d1) ** 2 + d0**2) ** 0.5
        return d_bu, d_iu

    def generate_H_BI(self) -> torch.Tensor:
        beta = self.path_loss(DISTANCE_AP_IRS)
        return torch.sqrt(beta) * self.rayleigh((self.M, self.N))

    def generate_h_IU(self, user_distance: float) -> torch.Tensor:
        _, d_iu = self.user_link_distances(user_distance)
        beta = self.path_loss(d_iu)
        return torch.sqrt(beta) * self.rayleigh((self.N, 1))

    def generate_h_BU(self, user_distance: float) -> torch.Tensor:
        d_bu, _ = self.user_link_distances(user_distance)
        beta = self.path_loss(d_bu)
        return torch.sqrt(beta) * self.rayleigh((self.M, 1))

    def generate_sample(self, user_distance: Optional[float] = None) -> dict:
        if user_distance is None:
            user_distance = random.choice(USER_DISTANCE_RANGE)

        return {
            "H_BI": self.generate_H_BI(),
            "h_IU": self.generate_h_IU(float(user_distance)),
            "h_BU": self.generate_h_BU(float(user_distance)),
            "distance": torch.tensor([float(user_distance)], dtype=torch.float32),
        }

    def generate_batch(
        self,
        num_samples: int,
        user_distance: Optional[float] = None,
    ) -> dict:
        samples = [self.generate_sample(user_distance) for _ in range(num_samples)]
        return {
            "H_BI": torch.stack([sample["H_BI"] for sample in samples]),
            "h_IU": torch.stack([sample["h_IU"] for sample in samples]),
            "h_BU": torch.stack([sample["h_BU"] for sample in samples]),
            "distance": torch.stack([sample["distance"] for sample in samples]),
        }


def generate_channel_sample(user_distance: Optional[float] = None) -> dict:
    return ChannelModel().generate_sample(user_distance)


if __name__ == "__main__":
    channel = ChannelModel()
    sample = channel.generate_sample(USER_DISTANCE_RANGE[0])
    print("H_BI:", sample["H_BI"].shape)
    print("h_IU:", sample["h_IU"].shape)
    print("h_BU:", sample["h_BU"].shape)
    print("distance:", sample["distance"].item())
