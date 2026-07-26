"""Differentiable physical layer for IRS-assisted channels."""

from __future__ import annotations

import torch
import torch.nn as nn


class PhysicsLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def reflected_channel(
        H_BI: torch.Tensor,
        Theta: torch.Tensor,
        h_IU: torch.Tensor,
    ) -> torch.Tensor:
        reflected_at_irs = torch.bmm(Theta, h_IU)
        return torch.bmm(H_BI, reflected_at_irs)

    def effective_channel(
        self,
        H_BI: torch.Tensor,
        Theta: torch.Tensor,
        h_IU: torch.Tensor,
        h_BU: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reflected = self.reflected_channel(H_BI, Theta, h_IU)
        effective = reflected + h_BU
        return reflected, effective

    def compute_effective_channel(
        self,
        H_BI: torch.Tensor,
        h_IU: torch.Tensor,
        h_BU: torch.Tensor,
        Theta: torch.Tensor,
    ) -> torch.Tensor:
        _, effective = self.effective_channel(H_BI, Theta, h_IU, h_BU)
        return effective

    @staticmethod
    def channel_gain(effective_channel: torch.Tensor) -> torch.Tensor:
        return torch.sum(torch.abs(effective_channel) ** 2, dim=(1, 2), keepdim=True)

    def forward(
        self,
        H_BI: torch.Tensor,
        Theta: torch.Tensor,
        h_IU: torch.Tensor,
        h_BU: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        reflected, effective = self.effective_channel(H_BI, Theta, h_IU, h_BU)
        gain = self.channel_gain(effective)
        return {
            "reflected_channel": reflected,
            "effective_channel": effective,
            "channel_gain": gain,
        }


if __name__ == "__main__":
    B, N, M = 4, 64, 4
    H = torch.randn(B, M, N, dtype=torch.complex64)
    h_i = torch.randn(B, N, 1, dtype=torch.complex64)
    h_b = torch.randn(B, M, 1, dtype=torch.complex64)
    phi = torch.exp(1j * torch.rand(B, N))
    out = PhysicsLayer()(H, torch.diag_embed(phi), h_i, h_b)
    print(out["effective_channel"].shape, out["channel_gain"].shape)
