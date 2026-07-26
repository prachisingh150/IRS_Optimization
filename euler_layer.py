"""Convert real phase predictions into unit-modulus IRS coefficients."""

from __future__ import annotations

import torch
import torch.nn as nn


class EulerLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def coefficients(theta: torch.Tensor) -> torch.Tensor:
        return torch.complex(torch.cos(theta), torch.sin(theta))

    @staticmethod
    def matrix(phi: torch.Tensor) -> torch.Tensor:
        return torch.diag_embed(phi)

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        return self.matrix(self.coefficients(theta))

    @staticmethod
    def verify_unit_modulus(phi: torch.Tensor, tolerance: float = 1e-6) -> bool:
        return torch.allclose(
            torch.abs(phi),
            torch.ones_like(torch.abs(phi)),
            atol=tolerance,
        )


if __name__ == "__main__":
    layer = EulerLayer()
    theta = torch.randn(4, 64)
    phi = layer.coefficients(theta)
    Theta = layer(theta)
    print(phi.shape, Theta.shape, layer.verify_unit_modulus(phi))
