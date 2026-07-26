"""Upper-bound IRS phase baseline.

For SISO this is the closed-form phase matching solution. For MISO, the paper
uses an SDR-style upper-bound method; this implementation uses deterministic
coordinate ascent on the unit-modulus phases, which is lightweight and gives a
strong reproducible benchmark for code-level comparison.
"""

from __future__ import annotations

import torch

from config import DEVICE, EPSILON, NOISE_POWER, NUM_IRS_ELEMENTS, TRANSMIT_POWER
from euler_layer import EulerLayer
from phase_utils import cascaded_coefficients, siso_optimal_phase
from physics_layer import PhysicsLayer


class IdealBaseline:
    def __init__(
        self,
        num_irs_elements: int = NUM_IRS_ELEMENTS,
        num_iterations: int = 8,
    ) -> None:
        self.device = DEVICE
        self.num_irs_elements = num_irs_elements
        self.num_iterations = num_iterations
        self.euler = EulerLayer().to(self.device)
        self.physics = PhysicsLayer().to(self.device)
        self.euler.eval()
        self.physics.eval()

    @staticmethod
    def _siso_theta(H_BI: torch.Tensor, h_IU: torch.Tensor, h_BU: torch.Tensor):
        return siso_optimal_phase(H_BI, h_IU, h_BU)

    def compute_theta(self, H_BI: torch.Tensor, h_IU: torch.Tensor, h_BU: torch.Tensor):
        H_BI = H_BI.to(self.device)
        h_IU = h_IU.to(self.device)
        h_BU = h_BU.to(self.device)

        if H_BI.size(-1) == 1:
            return self._siso_theta(H_BI, h_IU, h_BU)

        contributions = cascaded_coefficients(H_BI, h_IU)
        batch_size, _, num_elements = contributions.shape
        phi = torch.ones(
            batch_size,
            num_elements,
            dtype=torch.complex64,
            device=self.device,
        )
        effective = h_BU.squeeze(-1) + torch.sum(
            contributions * phi.unsqueeze(1), dim=2
        )

        for _ in range(self.num_iterations):
            for n in range(num_elements):
                old = phi[:, n]
                element = contributions[:, :, n]
                residual = effective - element * old.unsqueeze(-1)
                c = torch.sum(torch.conj(element) * residual, dim=1)
                new = torch.where(
                    torch.abs(c) > EPSILON,
                    c / torch.abs(c).clamp_min(EPSILON),
                    torch.ones_like(c),
                )
                phi[:, n] = new
                effective = residual + element * new.unsqueeze(-1)

        return torch.angle(phi)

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
        theta = self.compute_theta(H_BI, h_IU, h_BU)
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
    ideal = IdealBaseline()
    print(ideal.evaluate(batch["H_BI"], batch["h_IU"], batch["h_BU"]))
