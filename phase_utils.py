"""Phase helpers shared by the DNN trainer, evaluator, and baselines."""

from __future__ import annotations

import torch


def cascaded_coefficients(
    H_BI: torch.Tensor,
    h_IU: torch.Tensor,
) -> torch.Tensor:
    """Return per-element cascaded coefficients h_bi(i,n) * h_iu(n)."""
    return H_BI * h_IU.squeeze(-1).unsqueeze(-2)


def siso_optimal_phase(
    H_BI: torch.Tensor,
    h_IU: torch.Tensor,
    h_BU: torch.Tensor,
) -> torch.Tensor:
    """Closed-form SISO IRS phase from Eq. (5) of the reference paper."""
    if H_BI.size(-2) != 1:
        raise ValueError("siso_optimal_phase requires M=1 AP antenna.")
    cascaded = cascaded_coefficients(H_BI, h_IU).squeeze(-2)
    direct_phase = torch.angle(h_BU.squeeze(-1))
    return direct_phase - torch.angle(cascaded)


def apply_siso_warm_start(
    residual_phase: torch.Tensor,
    H_BI: torch.Tensor,
    h_IU: torch.Tensor,
    h_BU: torch.Tensor,
    residual_scale: float,
) -> torch.Tensor:
    """Use Eq. (5) as a warm start and let the DNN learn a bounded residual."""
    base_phase = siso_optimal_phase(H_BI, h_IU, h_BU)
    return base_phase + residual_scale * torch.tanh(residual_phase)
