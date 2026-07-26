"""Fast sanity checks for the corrected IRS-DNN implementation."""

from __future__ import annotations

import random

import numpy as np
import torch

from channel import ChannelModel
from config import INPUT_DIM, NUM_AP_ANTENNAS, NUM_IRS_ELEMENTS, RANDOM_SEED
from dataset import IRSDataset
from euler_layer import EulerLayer
from ideal_baseline import IdealBaseline
from loss import IRSLoss
from model import IRSDNN
from physics_layer import PhysicsLayer
from random_baseline import RandomBaseline


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    set_seed()

    dataset = IRSDataset(
        num_samples=16,
        normalize=False,
        dataset_name="Sanity",
        fixed_user_distance=80.0,
    )
    batch = {
        "feature": dataset.features,
        "H_BI": dataset.H_BI,
        "h_IU": dataset.h_IU,
        "h_BU": dataset.h_BU,
    }

    assert batch["feature"].shape == (16, INPUT_DIM)
    assert batch["H_BI"].shape == (16, NUM_AP_ANTENNAS, NUM_IRS_ELEMENTS)
    assert batch["h_IU"].shape == (16, NUM_IRS_ELEMENTS, 1)
    assert batch["h_BU"].shape == (16, NUM_AP_ANTENNAS, 1)

    model = IRSDNN()
    euler = EulerLayer()
    physics = PhysicsLayer()
    criterion = IRSLoss()

    theta = model(batch["feature"])
    Theta = euler(theta)
    phi = torch.diagonal(Theta, dim1=-2, dim2=-1)
    assert EulerLayer.verify_unit_modulus(phi)

    output = physics(batch["H_BI"], Theta, batch["h_IU"], batch["h_BU"])
    gain = output["channel_gain"]
    assert gain.shape == (16, 1, 1)
    assert torch.isfinite(gain).all()

    loss = criterion(gain)
    loss.backward()
    finite_grads = [
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert finite_grads and all(finite_grads)

    if NUM_AP_ANTENNAS == 1:
        ideal = IdealBaseline()
        random_baseline = RandomBaseline()
        ideal_gain = ideal.evaluate(
            batch["H_BI"],
            batch["h_IU"],
            batch["h_BU"],
        )["channel_gain"]
        random_gain = random_baseline.evaluate(
            batch["H_BI"],
            batch["h_IU"],
            batch["h_BU"],
        )["channel_gain"]
        assert ideal_gain > random_gain

    print("All sanity checks passed.")


if __name__ == "__main__":
    main()
