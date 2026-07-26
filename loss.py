"""
==============================================================
loss.py

Custom Loss Function for IRS-DNN

Paper:
Transmit Power Reduction in an IRS-Aided Wireless
Communication System using Deep Learning

Implements Equation (9)

    L = - (1/B) Σ ||H_BI Θ h_IU + h_BU||²

The DNN is trained to maximize the effective
channel gain by minimizing its negative.

==============================================================
"""

import torch
import torch.nn as nn


class IRSLoss(nn.Module):
    """
    Custom Loss for IRS-DNN

    Equation (9)

        L = -mean(channel_gain)
    """

    def __init__(self):
        super(IRSLoss, self).__init__()

    # ======================================================
    # Forward
    # ======================================================

    def forward(
        self,
        channel_gain,
    ):
        """
        Parameters
        ----------
        channel_gain : torch.Tensor

            Shape

                (B,1,1)

            or

                (B,1)

        Returns
        -------
        loss : torch.Tensor
        """

        if channel_gain.dim() > 1:
            channel_gain = channel_gain.view(
                channel_gain.size(0),
                -1,
            )

        # Equation (9)

        loss = -torch.mean(channel_gain)

        return loss

    # ======================================================
    # Utility Functions
    # ======================================================

    @staticmethod
    def average_channel_gain(
        channel_gain,
    ):
        """
        Average channel gain of the batch.
        """

        return torch.mean(channel_gain)

    @staticmethod
    def objective_value(
        channel_gain,
    ):
        """
        Objective being maximized by the DNN.

            max ||H_eff||²
        """

        return torch.mean(channel_gain)


# ==========================================================
# Debug
# ==========================================================

if __name__ == "__main__":

    batch_size = 8

    gain = torch.rand(
        batch_size,
        1,
        1,
    ) * 100

    criterion = IRSLoss()

    loss = criterion(gain)

    print("=" * 60)

    print("IRS Loss Debug")

    print("=" * 60)

    print("Average Gain :", criterion.average_channel_gain(gain).item())

    print("Loss         :", loss.item())

    print("=" * 60)