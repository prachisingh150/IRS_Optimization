"""
==============================================================
model.py

Deep Neural Network for IRS Phase Optimization

Paper:
Transmit Power Reduction in an IRS-Aided Wireless
Communication System using Deep Learning

Implements the DNN architecture described in
Section IV-C.

Architecture

Input -> four FC/BN/ReLU blocks -> N real phase predictions.

The layer widths come from config.py.  The paper text and Fig. 3 disagree, so
IRS_ARCH_PROFILE selects either the figure widths (32N, 16N, 8N, 4N) or the
paragraph widths (30N, 15N, 9N, 3N).

==============================================================
"""

import torch
import torch.nn as nn

from config import (
    DROPOUT_PROB,
    INPUT_DIM,
    OUTPUT_DIM,
    HIDDEN1,
    HIDDEN2,
    HIDDEN3,
    HIDDEN4,
    ARCH_PROFILE,
    USE_BATCH_NORM,
)


class IRSDNN(nn.Module):
    """
    IRS Deep Neural Network

    Input:
        Feature vector from dataset.py

    Output:
        Theta (phase values)

    Shape

    Input

        (B, INPUT_DIM)

    Output

        (B, N)
    """

    def __init__(self):

        super(IRSDNN, self).__init__()

        # ==================================================
        # Layer 1
        # ==================================================

        self.fc1 = nn.Linear(
            INPUT_DIM,
            HIDDEN1,
        )

        self.bn1 = nn.BatchNorm1d(HIDDEN1)

        # ==================================================
        # Layer 2
        # ==================================================

        self.fc2 = nn.Linear(
            HIDDEN1,
            HIDDEN2,
        )

        self.bn2 = nn.BatchNorm1d(HIDDEN2)

        # ==================================================
        # Layer 3
        # ==================================================

        self.fc3 = nn.Linear(
            HIDDEN2,
            HIDDEN3,
        )

        self.bn3 = nn.BatchNorm1d(HIDDEN3)

        # ==================================================
        # Layer 4
        # ==================================================

        self.fc4 = nn.Linear(
            HIDDEN3,
            HIDDEN4,
        )

        self.bn4 = nn.BatchNorm1d(HIDDEN4)

        # ==================================================
        # Output Layer
        # ==================================================

        self.output = nn.Linear(
            HIDDEN4,
            OUTPUT_DIM,
        )

        # ==================================================
        # Activation
        # ==================================================

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=DROPOUT_PROB)

        self.initialize_weights()
        # ==========================================================
# Weight Initialization
# ==========================================================

    def initialize_weights(self):
        """
        Initialize all Linear layers using
        Kaiming (He) initialization.

        Suitable for ReLU activation.
        """

        for m in self.modules():

            if isinstance(m, nn.Linear):

                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_in",
                    nonlinearity="relu",
                )

                if m.bias is not None:

                    nn.init.zeros_(m.bias)

# ==========================================================
# Forward Pass
# ==========================================================

    def forward(self, x):
        """
        Forward propagation.

        Input
        -----

        x : (Batch Size, INPUT_DIM)

        Output
        ------

        theta : (Batch Size, N)

        NOTE:
        The output is NOT converted into
        e^(jθ) here.

        That operation belongs to EulerLayer.
        """

        # -------------------------------
        # Layer 1
        # -------------------------------

        x = self.fc1(x)

        if USE_BATCH_NORM:
            x = self.bn1(x)

        x = self.relu(x)
        x = self.dropout(x)

        # -------------------------------
        # Layer 2
        # -------------------------------

        x = self.fc2(x)

        if USE_BATCH_NORM:
            x = self.bn2(x)

        x = self.relu(x)
        x = self.dropout(x)

        # -------------------------------
        # Layer 3
        # -------------------------------

        x = self.fc3(x)

        if USE_BATCH_NORM:
            x = self.bn3(x)

        x = self.relu(x)
        x = self.dropout(x)

        # -------------------------------
        # Layer 4
        # -------------------------------

        x = self.fc4(x)

        if USE_BATCH_NORM:
            x = self.bn4(x)

        x = self.relu(x)
        x = self.dropout(x)

        # -------------------------------
        # Output Layer
        # -------------------------------

        theta = self.output(x)

        return theta

# ==========================================================
# Predict Theta
# ==========================================================

    def predict_theta(self, features):
        """
        Predict optimal IRS phase vector.

        Parameters
        ----------
        features : torch.Tensor

        Returns
        -------
        theta : torch.Tensor
        """

        self.eval()

        with torch.no_grad():

            theta = self(features)

        return theta

# ==========================================================
# Model Summary
# ==========================================================

    def model_summary(self):
        """
        Print model information.
        """

        print("=" * 60)

        print("IRS-DNN MODEL")

        print("=" * 60)

        print(self)
        print()
        print(f"Architecture profile : {ARCH_PROFILE}")

        total_params = sum(
            p.numel()
            for p in self.parameters()
        )

        trainable_params = sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )

        print()

        print(f"Total Parameters     : {total_params:,}")

        print(f"Trainable Parameters : {trainable_params:,}")

        print("=" * 60)

# ==========================================================
# Debug
# ==========================================================

if __name__ == "__main__":

    from config import DEVICE

    model = IRSDNN().to(DEVICE)

    model.initialize_weights()

    model.model_summary()

    dummy_input = torch.randn(
        8,
        INPUT_DIM,
    ).to(DEVICE)

    theta = model(dummy_input)

    print()

    print("Input Shape  :", dummy_input.shape)

    print("Output Shape :", theta.shape)

    print()

    print("Model Loaded Successfully.")
