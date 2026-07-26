"""
==============================================================
utils.py

Utility Functions for IRS-DNN

Research Paper Implementation

This file contains reusable helper functions used
throughout the project.

No communication-theoretic equations should appear here.
==============================================================
"""

import os
import random
import numpy as np
import torch


# ==========================================================
# Random Seed
# ==========================================================

def set_seed(seed):
    """
    Set all random seeds for reproducibility.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ==========================================================
# Complex → Real Conversion
# ==========================================================

def complex_to_real(x):
    """
    Converts a complex tensor into a real-valued vector.

    Input
    -----
    Complex Tensor

    Output
    ------
    [Real ; Imag]
    """

    real = torch.real(x).reshape(-1)

    imag = torch.imag(x).reshape(-1)

    return torch.cat((real, imag), dim=0)


# ==========================================================
# Real → Complex Conversion
# ==========================================================

def real_to_complex(x):
    """
    Converts a concatenated real vector back into
    a complex tensor.

    Input

    [Real ; Imag]

    Output

    Complex Tensor
    """

    half = x.shape[-1] // 2

    real = x[..., :half]

    imag = x[..., half:]

    return torch.complex(real, imag)


# ==========================================================
# Count Trainable Parameters
# ==========================================================

def count_parameters(model):
    """
    Returns the number of trainable parameters.
    """

    return sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad

    )


# ==========================================================
# Create Directory
# ==========================================================

def create_directory(path):
    """
    Creates a directory if it does not exist.
    """

    os.makedirs(path, exist_ok=True)


# ==========================================================
# Save Model Checkpoint
# ==========================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    loss,
    filepath,
):
    """
    Saves training checkpoint.
    """

    torch.save(

        {

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "loss": loss,

        },

        filepath,

    )


# ==========================================================
# Load Model Checkpoint
# ==========================================================

def load_checkpoint(
    model,
    optimizer,
    filepath,
    device,
):
    """
    Loads checkpoint.

    Returns
    -------
    model
    optimizer
    epoch
    loss
    """

    checkpoint = torch.load(

        filepath,

        map_location=device,

    )

    model.load_state_dict(

        checkpoint["model_state_dict"]

    )

    if optimizer is not None:

        optimizer.load_state_dict(

            checkpoint["optimizer_state_dict"]

        )

    epoch = checkpoint["epoch"]

    loss = checkpoint["loss"]

    return model, optimizer, epoch, loss


# ==========================================================
# Move Batch To Device
# ==========================================================

def move_to_device(batch, device):
    """
    Moves every tensor inside a dictionary to the target device.
    """

    output = {}

    for key, value in batch.items():

        if torch.is_tensor(value):

            output[key] = value.to(device)

        else:

            output[key] = value

    return output


# ==========================================================
# Print Model Summary
# ==========================================================

def print_model_summary(model):
    """
    Prints model architecture and number of parameters.
    """

    print("=" * 60)

    print(model)

    print("=" * 60)

    print(

        f"Trainable Parameters : {count_parameters(model):,}"

    )

    print("=" * 60)


# ==========================================================
# Debug
# ==========================================================

if __name__ == "__main__":

    print("Utility Module Loaded Successfully.")
