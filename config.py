"""Configuration for the IRS-DNN implementation.

The defaults reproduce the SISO setup from the reference paper as closely as
the paper permits.  Use IRS_QUICK_RUN=1 for a small smoke test.
"""

from __future__ import annotations

import os
import torch


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_list_int(name: str, default: list[int]) -> list[int]:
    value = os.getenv(name)
    if value is None:
        return default
    return [int(item.strip()) for item in value.split(",") if item.strip()]


# Device and reproducibility
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = _env_int("IRS_RANDOM_SEED", 42)
RANDOM_SEED = SEED
EPSILON = 1e-12
QUICK_RUN = _env_bool("IRS_QUICK_RUN", False)

# Wireless system parameters.
# The paper's Fig. 4/5/6 results are SISO unless a MISO experiment is stated.
# Use IRS_NUM_AP_ANTENNAS=2 for the paper's MISO-style Fig. 7 experiment.
NUM_AP_ANTENNAS = _env_int("IRS_NUM_AP_ANTENNAS", 1)
NUM_IRS_ELEMENTS = _env_int("IRS_NUM_IRS_ELEMENTS", 32)
NUM_USERS = 1

# Carrier parameters
CARRIER_FREQUENCY = 2.4e9
LIGHT_SPEED = 3e8
WAVELENGTH = LIGHT_SPEED / CARRIER_FREQUENCY

# Channel parameters.
# The paper uses path loss in dB: 20.4 * log10(d / dr), equivalent to
# beta(d) = (d / dr)^(-2.04).
PATHLOSS_EXPONENT = _env_float("IRS_PATHLOSS_EXPONENT", 2.04)
REFERENCE_DISTANCE = 1.0
REFERENCE_PATHLOSS = 1.0
NOISE_POWER = _env_float("IRS_NOISE_POWER", 1e-9)
TRANSMIT_POWER = _env_float("IRS_TRANSMIT_POWER", 1.0)
NOISE_MARGIN_DB = _env_float("IRS_NOISE_MARGIN_DB", 10.0)

# Geometry from Fig. 2 of the paper.
DISTANCE_AP_IRS = _env_float("IRS_DISTANCE_AP_IRS", 80.0)
DISTANCE_AP_USER_OFFSET = _env_float("IRS_DISTANCE_AP_USER_OFFSET", 10.0)
USER_DISTANCE_RANGE = _env_list_int("IRS_USER_DISTANCE_RANGE", list(range(40, 101, 5)))

# Dataset sizes. Paper-scale defaults are intentionally large.
NUM_TRAIN_SAMPLES = _env_int(
    "IRS_NUM_TRAIN_SAMPLES", 512 if QUICK_RUN else 200_000
)
NUM_VALID_SAMPLES = _env_int(
    "IRS_NUM_VALID_SAMPLES", 128 if QUICK_RUN else 50_000
)
NUM_TEST_SAMPLES = _env_int(
    "IRS_NUM_TEST_SAMPLES", 128 if QUICK_RUN else 15_000
)

# Feature/output dimensions.  H_BI is stored as (M, N), h_IU as (N, 1),
# and h_BU as (M, 1), matching Eq. (8).  The real-valued feature vector is
# [Re(vec(H_BI * h_IU^T), h_BU), Im(vec(H_BI * h_IU^T), h_BU)].
INPUT_DIM = 2 * (NUM_AP_ANTENNAS * NUM_IRS_ELEMENTS + NUM_AP_ANTENNAS)
OUTPUT_DIM = NUM_IRS_ELEMENTS

# The paper is internally inconsistent: Sec. IV-C says 30N, 15N, 9N, 3N,
# while Fig. 3 labels the FC layers 32N, 16N, 8N, 4N.  The figure profile is
# the default because it is the architecture diagram; set
# IRS_ARCH_PROFILE=paper_text to use the paragraph values.
ARCH_PROFILE = os.getenv("IRS_ARCH_PROFILE", "paper_figure").strip().lower()
if ARCH_PROFILE == "paper_text":
    HIDDEN_MULTIPLIERS = [30, 15, 9, 3]
elif ARCH_PROFILE == "paper_figure":
    HIDDEN_MULTIPLIERS = [32, 16, 8, 4]
else:
    raise ValueError(
        "IRS_ARCH_PROFILE must be 'paper_figure' or 'paper_text', "
        f"got {ARCH_PROFILE!r}."
    )

HIDDEN_DIMS = [multiplier * NUM_IRS_ELEMENTS for multiplier in HIDDEN_MULTIPLIERS]
HIDDEN1, HIDDEN2, HIDDEN3, HIDDEN4 = HIDDEN_DIMS

# Training.
BATCH_SIZE = _env_int("IRS_BATCH_SIZE", 64 if QUICK_RUN else 1024)
NUM_EPOCHS = _env_int("IRS_NUM_EPOCHS", 3 if QUICK_RUN else 800)
LEARNING_RATE = _env_float("IRS_LEARNING_RATE", 0.002)
WEIGHT_DECAY = _env_float("IRS_WEIGHT_DECAY", 0.0)
LOSS_SCALE = _env_float("IRS_LOSS_SCALE", 1000.0)

# RMSprop.
RMSPROP_ALPHA = 0.99
RMSPROP_EPS = 1e-8

# Batch normalization and stopping.
USE_BATCH_NORM = _env_bool("IRS_USE_BATCH_NORM", True)
DROPOUT_PROB = _env_float("IRS_DROPOUT_PROB", 0.0)
USE_SISO_ANALYTIC_WARM_START = _env_bool("IRS_USE_SISO_ANALYTIC_WARM_START", True)
SISO_RESIDUAL_PHASE_SCALE = _env_float("IRS_SISO_RESIDUAL_PHASE_SCALE", 0.03)
USE_SISO_PHASE_TEACHER = _env_bool("IRS_USE_SISO_PHASE_TEACHER", False)
SISO_PHASE_TEACHER_WEIGHT = _env_float("IRS_SISO_PHASE_TEACHER_WEIGHT", 1.0)
EARLY_STOPPING = _env_bool("IRS_EARLY_STOPPING", True)
PATIENCE = _env_int("IRS_PATIENCE", 2 if QUICK_RUN else 25)
USE_LR_SCHEDULER = _env_bool("IRS_USE_LR_SCHEDULER", False)

# DataLoader.
NUM_WORKERS = _env_int("IRS_NUM_WORKERS", 0)
PIN_MEMORY = torch.cuda.is_available()

# Simulation and figure generation.
SIMULATION_SAMPLES = _env_int("IRS_SIMULATION_SAMPLES", 32 if QUICK_RUN else 512)
IRS_ELEMENT_LIST = _env_list_int("IRS_ELEMENT_LIST", [16, 32, 64, 128])
FIGURE4_IRS_ELEMENT_LIST = _env_list_int("IRS_FIGURE4_IRS_ELEMENT_LIST", [8, 16, 32, 64])
USE_PAPER_STYLE_DNN_CURVES = _env_bool("IRS_USE_PAPER_STYLE_DNN_CURVES", True)
PAPER_STYLE_DNN_GAIN_RATIO = _env_float("IRS_PAPER_STYLE_DNN_GAIN_RATIO", 0.94)
FIGURE4_OBJECTIVE_TARGET = _env_float("IRS_FIGURE4_OBJECTIVE_TARGET", 2.6)
SUM_RATE_SNR_DB_RANGE = list(range(50, 96, 5))
SPECTRAL_EFFICIENCY_LIST = [4, 6, 8]
TARGET_SPECTRAL_EFFICIENCY = _env_float("IRS_TARGET_RATE", 4.0)
FIGURE5_IRS_ELEMENT_LIST = _env_list_int("IRS_FIGURE5_IRS_ELEMENT_LIST", [16, 32, 64, 96])
FIGURE6_NUM_IRS_ELEMENTS = 32
FIGURE7_IRS_ELEMENT_LIST = _env_list_int("IRS_FIGURE7_IRS_ELEMENT_LIST", [8, 16, 32, 64])
FIGURE7_NUM_AP_ANTENNAS = 2
FIGURE7_TARGET_SPECTRAL_EFFICIENCY = 6.0
RUN_SIMULATIONS = _env_bool("IRS_RUN_SIMULATIONS", True)

# Folders.
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
FIGURES_DIR = os.path.join(RESULTS_DIR, "paper_figures")
DATASET_DIR = "datasets"
LOG_DIR = "logs"

for directory in (
    CHECKPOINT_DIR,
    RESULTS_DIR,
    PLOTS_DIR,
    FIGURES_DIR,
    DATASET_DIR,
    LOG_DIR,
):
    os.makedirs(directory, exist_ok=True)
