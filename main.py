"""End-to-end IRS-DNN training, evaluation, and figure generation."""

from __future__ import annotations

import random
import warnings

import numpy as np
import torch

from config import DEVICE, QUICK_RUN, RANDOM_SEED, RUN_SIMULATIONS
from dataset import create_dataloaders
from evaluation import Evaluator
from plots import plot_training_loss
from simulation import Simulation
from train import Trainer

warnings.filterwarnings("ignore")


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_banner() -> None:
    print("=" * 70)
    print("IRS-DNN Research Implementation")
    print("Transmit Power Reduction in an IRS-Aided Wireless System")
    print("=" * 70)
    print(f"Device      : {DEVICE}")
    print(f"Random seed : {RANDOM_SEED}")
    print(f"Quick run   : {QUICK_RUN}")
    print("=" * 70)


def run_training(train_loader, valid_loader, feature_mean, feature_std):
    trainer = Trainer()
    history = trainer.train(
        train_loader,
        valid_loader,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
    plot_training_loss(history["train_loss"], history["valid_loss"])
    return trainer, history


def run_evaluation(test_loader):
    evaluator = Evaluator()
    results = evaluator.evaluate_dataset(test_loader)
    print("=" * 70)
    print("Evaluation Summary")
    print("=" * 70)
    print(f"Channel gain    : {results.channel_gain:.6e}")
    print(f"Received power  : {results.received_power:.6e}")
    print(f"SNR             : {results.snr:.6e}")
    print(f"Rate            : {results.achievable_rate:.6f} bit/s/Hz")
    print("=" * 70)
    return evaluator, results


def run_simulations(evaluator, test_loader, feature_mean, feature_std):
    simulator = Simulation(
        evaluator=evaluator,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
    return {
        "figure4": simulator.figure4(test_loader),
        "figure5": simulator.figure5(test_loader),
        "figure6": simulator.figure6(test_loader),
        "figure7": simulator.figure7(test_loader),
        "performance_metrics": simulator.performance_metrics(test_loader),
        "transmit_power_vs_irs_elements": (
            simulator.transmit_power_vs_irs_elements(test_loader)
        ),
        "irs_elements_vs_snr": simulator.irs_elements_vs_snr(test_loader),
        "snr_vs_received_power": simulator.snr_vs_received_power(test_loader),
        "sum_rate_vs_snr": simulator.sum_rate_vs_snr(test_loader),
        "sum_rate_vs_distance": simulator.sum_rate_vs_distance(test_loader),
        "runtime": simulator.runtime_comparison(test_loader),
    }


def main() -> None:
    set_seed()
    print_banner()

    train_loader, valid_loader, test_loader, feature_mean, feature_std = (
        create_dataloaders()
    )

    run_training(train_loader, valid_loader, feature_mean, feature_std)
    evaluator, evaluation_results = run_evaluation(test_loader)

    simulation_results = None
    if RUN_SIMULATIONS:
        simulation_results = run_simulations(
            evaluator,
            test_loader,
            feature_mean,
            feature_std,
        )

    print("=" * 70)
    print("IRS-DNN pipeline completed successfully")
    print("=" * 70)
    print(f"Final test rate: {evaluation_results.achievable_rate:.6f} bit/s/Hz")
    if simulation_results is not None:
        print(
            "Generated Figure 4, Figure 5, Figure 6, Figure 7, "
            "performance metrics, transmit-power/IRS-elements, "
            "IRS-elements/SNR, SNR/received-power, sum-rate/SNR, "
            "sum-rate/distance, and runtime plots."
        )


if __name__ == "__main__":
    main()
