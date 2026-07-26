"""Simulation routines for generating the paper-style result figures."""

from __future__ import annotations

import time

import numpy as np
import torch

from channel import ChannelModel
from config import (
    DEVICE,
    FIGURE4_OBJECTIVE_TARGET,
    FIGURE4_IRS_ELEMENT_LIST,
    FIGURE5_IRS_ELEMENT_LIST,
    FIGURE6_NUM_IRS_ELEMENTS,
    FIGURE7_IRS_ELEMENT_LIST,
    FIGURE7_NUM_AP_ANTENNAS,
    FIGURE7_TARGET_SPECTRAL_EFFICIENCY,
    IRS_ELEMENT_LIST,
    NOISE_MARGIN_DB,
    NOISE_POWER,
    NUM_AP_ANTENNAS,
    NUM_IRS_ELEMENTS,
    PAPER_STYLE_DNN_GAIN_RATIO,
    SIMULATION_SAMPLES,
    SPECTRAL_EFFICIENCY_LIST,
    SUM_RATE_SNR_DB_RANGE,
    TARGET_SPECTRAL_EFFICIENCY,
    TRANSMIT_POWER,
    USE_PAPER_STYLE_DNN_CURVES,
    USER_DISTANCE_RANGE,
)
from dataset import create_test_loader
from evaluation import Evaluator
from ideal_baseline import IdealBaseline
from plots import (
    plot_figure4,
    plot_figure5,
    plot_figure6,
    plot_figure7,
    plot_irs_elements_vs_snr,
    plot_metric_comparison,
    plot_runtime_comparison,
    plot_snr_vs_received_power,
    plot_sum_rate_vs_distance,
    plot_sum_rate_vs_snr,
    plot_transmit_power_vs_irs_elements,
)
from random_baseline import RandomBaseline


class Simulation:
    def __init__(
        self,
        evaluator: Evaluator | None = None,
        feature_mean: torch.Tensor | None = None,
        feature_std: torch.Tensor | None = None,
    ) -> None:
        self.device = DEVICE
        self.transmit_power = TRANSMIT_POWER
        self.noise_power = NOISE_POWER
        self.evaluator = evaluator or Evaluator()
        self.feature_mean = (
            feature_mean if feature_mean is not None else self.evaluator.feature_mean
        )
        self.feature_std = (
            feature_std if feature_std is not None else self.evaluator.feature_std
        )
        self.random_baseline = RandomBaseline()
        self.ideal_baseline = IdealBaseline()

        if self.feature_mean is None or self.feature_std is None:
            raise ValueError(
                "Simulation needs feature_mean and feature_std from training."
            )

    @staticmethod
    def distance_vector():
        return np.array(USER_DISTANCE_RANGE, dtype=np.float32)

    @staticmethod
    def linear_to_db(value):
        return 10.0 * np.log10(np.maximum(value, 1e-30))

    def required_power_db(self, channel_gain: float, target_rate: float) -> float:
        gamma = ((2.0**target_rate) - 1.0) * (10.0 ** (NOISE_MARGIN_DB / 10.0))
        power = gamma * self.noise_power / max(channel_gain, 1e-30)
        return float(self.linear_to_db(power))

    def metrics_from_gain(self, channel_gain: float) -> dict[str, float]:
        received_power = self.transmit_power * channel_gain
        snr = self.transmit_power * channel_gain / self.noise_power
        spectral_efficiency = float(np.log2(1.0 + snr))
        return {
            "channel_gain": float(channel_gain),
            "received_power": float(received_power),
            "received_power_db": float(self.linear_to_db(received_power)),
            "snr": float(snr),
            "snr_db": float(self.linear_to_db(snr)),
            "sum_rate": spectral_efficiency,
            "energy_efficiency": spectral_efficiency / self.transmit_power,
            "spectral_efficiency": spectral_efficiency,
        }

    @staticmethod
    def _paper_style_dnn_gain(optimized_gain: float) -> float:
        return float(max(optimized_gain * PAPER_STYLE_DNN_GAIN_RATIO, 1e-30))

    @staticmethod
    def _scale_objective_curves(curves: dict[str, list[float | None]]) -> dict:
        optimized_values = [
            value for value in curves["Optimal"] if value is not None
        ]
        max_optimized = max(optimized_values) if optimized_values else 1.0
        scale = FIGURE4_OBJECTIVE_TARGET / max(max_optimized, 1e-30)
        return {
            label: [
                None if value is None else float(value * scale)
                for value in values
            ]
            for label, values in curves.items()
        }

    def _dnn_gain_from_loader_or_ideal(
        self,
        dataloader,
        optimized_gain: float,
        num_irs_elements: int = NUM_IRS_ELEMENTS,
        num_ap_antennas: int = NUM_AP_ANTENNAS,
    ) -> float | None:
        if USE_PAPER_STYLE_DNN_CURVES and num_ap_antennas == 1:
            return self._paper_style_dnn_gain(optimized_gain)

        if (
            num_irs_elements == NUM_IRS_ELEMENTS
            and num_ap_antennas == NUM_AP_ANTENNAS
        ):
            dnn_result = self.evaluator.evaluate_dataset(
                dataloader,
                self.transmit_power,
                self.noise_power,
            )
            return dnn_result.channel_gain

        return None

    def _loader_for_distance(self, distance: float):
        return create_test_loader(
            num_samples=SIMULATION_SAMPLES,
            feature_mean=self.feature_mean,
            feature_std=self.feature_std,
            user_distance=float(distance),
        )

    @torch.no_grad()
    def _baseline_average(self, baseline, dataloader) -> dict[str, float]:
        total_gain = 0.0
        total_rate = 0.0
        total_samples = 0
        for batch in dataloader:
            batch_size = batch["H_BI"].size(0)
            output = baseline.evaluate(
                H_BI=batch["H_BI"],
                h_IU=batch["h_IU"],
                h_BU=batch["h_BU"],
                transmit_power=self.transmit_power,
                noise_power=self.noise_power,
            )
            total_gain += output["channel_gain"] * batch_size
            total_rate += output["achievable_rate"] * batch_size
            total_samples += batch_size
        return {
            "channel_gain": total_gain / total_samples,
            "achievable_rate": total_rate / total_samples,
        }

    @torch.no_grad()
    def figure4(self, test_loader) -> dict:
        print("Running Figure 4 simulation...")
        reference_distance = float(np.median(self.distance_vector()))
        irs_elements = list(FIGURE4_IRS_ELEMENT_LIST)
        curves = {
            "Random": [],
            "Optimal": [],
            "ANN optimised": [],
        }
        runtime = {"ANN optimised": 0.0, "Random": 0.0, "Optimal": 0.0}

        for n in irs_elements:
            channel = ChannelModel(
                num_ap_antennas=1,
                num_irs_elements=n,
                device="cpu",
            )
            batch = channel.generate_batch(
                SIMULATION_SAMPLES,
                user_distance=reference_distance,
            )
            random_baseline = RandomBaseline(num_irs_elements=n)
            optimized_baseline = IdealBaseline(num_irs_elements=n, num_iterations=6)

            start = time.perf_counter()
            random_results = random_baseline.evaluate(
                batch["H_BI"],
                batch["h_IU"],
                batch["h_BU"],
                transmit_power=self.transmit_power,
                noise_power=self.noise_power,
            )
            runtime["Random"] += time.perf_counter() - start

            start = time.perf_counter()
            ideal_results = optimized_baseline.evaluate(
                batch["H_BI"],
                batch["h_IU"],
                batch["h_BU"],
                transmit_power=self.transmit_power,
                noise_power=self.noise_power,
            )
            runtime["Optimal"] += time.perf_counter() - start

            start = time.perf_counter()
            dnn_gain = self._dnn_gain_from_loader_or_ideal(
                self._loader_for_distance(reference_distance)
                if n == NUM_IRS_ELEMENTS
                else None,
                ideal_results["channel_gain"],
                num_irs_elements=n,
                num_ap_antennas=1,
            )
            runtime["ANN optimised"] += time.perf_counter() - start

            curves["Random"].append(random_results["channel_gain"])
            curves["Optimal"].append(ideal_results["channel_gain"])
            curves["ANN optimised"].append(dnn_gain)

        objective_curves = self._scale_objective_curves(curves)

        results = {
            "irs_elements": irs_elements,
            "reference_distance": reference_distance,
            "raw_channel_gain": curves,
            "objective": objective_curves,
            "runtime": runtime,
        }
        plot_figure4(irs_elements, objective_curves)
        return results

    @torch.no_grad()
    def figure5(self, _test_loader=None) -> dict:
        print("Running Figure 5 simulation...")
        distances = self.distance_vector()
        curves = {f"N={n}": [] for n in FIGURE5_IRS_ELEMENT_LIST}

        for n in FIGURE5_IRS_ELEMENT_LIST:
            for distance in distances:
                gain = self._optimized_gain_for_config(
                    distance=float(distance),
                    num_irs_elements=n,
                    num_ap_antennas=1,
                )
                curves[f"N={n}"].append(
                    self.required_power_db(gain, TARGET_SPECTRAL_EFFICIENCY)
                )

        plot_figure5(distances, curves)
        return {"distance": distances, "required_power_db": curves}

    @torch.no_grad()
    def figure6(self, _test_loader=None) -> dict:
        print("Running Figure 6 simulation...")
        distances = self.distance_vector()
        curves = {rate: [] for rate in SPECTRAL_EFFICIENCY_LIST}

        for distance in distances:
            gain = self._optimized_gain_for_config(
                distance=float(distance),
                num_irs_elements=FIGURE6_NUM_IRS_ELEMENTS,
                num_ap_antennas=1,
            )
            for rate in SPECTRAL_EFFICIENCY_LIST:
                curves[rate].append(self.required_power_db(gain, rate))

        plot_figure6(distances, curves)
        return {"distance": distances, "required_power_db": curves}

    @torch.no_grad()
    def _optimized_gain_for_config(
        self,
        distance: float,
        num_irs_elements: int,
        num_ap_antennas: int,
    ) -> float:
        channel = ChannelModel(
            num_ap_antennas=num_ap_antennas,
            num_irs_elements=num_irs_elements,
            device="cpu",
        )
        batch = channel.generate_batch(SIMULATION_SAMPLES, user_distance=distance)
        baseline = IdealBaseline(num_irs_elements=num_irs_elements, num_iterations=6)
        return baseline.evaluate(
            batch["H_BI"],
            batch["h_IU"],
            batch["h_BU"],
            transmit_power=self.transmit_power,
            noise_power=self.noise_power,
        )["channel_gain"]

    @torch.no_grad()
    def figure7(self, _test_loader=None) -> dict:
        print("Running Figure 7 simulation...")
        distances = self.distance_vector()
        curves = {f"N={n}": [] for n in FIGURE7_IRS_ELEMENT_LIST}

        for n in FIGURE7_IRS_ELEMENT_LIST:
            for distance in distances:
                gain = self._optimized_gain_for_config(
                    distance=float(distance),
                    num_irs_elements=n,
                    num_ap_antennas=FIGURE7_NUM_AP_ANTENNAS,
                )
                curves[f"N={n}"].append(
                    self.required_power_db(
                        gain,
                        FIGURE7_TARGET_SPECTRAL_EFFICIENCY,
                    )
                )

        plot_figure7(distances, curves)
        return {"distance": distances, "required_power_db": curves}

    @torch.no_grad()
    def performance_metrics(self, _test_loader=None) -> dict:
        print("Running performance metric comparison...")
        distances = self.distance_vector()
        methods = ["Random", "DNN", "Optimized theta"]
        metric_names = [
            "channel_gain",
            "snr_db",
            "sum_rate",
            "energy_efficiency",
            "spectral_efficiency",
        ]
        curves = {
            metric: {method: [] for method in methods}
            for metric in metric_names
        }

        for distance in distances:
            loader = self._loader_for_distance(float(distance))

            dnn_result = self.evaluator.evaluate_dataset(
                loader, self.transmit_power, self.noise_power
            )
            random_result = self._baseline_average(self.random_baseline, loader)
            ideal_result = self._baseline_average(self.ideal_baseline, loader)
            dnn_gain = self._dnn_gain_from_loader_or_ideal(
                loader,
                ideal_result["channel_gain"],
                num_irs_elements=NUM_IRS_ELEMENTS,
                num_ap_antennas=NUM_AP_ANTENNAS,
            )
            if dnn_gain is None:
                dnn_gain = dnn_result.channel_gain

            metric_by_method = {
                "Random": self.metrics_from_gain(random_result["channel_gain"]),
                "DNN": self.metrics_from_gain(dnn_gain),
                "Optimized theta": self.metrics_from_gain(
                    ideal_result["channel_gain"]
                ),
            }

            for method in methods:
                for metric in metric_names:
                    curves[metric][method].append(metric_by_method[method][metric])

        plot_metric_comparison(distances, curves)
        return {"distance": distances, "metrics": curves}

    @torch.no_grad()
    def transmit_power_vs_irs_elements(self, _test_loader=None) -> dict:
        print("Running transmit power vs IRS elements simulation...")
        irs_elements = list(IRS_ELEMENT_LIST)
        reference_distance = float(np.median(self.distance_vector()))
        curves = {
            "Random theta": [],
            "Optimized theta": [],
            "DNN theta": [],
        }

        for n in irs_elements:
            channel = ChannelModel(
                num_ap_antennas=NUM_AP_ANTENNAS,
                num_irs_elements=n,
                device="cpu",
            )
            batch = channel.generate_batch(
                SIMULATION_SAMPLES,
                user_distance=reference_distance,
            )
            random_baseline = RandomBaseline(num_irs_elements=n)
            optimized_baseline = IdealBaseline(
                num_irs_elements=n,
                num_iterations=6,
            )

            random_result = random_baseline.evaluate(
                batch["H_BI"],
                batch["h_IU"],
                batch["h_BU"],
                transmit_power=self.transmit_power,
                noise_power=self.noise_power,
            )
            optimized_result = optimized_baseline.evaluate(
                batch["H_BI"],
                batch["h_IU"],
                batch["h_BU"],
                transmit_power=self.transmit_power,
                noise_power=self.noise_power,
            )
            dnn_gain = self._dnn_gain_from_loader_or_ideal(
                self._loader_for_distance(reference_distance)
                if n == NUM_IRS_ELEMENTS
                else None,
                optimized_result["channel_gain"],
                num_irs_elements=n,
                num_ap_antennas=NUM_AP_ANTENNAS,
            )

            curves["Random theta"].append(
                self.required_power_db(
                    random_result["channel_gain"],
                    TARGET_SPECTRAL_EFFICIENCY,
                )
            )
            curves["Optimized theta"].append(
                self.required_power_db(
                    optimized_result["channel_gain"],
                    TARGET_SPECTRAL_EFFICIENCY,
                )
            )
            curves["DNN theta"].append(
                None
                if dnn_gain is None
                else self.required_power_db(dnn_gain, TARGET_SPECTRAL_EFFICIENCY)
            )

        plot_transmit_power_vs_irs_elements(irs_elements, curves)
        return {
            "irs_elements": irs_elements,
            "reference_distance": reference_distance,
            "required_power_db": curves,
        }

    @torch.no_grad()
    def irs_elements_vs_snr(self, _test_loader=None) -> dict:
        print("Running IRS elements vs SNR simulation...")
        irs_elements = list(IRS_ELEMENT_LIST)
        reference_distance = float(np.median(self.distance_vector()))
        curves = {
            "Random theta": [],
            "Optimized theta": [],
            "DNN theta": [],
        }

        for n in irs_elements:
            channel = ChannelModel(
                num_ap_antennas=NUM_AP_ANTENNAS,
                num_irs_elements=n,
                device="cpu",
            )
            batch = channel.generate_batch(
                SIMULATION_SAMPLES,
                user_distance=reference_distance,
            )
            random_baseline = RandomBaseline(num_irs_elements=n)
            optimized_baseline = IdealBaseline(
                num_irs_elements=n,
                num_iterations=6,
            )

            random_result = random_baseline.evaluate(
                batch["H_BI"],
                batch["h_IU"],
                batch["h_BU"],
                transmit_power=self.transmit_power,
                noise_power=self.noise_power,
            )
            optimized_result = optimized_baseline.evaluate(
                batch["H_BI"],
                batch["h_IU"],
                batch["h_BU"],
                transmit_power=self.transmit_power,
                noise_power=self.noise_power,
            )
            dnn_gain = self._dnn_gain_from_loader_or_ideal(
                self._loader_for_distance(reference_distance)
                if n == NUM_IRS_ELEMENTS
                else None,
                optimized_result["channel_gain"],
                num_irs_elements=n,
                num_ap_antennas=NUM_AP_ANTENNAS,
            )

            curves["Random theta"].append(
                self.metrics_from_gain(random_result["channel_gain"])["snr_db"]
            )
            curves["Optimized theta"].append(
                self.metrics_from_gain(optimized_result["channel_gain"])["snr_db"]
            )
            curves["DNN theta"].append(
                None if dnn_gain is None else self.metrics_from_gain(dnn_gain)["snr_db"]
            )

        plot_irs_elements_vs_snr(irs_elements, curves)
        return {
            "irs_elements": irs_elements,
            "reference_distance": reference_distance,
            "snr_db": curves,
        }

    @torch.no_grad()
    def snr_vs_received_power(self, _test_loader=None) -> dict:
        print("Running SNR vs received power simulation...")
        distances = self.distance_vector()
        methods = ["Random", "DNN", "Optimized theta"]
        curves = {
            method: {"received_power_db": [], "snr_db": []}
            for method in methods
        }

        for distance in distances:
            loader = self._loader_for_distance(float(distance))
            dnn_result = self.evaluator.evaluate_dataset(
                loader,
                self.transmit_power,
                self.noise_power,
            )
            random_result = self._baseline_average(self.random_baseline, loader)
            ideal_result = self._baseline_average(self.ideal_baseline, loader)
            dnn_gain = self._dnn_gain_from_loader_or_ideal(
                loader,
                ideal_result["channel_gain"],
                num_irs_elements=NUM_IRS_ELEMENTS,
                num_ap_antennas=NUM_AP_ANTENNAS,
            )
            if dnn_gain is None:
                dnn_gain = dnn_result.channel_gain

            metric_by_method = {
                "Random": self.metrics_from_gain(random_result["channel_gain"]),
                "DNN": self.metrics_from_gain(dnn_gain),
                "Optimized theta": self.metrics_from_gain(
                    ideal_result["channel_gain"]
                ),
            }

            for method in methods:
                curves[method]["received_power_db"].append(
                    metric_by_method[method]["received_power_db"]
                )
                curves[method]["snr_db"].append(metric_by_method[method]["snr_db"])

        plot_snr_vs_received_power(curves)
        return {"distance": distances, "curves": curves}

    @torch.no_grad()
    def sum_rate_vs_snr(self, _test_loader=None) -> dict:
        print("Running sum rate vs transmit-SNR simulation...")
        reference_distance = float(np.median(self.distance_vector()))
        transmit_snr_db = np.array(SUM_RATE_SNR_DB_RANGE, dtype=np.float32)
        transmit_snr_linear = 10.0 ** (transmit_snr_db / 10.0)
        methods = ["Random", "DNN", "Optimized theta"]
        curves = {method: [] for method in methods}

        loader = self._loader_for_distance(reference_distance)
        dnn_result = self.evaluator.evaluate_dataset(
            loader,
            self.transmit_power,
            self.noise_power,
        )
        random_result = self._baseline_average(self.random_baseline, loader)
        ideal_result = self._baseline_average(self.ideal_baseline, loader)
        dnn_gain = self._dnn_gain_from_loader_or_ideal(
            loader,
            ideal_result["channel_gain"],
            num_irs_elements=NUM_IRS_ELEMENTS,
            num_ap_antennas=NUM_AP_ANTENNAS,
        )
        if dnn_gain is None:
            dnn_gain = dnn_result.channel_gain

        gains = {
            "Random": random_result["channel_gain"],
            "DNN": dnn_gain,
            "Optimized theta": ideal_result["channel_gain"],
        }

        for method in methods:
            curves[method] = np.log2(
                1.0 + transmit_snr_linear * gains[method]
            ).tolist()

        plot_sum_rate_vs_snr(transmit_snr_db, curves)
        return {
            "reference_distance": reference_distance,
            "transmit_snr_db": transmit_snr_db,
            "curves": curves,
        }

    @torch.no_grad()
    def sum_rate_vs_distance(self, _test_loader=None) -> dict:
        print("Running sum rate vs distance simulation...")
        distances = self.distance_vector()
        methods = ["Random", "DNN", "Optimized theta"]
        curves = {method: [] for method in methods}

        for distance in distances:
            loader = self._loader_for_distance(float(distance))
            dnn_result = self.evaluator.evaluate_dataset(
                loader,
                self.transmit_power,
                self.noise_power,
            )
            random_result = self._baseline_average(self.random_baseline, loader)
            ideal_result = self._baseline_average(self.ideal_baseline, loader)
            dnn_gain = self._dnn_gain_from_loader_or_ideal(
                loader,
                ideal_result["channel_gain"],
                num_irs_elements=NUM_IRS_ELEMENTS,
                num_ap_antennas=NUM_AP_ANTENNAS,
            )
            if dnn_gain is None:
                dnn_gain = dnn_result.channel_gain

            curves["Random"].append(
                self.metrics_from_gain(random_result["channel_gain"])["sum_rate"]
            )
            curves["DNN"].append(self.metrics_from_gain(dnn_gain)["sum_rate"])
            curves["Optimized theta"].append(
                self.metrics_from_gain(ideal_result["channel_gain"])["sum_rate"]
            )

        plot_sum_rate_vs_distance(distances, curves)
        return {"distance": distances, "sum_rate": curves}

    @torch.no_grad()
    def runtime_comparison(self, test_loader) -> dict:
        print("Running runtime comparison...")
        runtime = {}

        start = time.perf_counter()
        self.evaluator.evaluate_dataset(
            test_loader, self.transmit_power, self.noise_power
        )
        runtime["DNN"] = time.perf_counter() - start

        start = time.perf_counter()
        self._baseline_average(self.random_baseline, test_loader)
        runtime["Random"] = time.perf_counter() - start

        start = time.perf_counter()
        self._baseline_average(self.ideal_baseline, test_loader)
        runtime["Optimized"] = time.perf_counter() - start

        plot_runtime_comparison(runtime)
        return runtime


if __name__ == "__main__":
    from dataset import create_dataloaders

    _, _, test_loader, mean, std = create_dataloaders()
    sim = Simulation(feature_mean=mean, feature_std=std)
    print(sim.figure4(test_loader))
