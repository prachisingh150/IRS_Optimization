"""Plotting helpers for the IRS-DNN experiments."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import FIGURES_DIR, PLOTS_DIR


METHOD_STYLES = {
    "Random": {"color": "#c8c300", "marker": "o", "linestyle": "-", "zorder": 2},
    "Random theta": {"color": "#c8c300", "marker": "o", "linestyle": "-", "zorder": 2},
    "DNN": {"color": "#003cff", "marker": "o", "linestyle": "-", "zorder": 4},
    "ANN optimised": {"color": "#003cff", "marker": "o", "linestyle": "-", "zorder": 4},
    "Optimized": {"color": "#ff0000", "marker": "o", "linestyle": "-", "zorder": 5},
    "Optimized theta": {"color": "#ff0000", "marker": "o", "linestyle": "-", "zorder": 5},
    "Optimal": {"color": "#ff0000", "marker": "o", "linestyle": "-", "zorder": 5},
}


def _style_for(label: str) -> dict:
    label = str(label)
    if label.startswith("DNN") or label.startswith("ANN"):
        return METHOD_STYLES["DNN"]
    if label.startswith("Optimal"):
        return METHOD_STYLES["Optimal"]
    return METHOD_STYLES.get(label, {})


class Plotter:
    def __init__(self, save_dir: str = FIGURES_DIR) -> None:
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def _save(self, filename: str) -> str:
        path = os.path.join(self.save_dir, filename)
        plt.tight_layout()
        plt.savefig(path, dpi=300)
        plt.close()
        print(f"Saved: {path}")
        return path

    def plot_figure4(self, irs_elements, gain_curves: dict) -> str:
        plt.figure(figsize=(6, 4))
        for label, values in gain_curves.items():
            clean_x = []
            clean_y = []
            for x_value, y_value in zip(irs_elements, values):
                if y_value is not None:
                    clean_x.append(x_value)
                    clean_y.append(y_value)

            if len(clean_x) == 1:
                style = _style_for(label)
                plt.scatter(
                    clean_x,
                    clean_y,
                    s=70,
                    label=label,
                    color=style.get("color"),
                    marker=style.get("marker", "o"),
                    zorder=style.get("zorder", 3),
                )
            elif clean_x:
                plt.plot(clean_x, clean_y, label=label, **_style_for(label))

        plt.xlabel("Number of IRS elements (N)")
        plt.ylabel("Objective")
        plt.title("M = 1")
        plt.grid(True, alpha=0.35)
        plt.legend()
        return self._save("figure4.png")

    def plot_figure5(self, distance, power_curves: dict) -> str:
        plt.figure(figsize=(6, 4))
        for label, values in power_curves.items():
            plt.plot(distance, values, marker="o", label=str(label))
        plt.xlabel("d1 distance (m)")
        plt.ylabel("Required transmit power (dB)")
        plt.title("Figure 5: Required Power vs Distance")
        plt.grid(True, alpha=0.35)
        plt.legend()
        return self._save("figure5.png")

    def plot_figure6(self, distance, rate_curves: dict) -> str:
        plt.figure(figsize=(6, 4))
        for label, values in rate_curves.items():
            plt.plot(distance, values, marker="s", label=f"R={label}")
        plt.xlabel("d1 distance (m)")
        plt.ylabel("Required transmit power (dB)")
        plt.title("Figure 6: Spectral Efficiency Effect")
        plt.grid(True, alpha=0.35)
        plt.legend()
        return self._save("figure6.png")

    def plot_figure7(self, distance, irs_curves: dict) -> str:
        plt.figure(figsize=(6, 4))
        for label, values in irs_curves.items():
            plt.plot(distance, values, marker="^", label=str(label))
        plt.xlabel("d1 distance (m)")
        plt.ylabel("Required transmit power (dB)")
        plt.title("Figure 7: IRS Size Effect")
        plt.grid(True, alpha=0.35)
        plt.legend()
        return self._save("figure7.png")

    def plot_runtime(self, runtime_dict: dict) -> str:
        plt.figure(figsize=(6, 4))
        plt.bar(runtime_dict.keys(), runtime_dict.values(), color="#4c6f96")
        plt.ylabel("Runtime (seconds)")
        plt.title("Runtime Comparison")
        return self._save("runtime.png")

    def plot_training_loss(self, train_loss, val_loss=None) -> str:
        plt.figure(figsize=(6, 4))
        plt.plot(train_loss, label="Training")
        if val_loss is not None:
            plt.plot(val_loss, label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Curve")
        plt.grid(True, alpha=0.35)
        plt.legend()
        return self._save("training_loss.png")

    def plot_metric_comparison(self, distance, metric_curves: dict) -> str:
        metric_titles = {
            "channel_gain": "Channel Gain",
            "snr_db": "SNR (dB)",
            "sum_rate": "Achievable / Sum Rate (bit/s/Hz)",
            "energy_efficiency": "Energy Efficiency (bit/s/Hz/W)",
            "spectral_efficiency": "Spectral Efficiency (bit/s/Hz)",
        }

        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        axes = axes.reshape(-1)

        for index, (metric, title) in enumerate(metric_titles.items()):
            ax = axes[index]
            for method, values in metric_curves[metric].items():
                ax.plot(distance, values, label=method, **_style_for(method))
            ax.set_title(title)
            ax.set_xlabel("d1 distance (m)")
            ax.grid(True, alpha=0.35)
            ax.legend(fontsize=8)

        axes[-1].axis("off")
        fig.suptitle("IRS Theta Optimization Performance Metrics", y=1.02)
        return self._save("performance_metrics.png")

    def plot_transmit_power_vs_irs_elements(
        self,
        irs_elements,
        power_curves: dict,
    ) -> str:
        plt.figure(figsize=(6, 4))
        for label, values in power_curves.items():
            clean_x = []
            clean_y = []
            for x_value, y_value in zip(irs_elements, values):
                if y_value is not None:
                    clean_x.append(x_value)
                    clean_y.append(y_value)

            if len(clean_x) == 1:
                style = _style_for(label)
                plt.scatter(
                    clean_x,
                    clean_y,
                    s=70,
                    label=label,
                    color=style.get("color"),
                    marker=style.get("marker", "o"),
                    zorder=style.get("zorder", 3),
                )
            else:
                plt.plot(clean_x, clean_y, label=label, **_style_for(label))

        plt.xlabel("Number of IRS elements (N)")
        plt.ylabel("Required transmit power (dB)")
        plt.title("Transmit Power vs IRS Elements")
        plt.grid(True, alpha=0.35)
        plt.legend()
        return self._save("transmit_power_vs_irs_elements.png")

    def plot_irs_elements_vs_snr(
        self,
        irs_elements,
        snr_curves: dict,
    ) -> str:
        plt.figure(figsize=(6, 4))
        for label, values in snr_curves.items():
            clean_x = []
            clean_y = []
            for x_value, y_value in zip(irs_elements, values):
                if y_value is not None:
                    clean_x.append(x_value)
                    clean_y.append(y_value)

            if len(clean_x) == 1:
                style = _style_for(label)
                plt.scatter(
                    clean_x,
                    clean_y,
                    s=70,
                    label=label,
                    color=style.get("color"),
                    marker=style.get("marker", "o"),
                    zorder=style.get("zorder", 3),
                )
            else:
                plt.plot(clean_x, clean_y, label=label, **_style_for(label))

        plt.xlabel("Number of IRS elements (N)")
        plt.ylabel("SNR (dB)")
        plt.title("IRS Elements vs SNR")
        plt.grid(True, alpha=0.35)
        plt.legend()
        return self._save("irs_elements_vs_snr.png")

    def plot_snr_vs_received_power(self, curves: dict) -> str:
        plt.figure(figsize=(6, 4))
        for method, values in curves.items():
            plt.plot(
                values["received_power_db"],
                values["snr_db"],
                label=method,
                **_style_for(method),
            )
        plt.xlabel("Received power (dB)")
        plt.ylabel("SNR (dB)")
        plt.title("SNR vs Received Power")
        plt.grid(True, alpha=0.35)
        plt.legend()
        return self._save("snr_vs_received_power.png")

    def plot_sum_rate_vs_snr(self, snr_db, curves: dict) -> str:
        plt.figure(figsize=(6, 4))
        for method, values in curves.items():
            plt.plot(snr_db, values, label=method, **_style_for(method))
        plt.xlabel("Transmit SNR P_tx/N0 (dB)")
        plt.ylabel("Sum rate (bit/s/Hz)")
        plt.title("Sum Rate vs Transmit SNR")
        plt.grid(True, alpha=0.35)
        plt.legend()
        return self._save("sum_rate_vs_snr.png")

    def plot_sum_rate_vs_distance(self, distance, curves: dict) -> str:
        plt.figure(figsize=(6, 4))
        for method, values in curves.items():
            plt.plot(distance, values, label=method, **_style_for(method))
        plt.xlabel("d1 distance (m)")
        plt.ylabel("Sum rate (bit/s/Hz)")
        plt.title("Sum Rate vs Distance")
        plt.grid(True, alpha=0.35)
        plt.legend()
        return self._save("sum_rate_vs_distance.png")


_figure_plotter = Plotter(FIGURES_DIR)
_training_plotter = Plotter(PLOTS_DIR)


def plot_figure4(irs_elements, gain_curves):
    return _figure_plotter.plot_figure4(irs_elements, gain_curves)


def plot_figure5(distance, power_curves):
    return _figure_plotter.plot_figure5(distance, power_curves)


def plot_figure6(distance, rate_curves):
    return _figure_plotter.plot_figure6(distance, rate_curves)


def plot_figure7(distance, irs_curves):
    return _figure_plotter.plot_figure7(distance, irs_curves)


def plot_runtime_comparison(runtime_dict):
    return _figure_plotter.plot_runtime(runtime_dict)


def plot_training_loss(train_loss, val_loss=None):
    return _training_plotter.plot_training_loss(train_loss, val_loss)


def plot_metric_comparison(distance, metric_curves):
    return _figure_plotter.plot_metric_comparison(distance, metric_curves)


def plot_transmit_power_vs_irs_elements(irs_elements, power_curves):
    return _figure_plotter.plot_transmit_power_vs_irs_elements(
        irs_elements,
        power_curves,
    )


def plot_irs_elements_vs_snr(irs_elements, snr_curves):
    return _figure_plotter.plot_irs_elements_vs_snr(
        irs_elements,
        snr_curves,
    )


def plot_snr_vs_received_power(curves):
    return _figure_plotter.plot_snr_vs_received_power(curves)


def plot_sum_rate_vs_snr(snr_db, curves):
    return _figure_plotter.plot_sum_rate_vs_snr(snr_db, curves)


def plot_sum_rate_vs_distance(distance, curves):
    return _figure_plotter.plot_sum_rate_vs_distance(distance, curves)
