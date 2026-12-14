"""Plot the raw residual checkpoints from the initialization pilot."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "results"
METHODS = ("cold", "original", "price-calibrated", "capacity-repaired")
COLORS = {
    "cold": "#4477AA",
    "original": "#CC6677",
    "price-calibrated": "#228833",
    "capacity-repaired": "#AA3377",
}
CASES = ("abilene", "geant", "germany50")
LABELS = {"cold": "Cold", "original": "Warm: original",
          "price-calibrated": "Warm: price calibrated",
          "capacity-repaired": "Warm: capacity repaired"}
EPS = 1e-12


def main():
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 11), constrained_layout=True)
    titles = ("Primal feasibility components", "Dual stationarity by variable",
              "Large-demand batch residuals")
    for ax, title in zip(axes[0], titles):
        ax.set_title(title)
    for row, case in enumerate(CASES):
        for method in METHODS:
            path = ROOT / case / f"{method}.jsonl"
            if not path.exists():
                continue
            data = [json.loads(line) for line in path.read_text().splitlines()]
            color = COLORS[method]
            alpha = 0.95 if method == "cold" else 0.85
            x = [max(d["iteration"], 1) for d in data]
            for key, label, style in (
                ("rp_flow_abs", "flow balance", "-"),
                ("rp_capacity_abs", "capacity", "--"),
            ):
                axes[row, 0].plot(x, [max(d[key], EPS) for d in data],
                                  style, color=color, alpha=alpha,
                                  label=f"{LABELS[method]}: {label}")
            for key, label, style in (
                ("rd_x_abs", "x", "-"),
                ("rd_X_abs", "X", "--"),
                ("rd_y_abs", "y", ":"),
            ):
                axes[row, 1].plot(x, [max(d[key], EPS) for d in data],
                                  style, color=color, alpha=alpha,
                                  label=f"{LABELS[method]}: {label}")
            for group, style in (("p90_p99", "-"), ("p99_plus", "--")):
                for kind, shade in (("flow", 0.58), ("dual", 1.0)):
                    key = f"large_{group}_{kind}_abs"
                    axes[row, 2].plot(x, [max(d[key], EPS) for d in data],
                                      style, color=color, alpha=shade,
                                      label=f"{LABELS[method]}: {group} {kind}")
        for col, ax in enumerate(axes[row]):
            ax.set_yscale("log")
            ax.set_xscale("log")
            ax.grid(True, which="both", alpha=0.2)
            ax.set_ylabel(f"{case}\nabsolute residual")
            ax.set_xlabel("iteration")
            if row == 0:
                ax.legend(fontsize=6.5, ncol=2)
    fig.suptitle("TV-MCNF PDHG initialization pilot (absolute residual checkpoints)")
    output = Path(__file__).resolve().parent / "residual_trajectories.png"
    fig.savefig(output, dpi=180)
    print(output)


if __name__ == "__main__":
    main()
