# Effect of each deviation from the project description on one well:
# left as in the description, right as in model.py. Needs numpy and matplotlib.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import model as m


def main(well="b"):
    root = Path(__file__).resolve().parent
    out_dir = root / "deviations"
    out_dir.mkdir(exist_ok=True)
    inputs = m.project_inputs()

    tracks = {w: m.load_track(root, w) for w in (inputs["injector"], *inputs["producers"])}
    fault = np.loadtxt(root / "coordinates" / "fault.txt", skiprows=1)
    path = m.flow_paths(tracks, fault, inputs["injector"])[well]
    btc = m.prepare_btc(*m.load_btc(root, well))
    case = {"btc": btc, "path": path, "table_1": inputs["table_1"][well], "mu": inputs["mu"]}
    curves = model_curves(inputs, path, btc)
    dz = inputs["table_1"][well][0]
    dz_path = m.scaled(path, dz / path["length"])
    dz_curves = model_curves(inputs, dz_path, btc)
    four = ["sauty", "single", "matrix", "houseworth"]

    figures = [
        ("01_sauty_radial_flow", "With Sauty radial flow (Eq. 23)", "Without Sauty radial flow",
         [curves[n] for n in ["radial", *four]], [curves[n] for n in four], {}),
        ("02_single_fracture_dispersion", "B&O single fracture, Taylor dispersion only",
         "B&O single fracture, Taylor + alpha_L = 150 m",
         [curves["single_taylor"]], [curves["single"]], {}),
        ("03_path_length", f"Path length = Table 1 dz = {dz:.0f} m",
         f"Path length = fault distance L = {path['length']:.0f} m",
         [dz_curves[n] for n in four], [curves[n] for n in four], {"path": dz_path}),
        ("04_fitted_dispersivity", "Sauty, alpha_L fitted", "Sauty, alpha_L = 150 m (Table 2)",
         [curves["sauty_free"]], [curves["sauty"]], {}),
        ("05_data_cleaning", "Raw data, equal weights",
         "Zeros dropped, background removed, time weights",
         [curves[n] for n in four], [curves[n] for n in four], {"btc": raw_btc(root, well)}),
    ]
    for name, left_title, right_title, left, right, left_case in figures:
        plot_pair((left_title, right_title), left, right, {**case, **left_case}, case,
                  out_dir / f"{name}_{well}.png")


# Shapes for both sides of the comparisons.
def model_curves(inputs, path, btc):
    models = m.build_models(inputs, path, btc["t"][-1], btc["t_peak"])
    names = dict(zip(["sauty", "single", "matrix", "houseworth"], models))
    curves = {key: {"label": name, **models[name]} for key, name in names.items()}
    alpha_L, D_0, h = inputs["alpha_L"], inputs["D_0"], inputs["h_single"]
    length = path["length"]
    dx, dy = np.abs(path["vector"][:2])
    travel = curves["sauty"]["priors"][0]
    curves["radial"] = {"label": "Eq. 23 - radial flow, Sauty (1980)", "style": {"ls": "-", "lw": 1.6},
                        "shape": lambda t, t_c: m.bullivant_single_fracture(t, t_c, length / alpha_L),
                        "priors": [travel]}
    curves["single_taylor"] = {
        **curves["single"],
        "shape": lambda t, t_m: m.bullivant_single_fracture(t, t_m, 210.0 * D_0 * t_m / h**2)}
    # alpha_T = 0.2 alpha_L as in Table 2.
    curves["sauty_free"] = {
        **curves["sauty"],
        "shape": lambda t, t_c, a_L: m.sauty_uniform(
            length / t_c * t / a_L, np.sqrt(dx**2 / a_L**2 + dy**2 / (0.2 * a_L**2))),
        "priors": [travel, (1.0, alpha_L, 2000.0)],
        "note": lambda theta: f", alpha_L {theta[1]:.0f} m"}
    return curves


# All readings, zeros included, normalised by the largest one, equal weights.
def raw_btc(root, well):
    data = np.loadtxt(root / "tracer_data" / f"{well}.txt", skiprows=2)
    data = data[np.argsort(data[:, 1], kind="stable")]
    t, c = data[:, 1], data[:, 0]
    return {"t": t, "y": c / c.max(), "weights": np.ones_like(t), "t_peak": t[np.argmax(c)]}


def plot_pair(titles, left, right, left_case, right_case, path):
    t_line = np.linspace(0.0, 1000.0, 2001)
    with plt.rc_context(m.figure_style()):
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), sharey=True)
        for ax, curves, case, title in zip(axes, (left, right), (left_case, right_case), titles):
            btc = case["btc"]
            ax.plot(btc["t"], btc["y"], "o", color="k", mfc="none", ms=3.0, mew=0.5,
                    label="Measurement")
            for curve in curves:
                fit = m.fit_model(curve["shape"], curve["priors"], btc)
                k = m.permeability(case["path"]["length"] / fit["theta"][0], *case["table_1"], case["mu"])
                note = curve["note"](fit["theta"]) if "note" in curve else ""
                ax.plot(t_line, curve["shape"](t_line, *fit["theta"]), color="k",
                        label=f"{curve['label']}\nRMSE {fit['rmse']:.3f}, k {k / 9.869233e-16:.0f} mD{note}",
                        **curve["style"])
            ax.set_xlim(0.0, 1000.0)
            ax.set_ylim(0.0, 1.1)
            ticks = np.round(np.arange(0.0, 1.01, 0.2), 1)
            ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
            ax.set_xlabel("time (days)")
            ax.set_title(title, fontsize=11)
            ax.legend(loc="upper right", fontsize=7)
        axes[0].set_ylabel("$c/c_{max}$")
        fig.savefig(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
