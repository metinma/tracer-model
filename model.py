# Analytical tracer models fitted to the A1 tracer test (PETE 490). Needs numpy and matplotlib.
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    fig_dir = root / "figures"
    fig_dir.mkdir(exist_ok=True)
    inputs = project_inputs()

    tracks = {w: load_track(root, w) for w in (inputs["injector"], *inputs["producers"])}
    fault = np.loadtxt(root / "coordinates" / "fault.txt", skiprows=1)
    paths = flow_paths(tracks, fault, inputs["injector"])
    plot_field(tracks, fault, paths, fig_dir / "field.png")

    records = {w: load_btc(root, w) for w in inputs["producers"]}
    btcs = {w: prepare_btc(*record) for w, record in records.items()}
    inputs["h_bo_matrix"] = fit_shared_aperture(btcs, paths, inputs)
    fits = {w: fit_well(btc, paths[w]["length"], inputs["table_1"][w], inputs)
            for w, btc in btcs.items()}
    for well, btc in btcs.items():
        plot_fits(btc, fits[well], fig_dir / f"fit_{well}.png")

    sensitivity = sensitivity_analysis(records, paths, fits, inputs)
    plot_permeability(fits, sensitivity, fig_dir / "permeability.png")
    plot_sensitivity(sensitivity, fig_dir / "sensitivity.png")
    outcomes = outcome_rows(fits, paths, sensitivity)
    (root / "outcomes.csv").write_text("\n".join(",".join(r) for r in outcomes) + "\n")
    report = results_report(fits, paths, sensitivity, outcomes, inputs)
    (root / "results.txt").write_text(report)
    print(report)


# Times in days, lengths in metres.
def project_inputs():
    return {
        "injector": "a1",
        "producers": ("b", "c", "d", "e", "f"),
        # Table 1: A1 -> producer, (dz [m], dP [MPa]), used as given.
        "table_1": {"b": (750.0, 7.0), "f": (1000.0, 8.0), "e": (1400.0, 9.5),
                    "d": (1500.0, 10.0), "c": (1600.0, 11.0)},
        # Table 2, held fixed in the fits.
        "alpha_L": 150.0,           # Sauty, longitudinal dispersivity [m]
        "alpha_T": 0.2 * 150.0,     # Sauty, transverse dispersivity [m]
        "h_single": 3e-3,           # B&O single fracture, aperture [m]
        "h_bo_matrix": 3e-3,        # B&O fracture-matrix, aperture [m]; replaced by fit_shared_aperture
        "phi_m": 0.005,             # B&O fracture-matrix, matrix porosity (also used for Houseworth)
        "h_houseworth": 2e-4,       # Houseworth, aperture [m]
        # Assumed, not in the description.
        "D_0": 1e-9 * 86400.0,      # molecular diffusion in fracture water [m2/day]
        "D_m": 1e-9 * 86400.0,      # pore diffusion in the matrix [m2/day]
        "mu": 2e-4,                 # water viscosity at about 150 C [Pa s]
    }


# ---------------------------------------------------------------- data

# Time [days] and concentration [ppb], zero readings (probe dropouts) removed.
def load_btc(root, well):
    data = np.loadtxt(root / "tracer_data" / f"{well}.txt", skiprows=2)
    data = data[data[:, 0] > 0.0]
    order = np.argsort(data[:, 1], kind="stable")
    return data[order, 1], data[order, 0]


def load_track(root, well):
    return np.loadtxt(root / "coordinates" / f"{well}.txt", skiprows=1)


# Background removed, normalised by the running-median peak,
# samples weighted by the time interval they cover.
def prepare_btc(t, c, background_percentile=5.0, window=5, time_weights=True):
    c = c - np.percentile(c, background_percentile)
    padded = np.pad(c, window // 2, mode="edge")
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
    i_peak = np.argmax(smooth)

    edges = np.concatenate(([t[0]], (t[1:] + t[:-1]) / 2.0, [t[-1]]))
    weights = np.diff(edges) if time_weights else np.ones_like(t)
    return {"t": t, "y": c / smooth[i_peak], "weights": weights / weights.mean(),
            "t_peak": t[i_peak]}


# ---------------------------------------------------------------- geometry

# Straight path in the fault from the injector's crossing to each producer's.
def flow_paths(tracks, fault, injector):
    points = {w: fault_crossing(track, fault) for w, track in tracks.items()}
    paths = {}
    for well, point in points.items():
        if well == injector:
            continue
        vector = point - points[injector]
        length = np.linalg.norm(vector)
        x, y, z = vector / length
        paths[well] = {"length": length, "direction": vector / length, "point": point,
                       "azimuth": np.degrees(np.arctan2(x, y)) % 360.0,
                       "plunge": np.degrees(np.arcsin(-z))}
    paths[injector] = {"point": points[injector]}
    return paths


# Fault depth under the track by inverse-distance interpolation;
# closest approach if the well never crosses.
def fault_crossing(track, fault, step=2.0, neighbours=4, max_gap=75.0):
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(track, axis=0), axis=1))))
    s_new = np.arange(0.0, s[-1], step)
    path = np.column_stack([np.interp(s_new, s, track[:, i]) for i in range(3)])

    distance = np.linalg.norm(path[:, None, :2] - fault[None, :, :2], axis=2)
    nearest = np.argsort(distance, axis=1)[:, :neighbours]
    d = np.take_along_axis(distance, nearest, axis=1)
    weights = 1.0 / np.maximum(d, 1e-6)
    z_fault = np.sum(weights * fault[nearest, 2], axis=1) / weights.sum(axis=1)

    inside = d[:, 0] < max_gap
    path, height = path[inside], path[inside, 2] - z_fault[inside]
    crossings = np.nonzero(np.diff(np.sign(height)))[0]
    if len(crossings) == 0:
        return path[np.argmin(np.abs(height))]
    i = crossings[0]
    f = height[i] / (height[i] - height[i + 1])
    return path[i] + f * (path[i + 1] - path[i])


# ---------------------------------------------------------------- analytical models
# Each returns C/C_max, scaled so that its peak is 1.

def peak_scaled(log_shape, x, x_peak):
    return np.exp(log_shape(np.maximum(x, 1e-12)) - log_shape(x_peak))


# Sauty (1980) Eqs. 39-42, 2-D uniform flow; P = L / alpha_L, y_R = 0 on the flow axis.
def sauty_uniform(t, t_c, P, y_R=0.0):
    a2 = P**2 + y_R**2                                      # Eq. 33

    def log_shape(x):                                       # Eq. 39
        return -np.log(x) - (a2 + x**2) / (4.0 * x)

    return peak_scaled(log_shape, P * t / t_c, np.sqrt(a2 + 4.0) - 2.0)   # Eqs. 32, 41


# Bullivant & O'Sullivan (1989) Eqs. 8-9, single fracture.
def bullivant_single_fracture(t, t_m, Pe):
    def log_shape(x):
        return -1.5 * np.log(x) - Pe * (1.0 - x) ** 2 / (4.0 * x)

    return peak_scaled(log_shape, t / t_m, np.sqrt(1.0 + 9.0 / Pe**2) - 3.0 / Pe)


# Houseworth et al. (2013) Eq. 57 with the source in the fracture;
# k = 0 gives Bullivant & O'Sullivan (1989) Eq. 17.
def houseworth(t, t_b, w, k=0.0):
    s = t - t_b
    after = s > 0.0
    s_peak = 2.0 * (t_b / w) / (1.5 + np.sqrt(2.25 + 4.0 * k / w))

    def log_shape(x):
        return -1.5 * np.log(x) - t_b / (w * x) - k * x / t_b

    return np.where(after, peak_scaled(log_shape, np.where(after, s, 1.0), s_peak), 0.0)


# Table 2 values fixed; theta[0] of each shape is the travel time [days].
def build_models(inputs, length, t_end, t_peak):
    alpha_L, D_0, D_m, phi_m = (inputs[k] for k in ("alpha_L", "D_0", "D_m", "phi_m"))
    P = length / alpha_L
    travel = np.geomspace(1.0, 10.0 * t_end, 300)
    before_peak = np.geomspace(1.0, t_peak, 300)
    cross_flow = np.concatenate(([0.0], np.geomspace(1e-3, 1e2, 40)))

    # B&O Eq. 4 (Taylor) plus mechanical dispersion alpha_L u.
    def pe_single(t_m):
        u = length / t_m
        return length / (alpha_L + u * inputs["h_single"] ** 2 / (210.0 * D_0))

    # B&O Eqs. 13-14 (bulk matrix diffusivity phi_m D_m).
    def w_matrix(h, t_b):
        return h**2 / (t_b * D_m * phi_m**2)

    return {
        "Uniform porous - Sauty (1980)": {
            "short": "Sauty uniform",
            "shape": lambda t, t_c: sauty_uniform(t, t_c, P),
            "grids": [travel],
            "dispersivity": lambda t_c: alpha_L,
            "alpha_T": inputs["alpha_T"], "aperture": None, "porosity": None,
            "uncertain": ("alpha_L",),
            "style": {"ls": "--"}},
        "Single fracture - Bullivant & Sul.(1989)": {
            "short": "B&O single fracture",
            "shape": lambda t, t_m: bullivant_single_fracture(t, t_m, pe_single(t_m)),
            "grids": [travel],
            "dispersivity": lambda t_m: length / pe_single(t_m),
            "alpha_T": None, "aperture": inputs["h_single"], "porosity": None,
            "uncertain": ("alpha_L", "h_single"),
            "style": {"ls": "-."}},
        "Fracture-matrix - Bullivant & Sul. (1989)": {
            "short": "B&O fracture-matrix",
            "shape": lambda t, t_b: houseworth(t, t_b, w_matrix(inputs["h_bo_matrix"], t_b)),
            "grids": [before_peak],
            "dispersivity": None,
            "alpha_T": None, "aperture": inputs["h_bo_matrix"], "porosity": phi_m,
            "uncertain": ("h_bo_matrix", "phi_m", "D_m"),
            "style": {"ls": ":"}},
        "Fracture-matrix - Houseworth et al. (2013)": {
            "short": "Houseworth",
            "shape": lambda t, t_b, k: houseworth(t, t_b, w_matrix(inputs["h_houseworth"], t_b), k),
            "grids": [before_peak, cross_flow],
            "dispersivity": None,
            "alpha_T": None, "aperture": inputs["h_houseworth"], "porosity": phi_m,
            "uncertain": ("h_houseworth", "phi_m", "D_m"),
            "style": {"ls": "-", "marker": "x", "markevery": 50, "ms": 4}},
    }


# ---------------------------------------------------------------- fitting

def fit_well(btc, length, table_1_row, inputs):
    models = build_models(inputs, length, btc["t"][-1], btc["t_peak"])
    return {name: fit_and_derive(model, btc, length, table_1_row, inputs)
            for name, model in models.items()}


def fit_and_derive(model, btc, length, table_1_row, inputs):
    fit = fit_model(model["shape"], model["grids"], btc)
    t_travel = fit["theta"][0]
    v = length / t_travel
    k = permeability(v, *table_1_row, inputs["mu"])
    alpha = model["dispersivity"](t_travel) if model["dispersivity"] else None
    return {**fit, "model": model, "v": v, "k": k, "h_cubic": np.sqrt(12.0 * k),
            "alpha": alpha, "rel_error": fit["errors"][0] / t_travel}


# Weighted least squares; A solved exactly, theta on a refined grid,
# standard errors from s^2 (J^T J)^-1.
def fit_model(shape, grids, btc, refinements=4, points=21, amplitude_range=(0.0, 3.0)):
    t, y, weights = btc["t"], btc["y"], btc["weights"]

    def best_amplitude(theta):
        f = shape(t, *theta)
        A = np.sum(weights * f * y) / max(np.sum(weights * f * f), 1e-300)
        A = min(max(A, amplitude_range[0]), amplitude_range[1])
        return A, np.sum(weights * (A * f - y) ** 2)

    for _ in range(refinements + 1):
        theta = min(itertools.product(*grids), key=lambda th: best_amplitude(th)[1])
        grids = [refine(grid, value, points) for grid, value in zip(grids, theta)]
    A, cost = best_amplitude(theta)
    params = np.array([*theta, A])

    def residuals(p):
        return np.sqrt(weights) * (p[-1] * shape(t, *p[:-1]) - y)

    J = jacobian(residuals, params)
    s2 = cost / (len(t) - len(params))
    errors = np.sqrt(np.abs(np.diag(np.linalg.pinv(J.T @ J))) * s2)
    rmse = np.sqrt(np.mean((A * shape(t, *theta) - y) ** 2))
    aic = len(t) * np.log(cost / len(t)) + 2 * len(params)
    return {"theta": np.array(theta), "A": A, "errors": errors, "rmse": rmse, "aic": aic,
            "mse": cost / len(t)}


# One B&O fracture-matrix aperture [m] for the whole fault, fitted over all wells.
def fit_shared_aperture(btcs, paths, inputs, rounds=3):
    name = "Fracture-matrix - Bullivant & Sul. (1989)"

    def total_mse(h):
        changed = {**inputs, "h_bo_matrix": h}
        total = 0.0
        for well, btc in btcs.items():
            model = build_models(changed, paths[well]["length"], btc["t"][-1], btc["t_peak"])[name]
            total += fit_model(model["shape"], model["grids"], btc)["mse"]
        return total

    grid = np.geomspace(1e-5, 3e-3, 31)
    for _ in range(rounds):
        h = min(grid, key=total_mse)
        grid = refine(grid, h, 11)
    return h


def refine(grid, value, points):
    i = int(np.argmin(np.abs(grid - value)))
    return np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], points)


def jacobian(func, p, step=1e-5):
    columns = []
    for i in range(len(p)):
        dp = np.zeros_like(p)
        dp[i] = step * max(abs(p[i]), 1e-3)
        columns.append((func(p + dp) - func(p - dp)) / (2.0 * dp[i]))
    return np.column_stack(columns)


# Darcy with Table 1: v [m/day], dz [m], dP [MPa] -> k [m2]. For Sauty this is k / phi.
def permeability(v, dz, dP, mu):
    return mu * (v / 86400.0) * dz / (dP * 1e6)


# k / k0 per model, case and well. Viscosity needs no refit: k is proportional to it.
def sensitivity_analysis(records, paths, fits, inputs, viscosities=(1.4e-4, 2.8e-4)):
    symbols = {"alpha_L": "α_L", "h_single": "h", "h_bo_matrix": "h", "h_houseworth": "h",
               "phi_m": "φ_m", "D_0": "D_0", "D_m": "D_m"}
    mu_label = f"μ {viscosities[0] * 1e4:g}–{viscosities[1] * 1e4:g}×$10^{{-4}}$ Pa·s"
    result = {}
    for well, (t, c) in records.items():
        length, row = paths[well]["length"], inputs["table_1"][well]
        btc = prepare_btc(t, c)
        data_cases = [prepare_btc(t, c, background_percentile=0.0),
                      prepare_btc(t, c, background_percentile=10.0),
                      prepare_btc(t, c, time_weights=False)]
        for name, fit in fits[well].items():
            cases = [("L ±20%", inputs, length * f, btc) for f in (0.8, 1.2)]
            cases += [("background / weighting", inputs, length, b) for b in data_cases]
            cases += [(f"{symbols[key]} ×0.5 / ×2", {**inputs, key: inputs[key] * f}, length, btc)
                      for key in fit["model"]["uncertain"] for f in (0.5, 2.0)]
            by_case = result.setdefault(name, {})
            for label, changed, L, b in cases:
                model = build_models(changed, L, b["t"][-1], b["t_peak"])[name]
                k = fit_and_derive(model, b, L, row, changed)["k"]
                by_case.setdefault(label, {}).setdefault(well, []).append(k / fit["k"])
            by_case.setdefault(mu_label, {})[well] = [mu / inputs["mu"] for mu in viscosities]
    return result


# ---------------------------------------------------------------- report

# Final outcomes asked for in the project description, one row per well and model.
def outcome_rows(fits, paths, sensitivity):
    md = 9.869233e-16      # 1 mD in m2
    header = ["Well", "Model", "Azimuth (deg)", "Plunge (deg)", "v (m/d)", "v 95% (m/d)",
              "alpha_L (m)", "alpha_T (m)", "phi_m", "h model (mm)", "k (mD)", "k 95% (mD)",
              "k sensitivity (mD)", "k/k_min", "h cubic law (um)", "RMSE"]
    rows = [header]
    for well, well_fits in fits.items():
        path = paths[well]
        for name, f in well_fits.items():
            model, e = f["model"], 1.96 * f["rel_error"]
            ratios = [r for by_well in sensitivity[name].values() for r in by_well[well]]
            k_min = min(fits[w][name]["k"] for w in fits)
            rows.append([
                well.upper(), model["short"], f"{path['azimuth']:.0f}", f"{path['plunge']:.0f}",
                f"{f['v']:.2f}", f"{f['v'] * (1 - e):.2f}-{f['v'] * (1 + e):.2f}",
                "-" if f["alpha"] is None else f"{f['alpha']:.0f}",
                "-" if model["alpha_T"] is None else f"{model['alpha_T']:.0f}",
                "-" if model["porosity"] is None else f"{model['porosity']:g}",
                "-" if model["aperture"] is None else f"{model['aperture'] * 1e3:.3g}",
                f"{f['k'] / md:.0f}", f"{f['k'] * (1 - e) / md:.0f}-{f['k'] * (1 + e) / md:.0f}",
                f"{f['k'] * min(*ratios, 1.0) / md:.0f}-{f['k'] * max(*ratios, 1.0) / md:.0f}",
                f"{f['k'] / k_min:.1f}", f"{f['h_cubic'] * 1e6:.1f}", f"{f['rmse']:.3f}"])
    return rows


def results_report(fits, paths, sensitivity, outcomes, inputs):
    md = 9.869233e-16      # 1 mD in m2
    names = list(next(iter(fits.values())))
    short = {name: fits[inputs["producers"][0]][name]["model"]["short"] for name in names}

    rows = []
    for well, well_fits in fits.items():
        for name, f in well_fits.items():
            rows.append([well.upper(), short[name], f"{paths[well]['length']:.0f}",
                         f"{f['theta'][0]:.1f}", f"{f['A']:.2f}", f"{f['rmse']:.3f}", f"{f['aic']:.0f}"])
    fit_table = text_table(["Well", "Model", "L (m)", "t (d)", "A", "RMSE", "AIC"], rows)

    rows = []
    for name in names:
        k = {w: fits[w][name]["k"] for w in fits}
        best = sum(min(fits[w], key=lambda n: fits[w][n]["aic"]) == name for w in fits)
        w_max, w_min = max(k, key=k.get), min(k, key=k.get)
        rows.append([short[name], f"{np.mean([fits[w][name]['rmse'] for w in fits]):.3f}",
                     f"{best}/{len(fits)}",
                     f"{100 * max(fits[w][name]['rel_error'] for w in fits):.1f}",
                     f"{np.exp(np.mean(np.log(list(k.values())))) / md:.0f}",
                     f"{k[w_max] / k[w_min]:.1f} ({w_max.upper()}/{w_min.upper()})"])
    model_table = text_table(
        ["Model", "mean RMSE", "best AIC", "max SE t (%)", "k geomean (mD)", "k_max/k_min"], rows)

    rows = []
    for name, by_case in sensitivity.items():
        for label, by_well in by_case.items():
            ratios = [r for values in by_well.values() for r in values]
            rows.append([short[name], label.replace("$10^{-4}$", "10^-4"),
                         f"{min(ratios):.2f}", f"{max(ratios):.2f}"])
    sens_table = text_table(["Model", "Change", "k/k0 min", "k/k0 max"], rows)

    spread = max_angle([paths[w]["direction"] for w in inputs["producers"]])
    return "\n".join([
        "Final outcomes (also in outcomes.csv). Direction: A1 to producer in the fault.",
        "alpha_L, alpha_T, phi_m: Table 2 (alpha_L for B&O single fracture includes Taylor dispersion);",
        f"h model: Table 2, except B&O fracture-matrix ({inputs['h_bo_matrix'] * 1e3:.3f} mm, all wells);",
        "k: Darcy with Table 1; 95% from the fit; sensitivity: range over all changes below;",
        "k/k_min: anisotropy ratio against the slowest direction; h cubic law = sqrt(12 k)",
        text_table(outcomes[0], outcomes[1:]),
        "Fit details (L: A1-producer distance in the fault; t: fitted travel time; A: amplitude)",
        fit_table,
        "Model comparison (best AIC: wells where the model has the lowest AIC)",
        model_table,
        f"The A1-producer directions span {spread:.0f} deg, too narrow to resolve a permeability tensor.",
        "",
        "Sensitivity: k / k0 over the five wells",
        sens_table,
    ])


def max_angle(directions):
    d = np.array(directions)
    return np.degrees(np.arccos(np.clip(d @ d.T, -1.0, 1.0))).max()


def text_table(header, rows):
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    lines = ["  ".join(str(c).rjust(n) for c, n in zip(r, widths)) for r in [header, *rows]]
    return "\n".join([lines[0], "-" * len(lines[0]), *lines[1:], ""])


# ---------------------------------------------------------------- figures

# Figure 1 of the project description.
def figure_style():
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 11,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "grid.color": "0.85",
        "grid.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.color": "k",
        "lines.linewidth": 1.0,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }


def plot_fits(btc, fits, path):
    t_line = np.linspace(0.0, 1000.0, 2001)
    with plt.rc_context(figure_style()):
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.plot(btc["t"], btc["y"], "o", color="k", mfc="none", ms=3.5, mew=0.6,
                label="Measurement")
        for name, f in fits.items():
            ax.plot(t_line, f["A"] * f["model"]["shape"](t_line, *f["theta"]),
                    color="k", label=name, **f["model"]["style"])
        ax.set_xlim(0.0, 1000.0)
        ax.set_ylim(0.0, 1.1)
        ticks = np.round(np.arange(0.0, 1.01, 0.2), 1)
        ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
        ax.set_xlabel("time (days)")
        ax.set_ylabel("$c/c_{max}$")
        ax.legend(loc="upper right", handlelength=2.5)
        fig.savefig(path)
        plt.close(fig)


# Error bars: sensitivity range.
def plot_permeability(fits, sensitivity, path):
    wells = list(fits)
    names = list(fits[wells[0]])
    with plt.rc_context(figure_style()):
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        for j, (name, marker) in enumerate(zip(names, "osvx")):
            x = np.arange(len(wells)) + (j - (len(names) - 1) / 2) * 0.1
            k = np.array([fits[w][name]["k"] for w in wells]) / 9.869233e-16
            ratios = np.array([[r for by_well in sensitivity[name].values() for r in by_well[w]]
                               for w in wells])
            low = k * np.minimum(ratios.min(axis=1), 1.0)
            high = k * np.maximum(ratios.max(axis=1), 1.0)
            ax.errorbar(x, k, yerr=[k - low, high - k], fmt=marker, color="k", mfc="none",
                        ms=5, elinewidth=0.6, capsize=2, label=name)
        ax.set_yscale("log")
        ax.set_xticks(range(len(wells)), [f"A1-{w.upper()}" for w in wells])
        ax.set_ylabel("effective permeability (mD)")
        ax.legend(loc="upper left", fontsize=8)
        fig.savefig(path)
        plt.close(fig)


# Tornado chart per model: range of k / k0 over the wells for each change.
def plot_sensitivity(sensitivity, path):
    ticks = [0.5, 0.7, 1.0, 1.4, 2.0]
    with plt.rc_context(figure_style()):
        fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.0), sharex=True,
                                 gridspec_kw={"wspace": 0.6, "hspace": 0.3})
        for ax, (name, by_case) in zip(axes.flat, sensitivity.items()):
            spans = {}
            for label, by_well in by_case.items():
                ratios = [r for values in by_well.values() for r in values]
                spans[label] = (min(*ratios, 1.0), max(*ratios, 1.0))
            order = sorted(spans, key=lambda label: spans[label][1] / spans[label][0])
            for y, label in enumerate(order):
                low, high = spans[label]
                ax.barh(y, high - low, left=low, height=0.6, color="0.75", edgecolor="k", lw=0.6)
            ax.axvline(1.0, color="k", lw=0.8)
            ax.set_xscale("log")
            ax.set_xlim(0.45, 2.2)
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
            ax.minorticks_off()
            ax.set_yticks(range(len(order)), order, fontsize=8)
            ax.grid(axis="y", visible=False)
            ax.set_title(name, fontsize=10)
        for ax in axes[-1]:
            ax.set_xlabel("$k/k_0$ (range over the five wells)")
        fig.savefig(path)
        plt.close(fig)


def plot_field(tracks, fault, paths, path):
    with plt.rc_context(figure_style()):
        fig = plt.figure(figsize=(6.5, 6.0))
        ax = fig.add_subplot(projection="3d")
        ax.plot_trisurf(fault[:, 0], fault[:, 1], fault[:, 2], color="0.7", alpha=0.35,
                        linewidth=0)
        injector = next(w for w, p in paths.items() if "length" not in p)
        for well, track in tracks.items():
            ax.plot(*track.T, color="k", lw=1.2)
            ax.text(*track[0], f" {well.upper()}", fontsize=9)
            ax.scatter(*paths[well]["point"], color="k", s=12)
            if well != injector:
                ax.plot(*np.array([paths[injector]["point"], paths[well]["point"]]).T,
                        color="k", ls="--", lw=0.8)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("z (m)")
        ax.set_title("Wells, fault and A1-producer paths (dashed)", fontsize=11)
        fig.savefig(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
