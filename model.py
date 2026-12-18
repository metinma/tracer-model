"""Analytical tracer models fitted to the A1 tracer test (PETE 490).

Fits five analytical solutions to the breakthrough curves of wells B to F,
turns the fitted travel times into flow velocities and effective fracture
permeabilities (Darcy's law with Table 1, then the cubic law), and writes the
fit figures, a 3-D view of the field and a results table.

Run:  python model.py   (needs numpy and matplotlib)
"""
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    """Run the whole analysis and write figures/ and results.txt next to this file."""
    root = Path(__file__).resolve().parent
    fig_dir = root / "figures"
    fig_dir.mkdir(exist_ok=True)
    inputs = project_inputs()

    tracks = {w: load_track(root, w) for w in (inputs["injector"], *inputs["producers"])}
    fault = np.loadtxt(root / "coordinates" / "fault.txt", skiprows=1)
    paths = flow_paths(tracks, fault, inputs["injector"])
    plot_field(tracks, fault, paths, fig_dir / "field.png")

    btcs = {w: prepare_btc(*load_btc(root, w)) for w in inputs["producers"]}
    fits = {w: fit_well(btc, paths[w]["length"], inputs["table_1"][w], inputs)
            for w, btc in btcs.items()}
    for well, btc in btcs.items():
        plot_fits(btc, fits[well], fig_dir / f"fit_{well}.png")

    sensitivity = sensitivity_analysis(btcs, paths, fits, inputs)
    plot_permeability(fits, sensitivity, fig_dir / "permeability.png")
    report = results_report(fits, paths, sensitivity, inputs)
    (root / "results.txt").write_text(report)
    print(report)


def project_inputs():
    """Inputs from the project description and the constants it does not give.

    Times are in days and lengths in metres throughout.
    """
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
        "h_bo_matrix": 3e-3,        # B&O fracture-matrix, aperture [m]
        "phi_m": 0.005,             # B&O fracture-matrix, matrix porosity (also used for Houseworth)
        "h_houseworth": 2e-4,       # Houseworth, aperture [m]
        # Assumed, not in the description.
        "D_0": 1e-9 * 86400.0,      # molecular diffusion in fracture water [m2/day]
        "D_m": 1e-9 * 86400.0,      # pore diffusion in the matrix [m2/day]
        "mu": 2e-4,                 # water viscosity at about 150 C [Pa s]
    }


# ---------------------------------------------------------------- data

def load_btc(root, well):
    """Time [days] and concentration [ppb] of one well, sorted by time.

    Zero readings fall between non-zero ones at the same times, so they are
    probe dropouts and are removed.
    """
    data = np.loadtxt(root / "tracer_data" / f"{well}.txt", skiprows=2)
    data = data[data[:, 0] > 0.0]
    order = np.argsort(data[:, 1], kind="stable")
    return data[order, 1], data[order, 0]


def load_track(root, well):
    """Well trajectory as an (n, 3) array of x, y, z [m]."""
    return np.loadtxt(root / "coordinates" / f"{well}.txt", skiprows=1)


def prepare_btc(t, c, background_percentile=5.0, window=5):
    """Remove the background and normalise a breakthrough curve to C/C_max.

    The background is a low percentile of the record. C_max is the peak of a
    running median, so single spikes do not set it. Each sample is weighted
    by the time interval it covers, so densely sampled periods do not
    dominate the fit.
    """
    c = c - np.percentile(c, background_percentile)
    padded = np.pad(c, window // 2, mode="edge")
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
    i_peak = np.argmax(smooth)

    edges = np.concatenate(([t[0]], (t[1:] + t[:-1]) / 2.0, [t[-1]]))
    weights = np.diff(edges)
    return {"t": t, "y": c / smooth[i_peak], "weights": weights / weights.mean(),
            "t_peak": t[i_peak]}


# ---------------------------------------------------------------- geometry

def flow_paths(tracks, fault, injector):
    """Straight path in the fault from the injector's fault crossing to each producer's.

    Returns, per producer, the path length [m], its unit direction, azimuth
    and plunge [deg] and the crossing point.
    """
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


def fault_crossing(track, fault, step=2.0, neighbours=4, max_gap=75.0):
    """Point where a well track crosses the fault surface.

    The track is resampled every `step` metres and the fault depth under each
    sample is the inverse-distance mean of the `neighbours` nearest fault
    points. Samples further than `max_gap` from the fault grid are ignored.
    If the well never crosses, the closest approach is returned.
    """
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
    """exp(log_shape(x)) divided by its value at the peak x_peak."""
    return np.exp(log_shape(np.maximum(x, 1e-12)) - log_shape(x_peak))


def sauty_uniform(t, t_c, P, y_R=0.0):
    """Sauty (1980) Eqs. 39-42: slug injection in 2-D uniform flow.

    t_c: advective travel time [days]; P = L / alpha_L;
    y_R = y / sqrt(alpha_L alpha_T), 0 on the flow axis.
    """
    a2 = P**2 + y_R**2                                      # Eq. 33

    def log_shape(x):                                       # Eq. 39
        return -np.log(x) - (a2 + x**2) / (4.0 * x)

    return peak_scaled(log_shape, P * t / t_c, np.sqrt(a2 + 4.0) - 2.0)   # Eqs. 32, 41


def inverse_gaussian(t, t_m, Pe):
    """First-passage (inverse Gaussian) curve with mean time t_m [days] and Peclet number Pe.

    This is both Sauty (1980) Eqs. 22-23, which Sauty (Fig. 18) shows matches
    slug injection in converging radial flow for P > 3, and Bullivant &
    O'Sullivan (1989) Eq. 8 for a single fracture; Eq. 9 gives the peak.
    """
    def log_shape(x):
        return -1.5 * np.log(x) - Pe * (1.0 - x) ** 2 / (4.0 * x)

    return peak_scaled(log_shape, t / t_m, np.sqrt(1.0 + 9.0 / Pe**2) - 3.0 / Pe)


def houseworth(t, t_b, w, k=0.0):
    """Houseworth et al. (2013) Eq. 57: fracture in a permeable rock matrix.

    With the source in the fracture and no matrix flow along it, Eq. 57 becomes
        c ~ s^(-3/2) exp(-t_b / (w s) - k s / t_b),   s = t - t_b,
    with t_b the fracture travel time [days], w = h^2 / (t_b D_m phi_m^2) and
    k = Pe V^2 xi / 4 the matrix cross-flow. k = 0 is Bullivant & O'Sullivan
    (1989) Eq. 17, the fracture-matrix model.
    """
    s = t - t_b
    after = s > 0.0
    s_peak = 2.0 * (t_b / w) / (1.5 + np.sqrt(2.25 + 4.0 * k / w))

    def log_shape(x):
        return -1.5 * np.log(x) - t_b / (w * x) - k * x / t_b

    return np.where(after, peak_scaled(log_shape, np.where(after, s, 1.0), s_peak), 0.0)


def build_models(inputs, length, t_end, t_peak):
    """The five models for a path of `length` metres, with the Table 2 values fixed.

    Per model: legend label and short name, the shape f(t, *theta) with
    theta[0] the travel time [days], a search grid per theta, the implied
    longitudinal dispersivity [m] (None if the model has none), the inputs
    varied in the sensitivity analysis and the line style (Figure 1 of the
    project description).
    """
    alpha_L, D_0, D_m, phi_m = (inputs[k] for k in ("alpha_L", "D_0", "D_m", "phi_m"))
    P = length / alpha_L
    travel = np.geomspace(1.0, 10.0 * t_end, 300)
    before_peak = np.geomspace(1.0, t_peak, 300)
    cross_flow = np.concatenate(([0.0], np.geomspace(1e-3, 1e2, 40)))

    def pe_single(t_m):
        """B&O Eq. 4, Taylor dispersion D = u^2 h^2 / (210 D_0), so Pe = 210 D_0 t_m / h^2."""
        return 210.0 * D_0 * t_m / inputs["h_single"] ** 2

    def w_matrix(h, t_b):
        """h^2 / (t_b D_m phi_m^2); B&O Eqs. 13-14 use the bulk diffusivity phi_m D_m."""
        return h**2 / (t_b * D_m * phi_m**2)

    return {
        "Radial flow - Sauty (1980)": {
            "short": "Sauty radial",
            "shape": lambda t, t_c: inverse_gaussian(t, t_c, P),
            "grids": [travel],
            "dispersivity": lambda t_c: alpha_L,
            "uncertain": ("alpha_L",),
            "style": {"ls": "-"}},
        "Uniform porous - Sauty (1980)": {
            "short": "Sauty uniform",
            "shape": lambda t, t_c: sauty_uniform(t, t_c, P),
            "grids": [travel],
            "dispersivity": lambda t_c: alpha_L,
            "uncertain": ("alpha_L",),
            "style": {"ls": "--"}},
        "Single fracture - Bullivant & Sul.(1989)": {
            "short": "B&O single fracture",
            "shape": lambda t, t_m: inverse_gaussian(t, t_m, pe_single(t_m)),
            "grids": [travel],
            "dispersivity": lambda t_m: length / pe_single(t_m),
            "uncertain": ("h_single", "D_0"),
            "style": {"ls": "-."}},
        "Fracture-matrix - Bullivant & Sul. (1989)": {
            "short": "B&O fracture-matrix",
            "shape": lambda t, t_b: houseworth(t, t_b, w_matrix(inputs["h_bo_matrix"], t_b)),
            "grids": [before_peak],
            "dispersivity": None,
            "uncertain": ("h_bo_matrix", "phi_m", "D_m"),
            "style": {"ls": ":"}},
        "Fracture-matrix - Houseworth et al. (2013)": {
            "short": "Houseworth",
            "shape": lambda t, t_b, k: houseworth(t, t_b, w_matrix(inputs["h_houseworth"], t_b), k),
            "grids": [before_peak, cross_flow],
            "dispersivity": None,
            "uncertain": ("h_houseworth", "phi_m", "D_m"),
            "style": {"ls": "-", "marker": "x", "markevery": 50, "ms": 4}},
    }


# ---------------------------------------------------------------- fitting

def fit_well(btc, length, table_1_row, inputs):
    """Fit all five models to one well."""
    models = build_models(inputs, length, btc["t"][-1], btc["t_peak"])
    return {name: fit_and_derive(model, btc, length, table_1_row, inputs)
            for name, model in models.items()}


def fit_and_derive(model, btc, length, table_1_row, inputs):
    """Fit one model, then derive velocity [m/day], dispersivity [m] and permeability [m2].

    The relative error of v and k is that of the fitted travel time.
    """
    fit = fit_model(model["shape"], model["grids"], btc)
    t_travel = fit["theta"][0]
    v = length / t_travel
    k = permeability(v, *table_1_row, inputs["mu"])
    alpha = model["dispersivity"](t_travel) if model["dispersivity"] else None
    return {**fit, "model": model, "v": v, "k": k, "h_cubic": np.sqrt(12.0 * k),
            "alpha": alpha, "rel_error": fit["errors"][0] / t_travel}


def fit_model(shape, grids, btc, refinements=4, points=21, max_amplitude=3.0):
    """Weighted least squares of A * shape(t, *theta) to C/C_max.

    The amplitude A is solved exactly for each theta, within 0 to
    `max_amplitude`. theta is found on a grid that is refined `refinements`
    times around the best point. Standard errors of (theta, A) come from
    s^2 (J^T J)^-1 at the optimum.
    """
    t, y, weights = btc["t"], btc["y"], btc["weights"]

    def best_amplitude(theta):
        f = shape(t, *theta)
        A = np.sum(weights * f * y) / max(np.sum(weights * f * f), 1e-300)
        A = min(max(A, 0.0), max_amplitude)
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
    return {"theta": np.array(theta), "A": A, "errors": errors, "rmse": rmse, "aic": aic}


def refine(grid, value, points):
    """A finer grid between the neighbours of `value` in `grid`."""
    i = int(np.argmin(np.abs(grid - value)))
    return np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], points)


def jacobian(func, p, step=1e-5):
    """Central-difference Jacobian of a vector function."""
    columns = []
    for i in range(len(p)):
        dp = np.zeros_like(p)
        dp[i] = step * max(abs(p[i]), 1e-3)
        columns.append((func(p + dp) - func(p - dp)) / (2.0 * dp[i]))
    return np.column_stack(columns)


def permeability(v, dz, dP, mu):
    """Effective fracture permeability [m2] from Darcy's law, k = mu v dz / dP.

    v [m/day], dz [m] and dP [MPa] from Table 1, mu [Pa s]. For the Sauty
    models, a porous medium, this is k / phi_eff, as Table 2 gives no porosity.
    """
    return mu * (v / 86400.0) * dz / (dP * 1e6)


def sensitivity_analysis(btcs, paths, fits, inputs, factors=(0.5, 2.0)):
    """Refit every model with each uncertain input scaled by `factors`.

    The viscosity is left out: k is simply proportional to it.
    Returns k / k_base per model, input, factor and well.
    """
    result = {}
    for well, btc in btcs.items():
        length, row = paths[well]["length"], inputs["table_1"][well]
        for name, fit in fits[well].items():
            for key in fit["model"]["uncertain"]:
                for factor in factors:
                    changed = {**inputs, key: inputs[key] * factor}
                    model = build_models(changed, length, btc["t"][-1], btc["t_peak"])[name]
                    k = fit_and_derive(model, btc, length, row, changed)["k"]
                    ratios = result.setdefault(name, {}).setdefault(key, {}).setdefault(factor, {})
                    ratios[well] = k / fit["k"]
    return result


# ---------------------------------------------------------------- report

def results_report(fits, paths, sensitivity, inputs):
    """Text report: fits per well, comparison of the models and sensitivity to the inputs."""
    md = 9.869233e-16      # 1 mD in m2
    names = list(next(iter(fits.values())))
    short = {name: fits[inputs["producers"][0]][name]["model"]["short"] for name in names}

    rows = []
    for well, well_fits in fits.items():
        path = paths[well]
        for name, f in well_fits.items():
            k_low, k_high = f["k"] * (1 - 1.96 * f["rel_error"]), f["k"] * (1 + 1.96 * f["rel_error"])
            rows.append([well.upper(), short[name], f"{path['length']:.0f}",
                         f"{path['azimuth']:.0f}/{path['plunge']:.0f}", f"{f['theta'][0]:.1f}",
                         f"{f['v']:.2f}", "-" if f["alpha"] is None else f"{f['alpha']:.3g}",
                         f"{f['A']:.2f}", f"{f['k'] / md:.0f}", f"{k_low / md:.0f}-{k_high / md:.0f}",
                         f"{f['h_cubic'] * 1e6:.1f}", f"{f['rmse']:.3f}", f"{f['aic']:.0f}"])
    fit_table = text_table(
        ["Well", "Model", "L (m)", "Az/plunge", "t (d)", "v (m/d)", "aL (m)", "A",
         "k (mD)", "k 95% (mD)", "h_cubic (um)", "RMSE", "AIC"], rows)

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
    for name, by_input in sensitivity.items():
        for key, by_factor in by_input.items():
            ranges = [f"{min(r.values()):.2f}-{max(r.values()):.2f}" for r in by_factor.values()]
            rows.append([short[name], key, *ranges])
    factors = next(iter(next(iter(sensitivity.values())).values()))
    sens_table = text_table(["Model", "Input", *[f"k/k0, input x{f:g}" for f in factors]], rows)

    spread = max_angle([paths[w]["direction"] for w in inputs["producers"]])
    return "\n".join([
        "Fits per well (L: A1-producer distance in the fault; t: fitted travel time;",
        "aL: Table 2 for Sauty, implied by Taylor dispersion for B&O single fracture;",
        "k: Darcy with Table 1, 95% range from the fit; h_cubic = sqrt(12 k))",
        fit_table,
        "Model comparison (best AIC: wells where the model has the lowest AIC;",
        "k_max/k_min: spread between flow directions, the anisotropy ratio)",
        model_table,
        f"The A1-producer directions span {spread:.0f} deg, too narrow to resolve a permeability tensor.",
        "",
        "Sensitivity: range of k / k0 over the five wells when one input is scaled (k is proportional to mu)",
        sens_table,
    ])


def max_angle(directions):
    """Largest angle [deg] between any two unit vectors."""
    d = np.array(directions)
    return np.degrees(np.arccos(np.clip(d @ d.T, -1.0, 1.0))).max()


def text_table(header, rows):
    """Rows as a right-aligned text table."""
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    lines = ["  ".join(str(c).rjust(n) for c, n in zip(r, widths)) for r in [header, *rows]]
    return "\n".join([lines[0], "-" * len(lines[0]), *lines[1:], ""])


# ---------------------------------------------------------------- figures

def figure_style():
    """Matplotlib settings that match Figure 1 of the project description."""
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
    """Measured and fitted C/C_max against time for one well, as in Figure 1."""
    t_line = np.linspace(0.0, 1000.0, 2001)
    with plt.rc_context(figure_style()):
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        names = list(fits)
        first = fits[names[0]]
        ax.plot(t_line, first["A"] * first["model"]["shape"](t_line, *first["theta"]),
                color="k", label=names[0], **first["model"]["style"])
        ax.plot(btc["t"], btc["y"], "o", color="k", mfc="none", ms=3.5, mew=0.6,
                label="Measurement")
        for name in names[1:]:
            f = fits[name]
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


def plot_permeability(fits, sensitivity, path):
    """Permeability per well and model, with the range from the sensitivity analysis."""
    wells = list(fits)
    names = list(fits[wells[0]])
    with plt.rc_context(figure_style()):
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        for j, (name, marker) in enumerate(zip(names, "os^vx")):
            x = np.arange(len(wells)) + (j - (len(names) - 1) / 2) * 0.1
            k = np.array([fits[w][name]["k"] for w in wells]) / 9.869233e-16
            ratios = np.array([[r[w] for by_factor in sensitivity[name].values()
                                for r in by_factor.values()] for w in wells])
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


def plot_field(tracks, fault, paths, path):
    """3-D view of the wells, the fault surface and the A1-producer flow paths."""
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
