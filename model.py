import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata
from scipy.optimize import least_squares
from scipy.signal import medfilt

WELLS = ["b", "c", "d", "e", "f"]
INJECTOR = "a1"
MAX_CONDITION = 10.0            # above this the tensor is not resolvable
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
RESULTS_FILE = os.path.join(BASE_DIR, "results.txt")

# Table 1: A1 -> producer, (dz [m], dP [MPa]).
TABLE_1 = {
    "b": (750.0, 7.0),
    "f": (1000.0, 8.0),
    "e": (1400.0, 9.5),
    "d": (1500.0, 10.0),
    "c": (1600.0, 11.0),
}

# Table 2: parameters held fixed in the fits.
TABLE_2 = {
    "sauty": {"alpha_L": 150.0, "alpha_T": 0.2 * 150.0},
    "bullivant_single_fracture": {"h": 3e-3},
    "bullivant_fracture_matrix": {"h": 3e-3, "phi_matrix": 0.005},
    "houseworth": {"h": 2e-4},
}

# Assumed constants (not given in the brief).
D_0 = 1e-9                  # molecular diffusion in the fracture [m2/s] (Houseworth 2013, para. 16)
D_M = 1e-9                  # matrix diffusion [m2/s]
MU = 2e-4                   # water viscosity at ~150 C [Pa s]
DAY = 86400.0               # [s]
MILLIDARCY = 9.869233e-16   # [m2]


def main():
    """Fit every well, compute permeability and anisotropy, save plots and the results table."""
    os.makedirs(FIG_DIR, exist_ok=True)

    wells = {w: load_well(w) for w in [INJECTOR] + WELLS}
    fault = np.loadtxt(os.path.join(BASE_DIR, "coordinates", "fault.txt"), skiprows=1)
    geometry = geometric_parameters(wells, fault)
    plot_field(wells, fault, geometry)

    rows, k_by_model = [], {}
    for w in WELLS:
        btc = process_btc(*load_btc(w))
        L = geometry[w]["distance"]
        fits = fit_models(btc, L)
        plot_fits(w, btc, fits)
        dz, dP = TABLE_1[w]
        for name, fit in fits.items():
            p, se = fit["params"], fit["errors"]
            t_name = next(iter(p))          # t_c, t_m or t_b
            t_adv = p[t_name]
            v = L / (t_adv * DAY)
            v_err = v * se[t_name] / t_adv
            k, h_cubic = permeability(v, dz, dP)
            k_err = k * se[t_name] / t_adv
            k_by_model.setdefault(name, {})[w] = k
            values = dict(FIXED_VALUES[name])
            values["L"] = (L, "")
            rows.append([w.upper(), SHORT_NAMES[name],
                         cell(values, "L", "{:.0f}"), f"{v * DAY:.2f}±{v_err * DAY:.2f}",
                         cell(values, "alpha_L", "{:.0f}"), cell(values, "phi_m", "{:.3f}"), cell(values, "h", "{:.3f}", 1e3),
                         f"{p['A']:.2f}", f"{k / MILLIDARCY:.0f}±{k_err / MILLIDARCY:.0f}", f"{h_cubic * 1e6:.1f}",
                         "-", f"{fit['rmse']:.3f}"])

    # Anisotropy in the fault plane.
    tensor_wells = WELLS
    e1, e2, _ = fault_plane(geometry)
    for name, k_by_well in k_by_model.items():
        k = [k_by_well[w] for w in tensor_wells]
        t = permeability_tensor(k, [geometry[w]["direction"] for w in tensor_wells], e1, e2)
        if t["cond"] > MAX_CONDITION or t["k_min"] <= 0:
            # Tensor not resolvable: report the geometric mean of k.
            k_text = f"{np.exp(np.mean(np.log(k))) / MILLIDARCY:.0f}"
            anisotropy = f"n/r (cond {t['cond']:.0f})"
        else:
            k_text = f"{t['k_max'] / MILLIDARCY:.0f}/{t['k_min'] / MILLIDARCY:.0f}"
            anisotropy = f"{t['k_max'] / t['k_min']:.1f} at {t['azimuth']:.0f}/{t['plunge']:.0f}"
        rows.append(["".join(tensor_wells).upper(), SHORT_NAMES[name], "-", "-", "-", "-",
                     "-", "-", k_text, "-", anisotropy, "-"])

    header = ["Well", "Model", "L (m)", "v (m/d)", "aL (m)", "phi_m", "h (mm)", "A",
              "k (mD)", "h_cubic (um)", "k_max/k_min", "RMSE"]
    write_table(header, rows, RESULTS_FILE)


# Table 2 values reported for each model, as (value, marker).
FIXED_VALUES = {
    "Uniform porous - Sauty (1980)": {"alpha_L": (TABLE_2["sauty"]["alpha_L"], "")},
    "Single fracture - Bullivant & Sul.(1989)": {
        "h": (TABLE_2["bullivant_single_fracture"]["h"], "")},
    "Fracture-matrix - Bullivant & Sul. (1989)": {
        "phi_m": (TABLE_2["bullivant_fracture_matrix"]["phi_matrix"], ""),
        "h": (TABLE_2["bullivant_fracture_matrix"]["h"], "")},
    "Fracture-matrix - Houseworth et al. (2013)": {
        "phi_m": (TABLE_2["bullivant_fracture_matrix"]["phi_matrix"], ""),
        "h": (TABLE_2["houseworth"]["h"], "")},
}

# Model names used in the results table.
SHORT_NAMES = {
    "Uniform porous - Sauty (1980)": "Sauty 2-D (Eq. 39-42)",
    "Single fracture - Bullivant & Sul.(1989)": "B&O single fracture",
    "Fracture-matrix - Bullivant & Sul. (1989)": "B&O fracture-matrix",
    "Fracture-matrix - Houseworth et al. (2013)": "Houseworth",
}


def cell(values, key, fmt, scale=1.0):
    """Format a table value; '-' if the model has none."""
    if key not in values:
        return "-"
    value, marker = values[key]
    return fmt.format(value * scale) + marker


def write_table(header, rows, path):
    """Write rows as an aligned text table."""
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = "  ".join(h.rjust(n) for h, n in zip(header, widths))
    lines = [line, "-" * len(line)]
    lines += ["  ".join(str(c).rjust(n) for c, n in zip(r, widths)) for r in rows]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def load_btc(well):
    """Return time [days] and concentration [ppb], sorted by time.

    Zero readings are probe glitches and are dropped.
    """
    data = np.loadtxt(os.path.join(BASE_DIR, "tracer_data", f"{well}.txt"), skiprows=2)
    data = data[data[:, 0] != 0.0]
    C, t = data[:, 0], data[:, 1]
    order = np.argsort(t, kind="stable")
    return t[order], C[order]


def load_well(well):
    """Return the well trajectory as an (n, 3) array of x, y, z [m]."""
    return np.loadtxt(os.path.join(BASE_DIR, "coordinates", f"{well}.txt"), skiprows=1)


def process_btc(t, C, background_percentile=5, kernel=5, arrival_fraction=0.05):
    """Remove the background and find the sample weights, peak and arrival time."""
    # Background = probe noise floor; readings below it are kept to avoid bias.
    background = np.percentile(C, background_percentile)
    C = C - background

    # The smoothed curve is only used to find the peak and the arrival.
    C_smooth = medfilt(C, kernel)

    # Weight each sample by the time interval it represents.
    edges = np.concatenate(([t[0]], (t[1:] + t[:-1]) / 2, [t[-1]]))
    weights = np.diff(edges)
    weights = weights / weights.mean()

    i_peak = np.argmax(C_smooth)
    C_peak = C_smooth[i_peak]
    t_peak = t[i_peak]
    t_arrival = t[np.argmax(C_smooth > arrival_fraction * C_peak)]

    return {"t": t, "C": C, "weights": weights, "C_peak": C_peak,
            "t_arrival": t_arrival, "t_peak": t_peak}


def geometric_parameters(wells, fault):
    """Well-fault intersections, and the distance and direction from A1 to each producer."""
    points = {w: fault_intersection(xyz, fault) for w, xyz in wells.items()}

    geometry = {}
    for w in WELLS:
        v = points[w] - points[INJECTOR]
        distance = np.linalg.norm(v)
        geometry[w] = {"point": points[w], "distance": distance, "direction": v / distance}
    geometry[INJECTOR] = {"point": points[INJECTOR]}
    return geometry


def fault_intersection(xyz, fault, n=5000):
    """First point where the well crosses the fault; the closest point if it never does."""
    # Resample the trajectory evenly along its length.
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))))
    s_new = np.linspace(0.0, s[-1], n)
    path = np.column_stack([np.interp(s_new, s, xyz[:, k]) for k in range(3)])

    # Height of the well above the fault surface.
    dz = path[:, 2] - griddata(fault[:, :2], fault[:, 2], path[:, :2])
    ok = ~np.isnan(dz)
    path, dz = path[ok], dz[ok]

    crossing = np.nonzero(np.diff(np.sign(dz)))[0]
    if len(crossing) == 0:
        return path[np.argmin(np.abs(dz))]
    return path[crossing[0]]


def plot_field(wells, fault, geometry):
    """Save a 3-D plot of the wells, the fault and their intersections."""
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    ax.plot_trisurf(fault[:, 0], fault[:, 1], fault[:, 2], color="grey", alpha=0.3)
    for w, xyz in wells.items():
        line, = ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], label=w.upper())
        ax.scatter(*geometry[w]["point"], color=line.get_color(), s=30)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.legend()
    ax.set_title("Wells and fault (dots: well-fault intersections)")
    fig.savefig(os.path.join(FIG_DIR, "field.png"), dpi=150)
    plt.close(fig)


# Every model returns C/C_max, scaled so that its peak is 1.

def sauty(t, t_c, P, y_R=0.0):
    """Sauty (1980) Eqs. 39-42: slug injection in 2-D uniform flow.

    t_c: convective transit time [days]; P = L / alpha_L;
    y_R = y / sqrt(alpha_L alpha_T), 0 on the flow axis (Eq. 42).
    """
    a2 = P**2 + y_R**2                           # Eq. 33
    tR = np.maximum(P * t / t_c, 1e-12)          # Eq. 32
    tR_max = np.sqrt(a2 + 4.0) - 2.0             # Eq. 41

    def log_shape(x):                            # Eq. 39
        return -np.log(x) - (a2 + x**2) / (4.0 * x)

    return np.exp(log_shape(tR) - log_shape(tR_max))


def bullivant_single_fracture(t, t_m, w):
    """Bullivant & O'Sullivan (1989) Eq. 8: single fracture.

    t_m: mean arrival time [days]; w: Peclet number.
    """
    t = np.maximum(t, 1e-12)
    t_p = t_m * (np.sqrt(9.0 + w**2) - 3.0) / w   # peak time, Eq. 9

    def log_shape(x):
        return -1.5 * np.log(x) - w * (x - t_m) ** 2 / (4.0 * t_m * x)

    return np.exp(log_shape(t) - log_shape(t_p))


def bullivant_fracture_matrix(t, t_b, w):
    """Bullivant & O'Sullivan (1989) Eq. 17: fracture with matrix diffusion.

    t_b: arrival time without matrix diffusion [days]; w = h^2 / (t_b D_m phi_m^2).
    """
    return houseworth(t, t_b, w, 0.0)


def houseworth(t, t_b, w, k):
    """Houseworth et al. (2013) Eq. 57: fracture in a permeable matrix.

    With the source in the fracture and no matrix flow along it, Eq. 57 becomes
        c ~ (t - t_b)^(-3/2) exp(-t_b / (w (t - t_b)) - k (t - t_b) / t_b),
    where w is as in B&O Eq. 17 and k = Pe V^2 xi / 4 is the matrix cross-flow.
    """
    s = t - t_b
    after = s > 0
    s = np.where(after, s, 1.0)
    # Peak delay, from d(log c)/ds = 0.
    s_p = 2.0 * (t_b / w) / (1.5 + np.sqrt(2.25 + 4.0 * k / w))

    def log_shape(x):
        return -1.5 * np.log(x) - t_b / (w * x) - k * x / t_b

    return np.where(after, np.exp(log_shape(s) - log_shape(s_p)), 0.0)


def fit_models(btc, L):
    """Fit the four models to one well, with the Table 2 values held fixed.

    L is the A1-producer distance along the fault, the same for every model.
    Fitted: the time scale of every model, an amplitude A on C/C_max and the
    cross-flow k (Houseworth, not in Table 2).
    """
    t_end, t_p = btc["t"][-1], btc["t_peak"]
    times = np.linspace(btc["t_arrival"], t_end, 8)

    # Sauty: the producer is on the flow axis (y = 0), so alpha_T drops out.
    alpha_L = TABLE_2["sauty"]["alpha_L"]

    # Single fracture: Taylor dispersion only, Eq. 4 and 8.
    h_sf = TABLE_2["bullivant_single_fracture"]["h"]

    def w_single_fracture(t_m):
        """w = u L / D_Tr with D_Tr = u^2 h^2 / (210 D_0) (Eq. 4), so w = 210 D_0 t_m / h^2."""
        return 210.0 * D_0 * t_m * DAY / h_sf**2

    # Fracture-matrix models share phi_m (not given for Houseworth; same rock).
    phi_m = TABLE_2["bullivant_fracture_matrix"]["phi_matrix"]
    h_bo = TABLE_2["bullivant_fracture_matrix"]["h"]
    h_hw = TABLE_2["houseworth"]["h"]

    def w_fracture_matrix(h, t_b):
        """w = h^2 / (t_b D_m phi_m^2), the same group in B&O and Houseworth.

        B&O Eq. 13-14 use the bulk matrix diffusivity, D_m(B&O) = phi_m D_M.
        """
        return h**2 / (t_b * DAY * D_M * phi_m**2)

    amplitudes = (0.8, 1.0, 1.2)

    # name: (function, parameter names, starting points, lower bounds, upper bounds)
    setups = {
        "Uniform porous - Sauty (1980)": (
            lambda t, t_c, A: A * sauty(t, t_c, L / alpha_L), ["t_c", "A"],
            [[t0, A] for t0 in times for A in amplitudes],
            [1.0, 0.1], [10.0 * t_end, 3.0]),
        "Single fracture - Bullivant & Sul.(1989)": (
            lambda t, t_m, A: A * bullivant_single_fracture(t, t_m, w_single_fracture(t_m)),
            ["t_m", "A"],
            [[t0, A] for t0 in times for A in amplitudes],
            [1.0, 0.1], [10.0 * t_end, 3.0]),
        "Fracture-matrix - Bullivant & Sul. (1989)": (
            lambda t, t_b, A: A * bullivant_fracture_matrix(t, t_b, w_fracture_matrix(h_bo, t_b)),
            ["t_b", "A"],
            [[f * t_p, A] for f in (0.2, 0.5, 0.8, 0.95) for A in amplitudes],
            [1.0, 0.1], [t_p, 3.0]),
        "Fracture-matrix - Houseworth et al. (2013)": (
            lambda t, t_b, k, A: A * houseworth(t, t_b, w_fracture_matrix(h_hw, t_b), k),
            ["t_b", "k", "A"],
            [[f * t_p, k, A] for f in (0.2, 0.5, 0.8) for k in (0.0, 0.1, 1.0, 10.0) for A in amplitudes],
            [1.0, 0.0, 0.1], [t_p, 1e2, 3.0]),
    }

    return {name: fit_model(func, names, starts, lower, upper, btc)
            for name, (func, names, starts, lower, upper) in setups.items()}


def fit_model(func, names, starts, lower, upper, btc):
    """Weighted least squares on C/C_max from several starting points; keep the best.

    Standard errors come from the Jacobian at the optimum, s^2 (J^T J)^-1.
    """
    t, y, sw = btc["t"], btc["C"] / btc["C_peak"], np.sqrt(btc["weights"])

    def residuals(p):
        return sw * (func(t, *p) - y)

    best = None
    for p0 in starts:
        p0 = np.clip(p0, np.array(lower) + 1e-9, np.array(upper) - 1e-9)
        res = least_squares(residuals, p0, bounds=(lower, upper))
        if best is None or res.cost < best.cost:
            best = res

    s2 = 2.0 * best.cost / (len(t) - len(best.x))
    errors = np.sqrt(np.diag(np.linalg.pinv(best.jac.T @ best.jac)) * s2)
    rmse = np.sqrt(np.mean((func(t, *best.x) - y) ** 2))
    return {"func": func, "params": dict(zip(names, best.x)),
            "errors": dict(zip(names, errors)), "rmse": rmse}


def permeability(v, dz, dP):
    """Permeability (Darcy's law) and aperture (cubic law) for a fracture velocity.

    k = mu v dz / dP with the Table 1 pressure gradient for every model; h = sqrt(12 k).
    v [m/s], dz [m], dP [MPa] -> k [m2], h [m].
    """
    k = MU * v * dz / (dP * 1e6)
    return k, np.sqrt(12.0 * k)


def fault_plane(geometry):
    """Best-fit plane through the well-fault intersections.

    Returns unit vectors along strike (e1), down-dip (e2) and normal to the plane.
    """
    pts = np.array([g["point"] for g in geometry.values()])
    normal = np.linalg.svd(pts - pts.mean(axis=0))[2][-1]
    e1 = np.cross([0.0, 0.0, 1.0], normal)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    if e2[2] > 0:
        e2 = -e2
    return e1, e2, normal


def permeability_tensor(k, directions, e1, e2):
    """Fit a 2-D permeability tensor K in the fault plane from k_i = n_i^T K n_i.

    Needs at least three well directions that are not parallel.
    """
    n = np.array([[d @ e1, d @ e2] for d in directions])
    n /= np.linalg.norm(n, axis=1)[:, None]
    A = np.column_stack([n[:, 0] ** 2, 2.0 * n[:, 0] * n[:, 1], n[:, 1] ** 2])
    k = np.asarray(k)
    # Relative residuals, so every well counts equally.
    (a, b, c), *_ = np.linalg.lstsq(A / k[:, None], np.ones_like(k), rcond=None)
    values, vectors = np.linalg.eigh(np.array([[a, b], [b, c]]))
    v_max = vectors[0, 1] * e1 + vectors[1, 1] * e2          # direction of k_max
    if v_max[2] > 0:
        v_max = -v_max
    azimuth = np.degrees(np.arctan2(v_max[0], v_max[1])) % 360.0
    plunge = np.degrees(np.arcsin(-v_max[2]))
    return {"k_max": values[1], "k_min": values[0], "azimuth": azimuth,
            "plunge": plunge, "cond": np.linalg.cond(A)}


# Line style of each model in the plots (Figure 1 of the brief).
STYLES = {
    "Uniform porous - Sauty (1980)": {"ls": "--"},
    "Single fracture - Bullivant & Sul.(1989)": {"ls": "-."},
    "Fracture-matrix - Bullivant & Sul. (1989)": {"ls": ":"},
    "Fracture-matrix - Houseworth et al. (2013)": {"ls": "-", "marker": "x", "markevery": 40, "ms": 4},
}


def plot_fits(well, btc, fits):
    """Save measured and fitted C/C_max against time for one well."""
    t, y = btc["t"], btc["C"] / btc["C_peak"]
    t_fine = np.linspace(0.0, 1000.0, 2001)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, y, "o", ms=4, mfc="none", color="k", label="Measurement")
    for name, style in STYLES.items():
        fit = fits[name]
        ax.plot(t_fine, fit["func"](t_fine, *fit["params"].values()),
                color="k", lw=1, label=name, **style)
    ax.axvline(t[-1], color="0.5", lw=0.8)
    ax.text(t[-1], 1.12, " end of data", color="0.5", fontsize=8, va="top")
    ax.set_xlabel("time (days)")
    ax.set_ylabel("$c/c_{max}$")
    ax.set_xlim(0.0, 1000.0)
    ax.set_ylim(0.0, 1.15)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", ".2", ".4", ".6", ".8", "1"])
    ax.grid(color="0.85")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_title(f"A1 -> {well.upper()}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"fit_{well}.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
