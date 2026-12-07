#!/usr/bin/env python3
"""Error bars from shot noise, Trotter error and device noise for the DQC Standard Challenge data.

Put the folder that holds this file in the root of the repository and run

    python error_bars/make_error_bar_graphs.py

Only numpy, scipy and matplotlib are needed (all three are in the repo's requirements.txt).
Qiskit is not used. The script reads the unmitigated results already stored under validation/
and writes five graphs and one table to error_bars/output/.

Error bar drawn around each measured mean m (Z = 2 standard errors):

    sigma   = s / sqrt(N)                                  shot noise, from the per-shot values
    eps_T   = |m_dt - m_dt/2| / (1 - 2**-p)                Trotter error, from two noise-free simulations
    A(t)    = (1 - 2*eps_spam) * exp(-kappa*lam_p*g2(t))   device attenuation, g2 = 2*N2q/n
    eps_dev = (|m| + Z*sigma) * (1/A - 1)                  device noise, on the side away from zero
    bar     = [m - Z*sigma - eps_T,  m + Z*sigma + eps_T + eps_dev]      (mirrored when m < 0)

lam_p is the error rate per two-qubit gate. For the local Aer simulator it is the value its noise
model was built with; for the IonQ simulator and the QPU it is fitted to the decay of the
even-parity fraction of the measured counts. kappa says how much further the measured operator
spreads than the gates that touch a qubit directly; it is fitted on the local Aer runs.
None of these terms uses the exact answer, which is only drawn for comparison.
An LLM was used to assist in creating this data visualization tool alone.
"""
from pathlib import Path
import csv
import json
import sys

import numpy as np
from scipy.optimize import curve_fit
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
VAL = REPO / "validation"
OUT = HERE / "output"

Z = 2.0                           # error bars use Z standard errors of shot noise (about 95%)
DT = 0.25                         # Trotter step used by every stored circuit
J, H_FIELD, DELTA = 1.0, 1.0, 0.5  # couplings, as in dynamics_challenge/problems.py
# Noise numbers of forte_like_noise_model() in dynamics_challenge/physics.py, which are the
# Forte 1 calibration values printed in the challenge notebook.
EPS_SPAM = 1 - 0.9959             # readout error per qubit
LAM_AER = (1 - 0.9958) * 4 / 3    # depolarizing parameter attached to every rxx gate


# ----------------------------------------------------------------------------- problems
def chain_edges(n):
    return [(i, i + 1) for i in range(n - 1)]


def lattice_edges(rows, cols):
    edges = []
    for r in range(rows):
        for c in range(cols):
            q = r * cols + c
            if c + 1 < cols:
                edges.append((q, q + 1))
            if r + 1 < rows:
                edges.append((q, q + cols))
    return edges


T_1D = [round(DT * k, 2) for k in range(1, 13)]
T_2D = [round(DT * k, 2) for k in range(1, 7)]
PROBLEMS = {
    "stage1": dict(model="tfim", n=12, edges=chain_edges(12), init="0" * 12, staggered=False, times=T_1D),
    "stage2": dict(model="xxz", n=12, edges=chain_edges(12), init="01" * 6, staggered=True, times=T_1D),
    "stage3_3x3": dict(model="tfim", n=9, edges=lattice_edges(3, 3), init="0" * 9, staggered=False, times=T_2D),
    "stage3_4x4": dict(model="tfim", n=16, edges=lattice_edges(4, 4), init="0" * 16, staggered=False, times=T_2D),
    "stage3": dict(model="tfim", n=36, edges=lattice_edges(6, 6), init="0" * 36, staggered=False, times=T_2D),
}


def observable_weights(problem):
    n = problem["n"]
    return np.array([(-1.0) ** i for i in range(n)]) if problem["staggered"] else np.ones(n)


def two_qubit_gates_per_step(problem, order):
    """rxx gates in one Trotter step of the repo's circuits."""
    per_bond = 3 if problem["model"] == "xxz" else 1      # XX, YY and ZZ each cost one rxx
    return len(problem["edges"]) * per_bond * (3 if order == 3 else 1)


# ----------------------------------------------------------------------------- noise-free Trotter circuits
def trotter_values(problem, order, substeps=1):
    """Observable after every DT of evolution under the repo's product formula, without noise.

    substeps is the number of Trotter steps per DT: 1 reproduces the stored circuits (step DT),
    2 uses step DT/2. Plain statevector simulation, fine up to 16 qubits.
    """
    n, edges = problem["n"], problem["edges"]
    index = np.arange(2 ** n)
    z = np.array([1.0 - 2.0 * ((index >> q) & 1) for q in range(n)])       # z[q] = Z eigenvalue of qubit q
    observable = observable_weights(problem) @ z / n
    z_sum = z.sum(axis=0)
    flipped = {e: index ^ ((1 << e[0]) | (1 << e[1])) for e in edges}
    psi = np.zeros(2 ** n, dtype=complex)
    psi[sum(1 << q for q, bit in enumerate(problem["init"]) if bit == "1")] = 1.0
    dt = DT / substeps

    def xx(psi, a, e):            # exp(-i a X_i X_j)
        return np.cos(a) * psi - 1j * np.sin(a) * psi[flipped[e]]

    def yy(psi, a, e):            # exp(-i a Y_i Y_j)
        return np.cos(a) * psi + 1j * np.sin(a) * z[e[0]] * z[e[1]] * psi[flipped[e]]

    def zz(psi, a, e):            # exp(-i a Z_i Z_j)
        return np.exp(-1j * a * z[e[0]] * z[e[1]]) * psi

    def bonds(psi, a):
        for e in edges:
            psi = xx(psi, J * a, e)
        return psi

    def fields(psi, a):
        return np.exp(-1j * H_FIELD * a * z_sum) * psi

    def step(psi):
        if problem["model"] == "xxz":                       # first order: XX, YY, ZZ bond by bond
            for e in edges:
                psi = zz(yy(xx(psi, J * dt, e), J * dt, e), J * DELTA * dt, e)
        elif order == 1:                                    # all bonds, then all fields
            psi = fields(bonds(psi, dt), dt)
        else:                                               # third order (Ruth): field, bond, three times
            for f, b in ((7 / 24, 2 / 3), (3 / 4, -2 / 3), (-1 / 24, 1.0)):
                psi = bonds(fields(psi, f * dt), b * dt)
        return psi

    values = []
    for _ in problem["times"]:
        for _ in range(substeps):
            psi = step(psi)
        values.append(float(observable @ np.abs(psi) ** 2))
    return np.array(values)


_TROTTER_CACHE = {}


def trotter_and_error(key, order):
    """Noise-free value at step DT, and the step-halving estimate of its Trotter error."""
    if (key, order) not in _TROTTER_CACHE:
        problem = PROBLEMS[key]
        # Convergence order p. The Ising "order 1" circuit differs from the symmetric second-order
        # one only by Z rotations before the Z-basis measurement, so it converges with p = 2.
        p = 1 if problem["model"] == "xxz" else (2 if order == 1 else 3)
        coarse = trotter_values(problem, order, 1)
        fine = trotter_values(problem, order, 2)
        _TROTTER_CACHE[(key, order)] = (coarse, np.abs(coarse - fine) / (1 - 2.0 ** -p))
    return _TROTTER_CACHE[(key, order)]


# ----------------------------------------------------------------------------- stored data
def dataset(key, order, label, platform, mean, sigma, shots, even=None):
    problem = PROBLEMS[key]
    times = np.array(problem["times"])
    n2q = two_qubit_gates_per_step(problem, order) * np.rint(times / DT).astype(int)
    return dict(key=key, order=order, label=label, platform=platform, times=times,
                mean=np.asarray(mean, float), sigma=np.asarray(sigma, float), shots=shots,
                even=None if even is None else np.asarray(even, float),
                n2q=n2q, g2=2.0 * n2q / problem["n"])


def counts_statistics(counts, problem):
    """Mean, standard error, shots and even-parity fraction from one circuit's counts."""
    n, weights = problem["n"], observable_weights(problem)
    values, number, even = [], [], []
    for bits, count in counts.items():
        bits = str(bits).replace(" ", "").zfill(n)
        z = np.array([1.0 - 2.0 * int(ch) for ch in reversed(bits)])       # rightmost character is qubit 0
        values.append(weights @ z / n)
        number.append(count)
        even.append(bits.count("1") % 2 == 0)
    values, number, even = np.array(values), np.array(number), np.array(even)
    shots = number.sum()
    mean = values @ number / shots
    variance = (values - mean) ** 2 @ number / (shots - 1)
    return mean, np.sqrt(variance / shots), int(shots), number[even].sum() / shots


def from_counts(path, key, order, label, platform, fold=1):
    """Unmitigated series from a results file that stores raw counts (fold 1 circuits only)."""
    data = json.loads(path.read_text())
    problem = PROBLEMS[key]
    if "metadata" in data:
        rows = sorted((meta["time"], counts) for meta, counts in zip(data["metadata"], data["counts"])
                      if meta.get("fold", 1) == fold)
        selected = [counts for _, counts in rows]
    else:                                   # local order-3 file: circuits ordered by time, folds 1, 3, 5
        selected = data["counts"][(1, 3, 5).index(fold)::3]
    stats = np.array([counts_statistics(counts, problem) for counts in selected])
    return dataset(key, order, label.format(shots=int(stats[0, 2])), platform,
                   stats[:, 0], stats[:, 1], int(stats[0, 2]), stats[:, 3])


def load_data():
    combined = {k: json.loads((VAL / "results" / "combined_zne_stages" / f"{k}.json").read_text())
                for k in ("stage1", "stage2", "stage3_3x3", "stage3_4x4")}
    exact = {k: np.array(v["exact"]) for k, v in combined.items()}
    aer, ionq = "Local Aer simulator", "IonQ simulator (Forte 1 noise model)"
    orders_3x3 = json.loads((VAL / "results" / "order_stage3_3x3_orders_plot.json").read_text())

    def aer_baseline(key):                  # order-1 circuits, 600 shots (scripts/combined_zne_stages.py)
        c = combined[key]
        return dataset(key, 1, f"{aer}, order 1, 600 shots", "aer", c["baseline"], c["baseline_error"], 600)

    def aer_3x3(name, order):
        r = orders_3x3[name]
        return dataset("stage3_3x3", order, f"{aer}, order {order}, {r['shots']:,} shots", "aer",
                       r["values"], r["errors"], r["shots"])

    data = {
        "s1_aer_o1": aer_baseline("stage1"),
        "s1_aer_o3": from_counts(VAL / "stage1_order3_local_results.json", "stage1", 3,
                                 aer + ", order 3, {shots} shots", "aer"),
        "s1_ionq_o1": from_counts(VAL / "stage1_baseline_results.json", "stage1", 1,
                                  ionq + ", order 1, {shots} shots", "ionq"),
        "s1_ionq_o3": from_counts(VAL / "stage1_base3_results.json", "stage1", 3,
                                  ionq + ", order 3, {shots} shots", "ionq"),
        "s2_aer_o1": aer_baseline("stage2"),
        "s2_ionq_o1": from_counts(VAL / "stage2_baseline_results.json", "stage2", 1,
                                  ionq + ", order 1, {shots} shots", "ionq"),
        "3x3_aer_o1": aer_3x3("order1_baseline", 1),
        "3x3_aer_o3": aer_3x3("order3_raw", 3),
        "4x4_aer_o1": aer_baseline("stage3_4x4"),
        "6x6_qpu_o3": from_counts(VAL / "stage3_qpu_order3_folds13_600_results.json", "stage3", 3,
                                  "IonQ Forte 1 QPU, order 3, {shots} shots", "qpu"),
    }
    return data, exact


# ----------------------------------------------------------------------------- device noise
def fit_lambda_p(datasets):
    """Error rate per two-qubit gate from parity decay: 2r - 1 = (1 - 2 eps_spam)^n exp(-lam_p N2q)."""
    n2q = np.concatenate([d["n2q"] for d in datasets]).astype(float)
    n = np.concatenate([np.full(len(d["n2q"]), PROBLEMS[d["key"]]["n"]) for d in datasets])
    r = np.concatenate([d["even"] for d in datasets])
    shots = np.concatenate([np.full(len(d["n2q"]), d["shots"]) for d in datasets])
    parity = 2 * r - 1
    parity_error = 2 * np.sqrt(np.clip(r * (1 - r), 1e-4, None) / shots)

    def model(x, lam):
        return (1 - 2 * EPS_SPAM) ** n * np.exp(-lam * x)

    (lam,), cov = curve_fit(model, n2q, parity, p0=[0.01], sigma=parity_error, absolute_sigma=True)
    chi2 = np.sum(((parity - model(n2q, lam)) / parity_error) ** 2)
    scale = max(1.0, np.sqrt(chi2 / (len(parity) - 1)))     # widen the error if the fit is poor
    return float(lam), float(np.sqrt(cov[0, 0]) * scale)


def fit_kappa(datasets, lam_p):
    """Spreading factor: measured = (1 - 2 eps_spam) exp(-kappa lam_p g2) x noise-free Trotter value."""
    g2 = np.concatenate([d["g2"] for d in datasets])
    measured = np.concatenate([d["mean"] for d in datasets])
    sigma = np.concatenate([d["sigma"] for d in datasets])
    ideal = np.concatenate([trotter_and_error(d["key"], d["order"])[0] for d in datasets])

    def model(x, kappa):
        return (1 - 2 * EPS_SPAM) * np.exp(-kappa * lam_p * x) * ideal

    (kappa,), cov = curve_fit(model, g2, measured, p0=[1.2], sigma=sigma, absolute_sigma=True)
    chi2 = np.sum(((measured - model(g2, kappa)) / sigma) ** 2)
    scale = max(1.0, np.sqrt(chi2 / (len(measured) - 1)))
    return float(kappa), float(np.sqrt(cov[0, 0]) * scale)


def error_bars(d, eps_trotter, lam_p, lam_p_error, kappa):
    """Lower and upper error-bar lengths around the measured mean, with each term kept."""
    m, sigma = d["mean"], d["sigma"]
    # The attenuation is evaluated at lam_p plus its uncertainty, so the bar errs on the long side.
    attenuation = (1 - 2 * EPS_SPAM) * np.exp(-kappa * (lam_p + lam_p_error) * d["g2"])
    eps_device = (np.abs(m) + Z * sigma) * (1 / attenuation - 1)
    inner = Z * sigma + eps_trotter
    # Device noise shrinks |m|, so its term goes on the side away from zero
    # (on both sides when the sign of m is not resolved).
    up = inner + np.where(m >= -Z * sigma, eps_device, 0.0)
    down = inner + np.where(m <= Z * sigma, eps_device, 0.0)
    return dict(inner=inner, up=up, down=down, attenuation=attenuation, eps_device=eps_device,
                eps_trotter=np.broadcast_to(eps_trotter, m.shape))


# ----------------------------------------------------------------------------- graphs
LEGEND_ORDER = ["Exact (ideal)", "Trotter circuit, no noise",
                "Measured mean with 2σ shot noise + Trotter error", "plus device noise"]


def draw_panel(ax, d, bars, exact=None, trotter=None):
    t, m = d["times"], d["mean"]
    if trotter is not None:
        ax.plot(t, trotter, color="0.6", lw=1.3, label="Trotter circuit, no noise")
    if exact is not None:
        ax.plot(t, exact, color="black", lw=1.8, label="Exact (ideal)")
    ax.errorbar(t, m, yerr=[bars["down"], bars["up"]], fmt="none", ecolor="tab:blue", elinewidth=1.0,
                capsize=3, label="plus device noise")
    ax.errorbar(t, m, yerr=bars["inner"], fmt="o", color="tab:blue", markersize=5, elinewidth=3.0,
                capsize=0, label="Measured mean with 2σ shot noise + Trotter error")
    title = d["label"]
    if exact is not None:
        full = np.sum((exact >= m - bars["down"]) & (exact <= m + bars["up"]))
        inner = np.sum(np.abs(exact - m) <= bars["inner"])
        title += f"\nexact inside full bar: {full}/{len(t)}   (shot + Trotter only: {inner}/{len(t)})"
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("Time t")
    ax.set_xticks(t if len(t) <= 6 else t[1::2])
    ax.grid(alpha=0.3)


def main():
    needed = [VAL / "results" / "combined_zne_stages" / "stage1.json",
              VAL / "stage3_qpu_order3_folds13_600_results.json"]
    if not all(path.exists() for path in needed):
        sys.exit(f"Could not find the repository data under {VAL}.\n"
                 "Place the error_bars folder in the root of the DQCStandardChallenge repository.")
    OUT.mkdir(exist_ok=True)
    data, exact = load_data()

    # Error rate per two-qubit gate on each platform.
    lam = {"aer": (LAM_AER, 0.0),
           "ionq": fit_lambda_p([data["s1_ionq_o1"], data["s1_ionq_o3"], data["s2_ionq_o1"]]),
           "qpu": fit_lambda_p([data["6x6_qpu_o3"]])}
    aer_check = fit_lambda_p([data["s1_aer_o3"]])
    # Spreading factor from the local Aer runs (known noise): one for chains, one for lattices.
    kappa_chain = fit_kappa([data["s1_aer_o1"], data["s1_aer_o3"]], LAM_AER)
    kappa_lattice = fit_kappa([data["3x3_aer_o1"], data["3x3_aer_o3"]], LAM_AER)
    kappa = {"stage1": kappa_chain[0], "stage2": kappa_chain[0],
             "stage3_3x3": kappa_lattice[0], "stage3_4x4": kappa_lattice[0], "stage3": kappa_lattice[0]}
    # 6x6 cannot be simulated: use twice the largest third-order Trotter error of the small lattices.
    eps_trotter_6x6 = 2 * max(trotter_and_error("stage3_3x3", 3)[1].max(),
                              trotter_and_error("stage3_4x4", 3)[1].max())

    figures = [
        ("fig1_stage1.png", "Stage 1: transverse-field Ising chain, 12 qubits", "Magnetization",
         ["s1_aer_o1", "s1_aer_o3", "s1_ionq_o1", "s1_ionq_o3"], (2, 2), (10.5, 8.2)),
        ("fig2_stage2.png", "Stage 2: XXZ Heisenberg chain, 12 qubits", "Staggered magnetization",
         ["s2_aer_o1", "s2_ionq_o1"], (1, 2), (10.5, 4.8)),
        ("fig3_stage3_3x3.png", "Stage 3 rehearsal: 3 x 3 Ising lattice, 9 qubits", "Magnetization",
         ["3x3_aer_o1", "3x3_aer_o3"], (1, 2), (10.5, 4.8)),
        ("fig4_stage3_4x4.png", "Stage 3 rehearsal: 4 x 4 Ising lattice, 16 qubits", "Magnetization",
         ["4x4_aer_o1"], (1, 1), (6.4, 4.9)),
        ("fig5_stage3_6x6_qpu.png", "Stage 3: 6 x 6 Ising lattice, 36 qubits (no exact answer exists)",
         "Magnetization", ["6x6_qpu_o3"], (1, 1), (6.4, 4.9)),
    ]
    rows, summary = [], []
    for filename, heading, ylabel, names, shape, size in figures:
        fig, axes = plt.subplots(*shape, figsize=size, sharey=True, squeeze=False)
        for ax, name in zip(axes.flat, names):
            d = data[name]
            checkable = d["key"] in exact
            if checkable:
                trotter, eps_trotter = trotter_and_error(d["key"], d["order"])
                reference = exact[d["key"]]
            else:
                trotter, eps_trotter, reference = None, eps_trotter_6x6, None
            lam_p, lam_p_error = lam[d["platform"]]
            bars = error_bars(d, eps_trotter, lam_p, lam_p_error, kappa[d["key"]])
            draw_panel(ax, d, bars, reference, trotter)
            low, high = d["mean"] - bars["down"], d["mean"] + bars["up"]
            inside = [None] * len(low) if reference is None else (reference >= low) & (reference <= high)
            inside_inner = ([None] * len(low) if reference is None
                            else np.abs(reference - d["mean"]) <= bars["inner"])
            for i, t in enumerate(d["times"]):
                rows.append({
                    "figure": filename, "panel": d["label"], "time": t, "shots": d["shots"],
                    "measured": d["mean"][i], "sigma_shot": d["sigma"][i],
                    "eps_trotter": bars["eps_trotter"][i], "two_qubit_gates": int(d["n2q"][i]),
                    "g2": d["g2"][i], "lambda_p": lam_p, "lambda_p_error": lam_p_error,
                    "kappa": kappa[d["key"]], "attenuation": bars["attenuation"][i],
                    "eps_device": bars["eps_device"][i], "bar_low": low[i], "bar_high": high[i],
                    "exact": "" if reference is None else reference[i],
                    "exact_inside_full_bar": "" if reference is None else bool(inside[i]),
                    "exact_inside_shot_trotter_bar": "" if reference is None else bool(inside_inner[i]),
                })
            summary.append((filename, d["label"], len(low),
                            None if reference is None else int(np.sum(inside)),
                            None if reference is None else int(np.sum(inside_inner))))
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        found = dict(zip(*axes.flat[0].get_legend_handles_labels()[::-1]))     # label -> handle
        labels = [label for label in LEGEND_ORDER if label in found]
        fig.suptitle(heading, fontsize=12, fontweight="bold")
        legend_rows = 1 if size[0] > 8 else 2                # narrow figures need two legend rows
        fig.legend([found[label] for label in labels], labels, loc="lower center",
                   ncol=int(np.ceil(len(labels) / legend_rows)), fontsize=8.5, frameon=False)
        fig.tight_layout(rect=(0, (0.15 + 0.28 * legend_rows) / size[1], 1, 1))   # room for the legend
        fig.savefig(OUT / filename, dpi=200)
        plt.close(fig)

    with open(OUT / "error_budget.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v)
                             for k, v in row.items()})

    print("Error rate per two-qubit gate, lam_p")
    print(f"  local Aer simulator   {LAM_AER:.4f}            (set by its noise model; "
          f"parity fit to its counts gives {aer_check[0]:.4f} +/- {aer_check[1]:.4f})")
    print(f"  IonQ simulator        {lam['ionq'][0]:.4f} +/- {lam['ionq'][1]:.4f}  (parity fit)")
    print(f"  Forte 1 QPU           {lam['qpu'][0]:.4f} +/- {lam['qpu'][1]:.4f}  (parity fit)")
    print(f"Spreading factor kappa: chains {kappa_chain[0]:.2f} +/- {kappa_chain[1]:.2f}, "
          f"lattices {kappa_lattice[0]:.2f} +/- {kappa_lattice[1]:.2f}")
    print(f"Readout error per qubit, eps_spam: {EPS_SPAM:.4f}")
    print(f"Trotter error used for 6 x 6: {eps_trotter_6x6:.4f}")
    print("\nTimes at which the exact value lies inside the error bar")
    print(f"  {'graph':24s} {'panel':58s} {'full bar':>9s} {'shot+Trotter':>13s}")
    for filename, label, count, full, inner in summary:
        shown = ("     -", "     -") if full is None else (f"{full:2d}/{count:<2d}", f"{inner:2d}/{count:<2d}")
        print(f"  {filename:24s} {label:58s} {shown[0]:>9s} {shown[1]:>13s}")
    checked = [s for s in summary if s[3] is not None]
    print(f"  all simulated panels: {sum(s[3] for s in checked)}/{sum(s[2] for s in checked)} full bar, "
          f"{sum(s[4] for s in checked)}/{sum(s[2] for s in checked)} shot + Trotter only")
    print(f"\nGraphs and error_budget.csv written to {OUT}")


if __name__ == "__main__":
    main()
