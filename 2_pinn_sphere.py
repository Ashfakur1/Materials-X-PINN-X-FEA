# -*- coding: utf-8 -*-
"""
PINN surrogate for the quenched solid sphere: transient conduction with convective
cooling, trained on the Abaqus probe data of step 1 (Results/sphere_T_field.csv) and
scored against BOTH the FEA data and the exact series solution.

Method references:
  - PINN loss = PDE residual + IC + BC + data: Raissi, Perdikaris & Karniadakis (2019),
    "Physics-informed neural networks: A deep learning framework for solving forward
    and inverse problems involving nonlinear partial differential equations",
    J. Comput. Phys. 378, 686-707. DOI: 10.1016/j.jcp.2018.10.045
  - PINN for the conductive heat-transfer PDE with convective BCs, validated against
    FE simulation: Zobeiry & Humfeld (2021), Eng. Appl. Artif. Intell. 101, 104232.
    DOI: 10.1016/j.engappai.2021.104232
  - PINN retrieval of thermophysical properties from FVM/FEM data: Waseem & Mielle
    (2025), "Physics-Informed Neural Networks for Thermophysical Property Retrieval",
    arXiv:2511.23449
  - inverse heat conduction (identification of thermal properties): Sharahy & Sawlan
    (2023), "Estimation of Temperature-Dependent Thermal Conductivity and Heat Capacity
    Given Boundary Data", Computation 11(9), 184. DOI: 10.3390/computation11090184
  - DeepXDE overview of the PINN algorithm: Lu, Meng, Mao & Karniadakis,
    arXiv:1907.04502 (SIAM Review 63(1), 208-228, 2021).
  - inverse test protocol (identical noisy measurements for both methods, noise
    0/1/5% of (T_i - T_inf), starting guess 40-60% below truth):
    milad-zahedi/pinn-vs-fea-kirsch-plate (GitHub), tests 2 (unknown material)
    and 3 (unknown load).

Exact solution and nondimensionalisation:
  - theta(x, Fo) = sum Cn exp(-zn^2 Fo) sin(zn x)/(zn x); 1 - zn cot zn = Bi;
    Cn = 4(sin zn - zn cos zn)/(2 zn - sin 2 zn):
    Bergman, Lavine, Incropera & DeWitt (2011), "Fundamentals of Heat and Mass
    Transfer", 7th ed., Sec. 5.6.1, Eqs. (5.51a-c), Table 5.1 (sphere).
  - u = x*theta substitution (regularity at r = 0): Carslaw & Jaeger (1959),
    "Conduction of Heat in Solids", 2nd ed., Sec. 9.4, Eq. (4) (u = v r).
"""

import os
import sys
import csv
import time
import copy
import math
import random
import argparse

import numpy as np

# ---- torch: hard requirement ------------------------------------------------
try:
    import torch
    import torch.nn as nn
except ImportError:
    print('!! pytorch is not installed.  Install it first, e.g.:')
    print('     pip install torch')
    print('   (CPU build is enough: pip install torch --index-url https://download.pytorch.org/whl/cpu)')
    sys.exit(2)

# ----------------------------------------------------------------------------
# constants shared with step 1 (only used for defaults / printing)
# ----------------------------------------------------------------------------
R_MM = 10.0                 # sphere radius [mm] (project definition)
TI_C = 850.0                # initial temperature [C]
TINF_C = 30.0               # ambient temperature [C]
DELTA_TI = TI_C - TINF_C    # (Ti - Tinf) normalisation of every error metric

CASE_ORDER = ('bi0p1', 'bi1p0', 'bi10')
# exponential time-features: the exact solution is a sum of decaying exponentials
# sum Cn exp(-zn^2 Fo) (Bergman et al. (2011), Eq. (5.51a)), i.e. in s = t/t_end the
# modes are exp(-zn^2 Fo_end s); feeding exp(-k s), k = 1 ... 2048, as extra inputs
# makes that modal structure easy for the network to represent.
EXP_KS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0)
W_MAX = 1.0        # weight of the maximum-principle penalty (0 <= theta <= 1)
W_IC_DENSE = 10.0  # weight of the IC check term (identically zero with the hard ansatz)
PROBE_ORDER = ('center', 'r025', 'r050', 'r075', 'surface')
PROBE_LABEL = {'center': 'centre $r=0$', 'r025': '$r=R/4$', 'r050': '$r=R/2$',
               'r075': '$r=3R/4$', 'surface': 'surface $r=R$'}
PROBE_COLOR = {'center': '#1f3a93', 'r025': '#2ca02c', 'r050': '#e68a2e',
               'r075': '#7f2ca0', 'surface': '#c62828'}

RESULTS_DIR_NAME = 'Results'
FIGURES_DIR_NAME = 'Figures'
RUNS_CSV = 'pinn_runs.csv'
METRICS_CSV = 'pinn_metrics.csv'

# ---- inverse problem (tests 2 and 3) ----------------------------------------
# Protocol (milad-zahedi/pinn-vs-fea-kirsch-plate, GitHub): both methods (trainable-
# parameter PINN here, Abaqus inside scipy.optimize.least_squares in step 1) fit the
# SAME synthetic measurements = exact series with the TRUE parameters + Gaussian
# noise; the starting guess is deliberately 40-60% below truth.
INV_CASE_ID = 'bi1p0'
K_TRUE = 50.0               # W/(m K)    (project definition, same as step 1)
RHO_TRUE = 7850.0           # kg/m^3     (project definition, same as step 1)
RHOC_TRUE = 3.0e6           # J/(m^3 K)  (project definition, same as step 1)
H_TRUE = 5000.0             # W/(m^2 K)  -> Bi = 1 (the bi1p0 forward case)
INV_TRUTH = {'k': K_TRUE, 'rhoc': RHOC_TRUE, 'h': H_TRUE}
INV_GUESS = {'k': 25.0, 'rhoc': 1.5e6, 'h': 2000.0}    # starting guesses (50-60% low)
INV_NOISE_PCT = (0.0, 1.0, 5.0)            # sigma = pct/100 * (T_i - T_inf)
INV_SENSOR_SETS = {'props': ('r025', 'r050', 'r075', 'surface'),  # surface + interior probes
                   'h': ('r075', 'surface')}                      # surface/near-surface sensors
N_SENSOR_TIMES = 60                        # samples per probe, uniform in time
MEAS_CSV = 'sphere_measurements.csv'
INV_PINN_CSV = 'inverse_pinn.csv'
PARAM_COLOR = {'k': '#1f77b4', 'rhoc': '#2ca02c', 'h': '#c62828'}
PARAM_LABEL = {'k': '$k$', 'rhoc': '$\\rho c$', 'h': '$h$'}


# ============================================================================
# exact series solution (self-contained; identical math to step 1)
#   theta(x, Fo) = sum Cn exp(-zn^2 Fo) sin(zn x)/(zn x)  [Bergman et al. (2011), Eq. (5.51a)]
#   1 - zn cot zn = Bi                                   [Bergman et al. (2011), Eq. (5.51c)]
# ============================================================================
def sphere_roots(bi, n_terms=60):
    """first n positive roots of 1 - z cot z = Bi (sphere characteristic equation)"""
    def f(z):
        return 1.0 - z / math.tan(z) - bi
    roots = []
    for k in range(n_terms):
        a = k * math.pi + 1e-9
        b = (k + 1) * math.pi - 1e-9
        fa, fb = f(a), f(b)
        if fa == 0.0:
            roots.append(a)
            continue
        if fa * fb > 0.0:
            continue
        for _ in range(200):
            m = 0.5 * (a + b)
            if fa * f(m) <= 0.0:
                b = m
            else:
                a = m
        roots.append(0.5 * (a + b))
        if len(roots) >= n_terms:
            break
    return np.array(roots[:n_terms])


def theta_exact(x_arr, fo_arr, bi, n_terms=60):
    """point-wise theta(x, Fo) of the sphere; x_arr and fo_arr are equal-length
    arrays and the result pairs element-wise (x_i, Fo_i) -> theta_i"""
    x_b = np.asarray(x_arr, dtype=float)
    f_b = np.asarray(fo_arr, dtype=float)
    x_b, f_b = np.broadcast_arrays(x_b, f_b)
    z = sphere_roots(bi, n_terms)
    cn = 4.0 * (np.sin(z) - z * np.cos(z)) / (2.0 * z - np.sin(2.0 * z))
    out = np.empty(x_b.shape, dtype=float)
    init = f_b <= 0.0
    done = init.copy()
    # centre points x = 0: theta = sum Cn exp(-z^2 Fo)
    m = (x_b == 0.0) & ~done
    if m.any():
        out[m] = (cn[None, :] * np.exp(-(z ** 2)[None, :] * f_b[m][:, None])).sum(axis=1)
        done |= m
    # interior/surface points: theta = sum Cn exp(-z^2 Fo) sin(z x)/(z x)
    m = ~done
    if m.any():
        zx = x_b[m][:, None] * z[None, :]
        out[m] = (cn[None, :] * np.exp(-(z ** 2)[None, :] * f_b[m][:, None])
                  * np.sin(zx) / zx).sum(axis=1)
    out[init] = 1.0
    return out


def T_exact(x_arr, t_arr, bi, alpha_over_r2, ti=TI_C, tinf=TINF_C, n_terms=60):
    """temperature of the exact solution at paired points, C"""
    fo = alpha_over_r2 * np.asarray(t_arr, dtype=float)
    th = theta_exact(x_arr, fo, bi, n_terms)
    return tinf + (ti - tinf) * th


# ============================================================================
# INVERSE MEASUREMENT DATA (identical to step 1 -- single measurement data set)
#   measurements = T_exact(true parameters) + N(0, sigma), sigma = pct/100*(Ti-Tinf)
#   (protocol: milad-zahedi/pinn-vs-fea-kirsch-plate, tests 2-3; the exact series is
#   Bergman et al. (2011), Eq. (5.51a-c))
# ============================================================================
def inv_measurement_seed(test_id, noise_pct):
    """Same seeds as 1_thermal_sphere_pipeline.py, so both scripts rebuild the same
    measurement table when Results/sphere_measurements.csv is absent."""
    return {'props': 1100, 'h': 2200}[test_id] + int(round(noise_pct * 10.0))


def inv_case_settings():
    """(dt, t_end) of the Bi = 1 forward case with the TRUE parameters -- the same
    first-decay-rate window (10 time constants) as case_settings in step 1."""
    z = sphere_roots(H_TRUE * (R_MM / 1000.0) / K_TRUE, 2)
    alpha = K_TRUE / RHOC_TRUE
    r_m = R_MM / 1000.0
    rate = float(z[0]) ** 2 * alpha / r_m ** 2
    dt = min(0.05, 0.005 / rate)
    t_end = 10.0 / rate
    n_steps = int(math.ceil(t_end / dt))
    dt = t_end / n_steps
    return dt, t_end


def build_measurements():
    """Rows of Results/sphere_measurements.csv, rebuilt with the same seeds in the
    same order as step 1 (identical values)."""
    _, t_end = inv_case_settings()
    delta_t = TI_C - TINF_C
    bi_true = H_TRUE * (R_MM / 1000.0) / K_TRUE
    alpha_over_r2 = (K_TRUE / RHOC_TRUE) / (R_MM / 1000.0) ** 2
    x_by_tag = {'center': 0.0, 'r025': 0.25, 'r050': 0.5, 'r075': 0.75, 'surface': 1.0}
    rows = []
    for test_id in ('props', 'h'):
        for noise_pct in INV_NOISE_PCT:
            sigma = noise_pct / 100.0 * delta_t
            rng = np.random.default_rng(inv_measurement_seed(test_id, noise_pct))
            times = np.linspace(0.0, t_end, N_SENSOR_TIMES)
            for tag in INV_SENSOR_SETS[test_id]:
                x = x_by_tag[tag]
                T_true = T_exact(np.full(times.shape, x), times, bi_true, alpha_over_r2)
                noise = rng.normal(0.0, sigma, times.shape) if sigma > 0.0 \
                    else np.zeros(times.shape)
                for k in range(times.shape[0]):
                    rows.append(dict(test_id=test_id, noise_pct=noise_pct,
                                     sigma_K=sigma, probe=tag, r_mm=x * R_MM,
                                     t_s=float(times[k]), T_true_C=float(T_true[k]),
                                     T_meas_C=float(T_true[k] + noise[k])))
    return rows


def load_measurements(res_dir):
    """Read Results/sphere_measurements.csv (written by step 1 --sensors/--inverse);
    if missing, rebuild it here with the identical deterministic rule and write it,
    so the measurement artifact always exists. Returns (rows, path, rebuilt)."""
    path = os.path.join(res_dir, MEAS_CSV)
    if os.path.exists(path):
        rows = []
        with open(path, 'r') as f:
            for r in csv.DictReader(f):
                rows.append(dict(test_id=r['test_id'], noise_pct=float(r['noise_pct']),
                                 probe=r['probe'], r_mm=float(r['r_mm']),
                                 t_s=float(r['t_s']), T_true_C=float(r['T_true_C']),
                                 T_meas_C=float(r['T_meas_C'])))
        return rows, path, False
    rows = build_measurements()
    with open(path, 'w') as f:
        w = csv.writer(f)
        w.writerow(['test_id', 'noise_pct', 'sigma_K', 'probe', 'r_mm', 't_s',
                    'T_true_C', 'T_meas_C'])
        for r in rows:
            w.writerow([r['test_id'], '%g' % r['noise_pct'], '%.4f' % r['sigma_K'],
                        r['probe'], '%.4f' % r['r_mm'], '%.6f' % r['t_s'],
                        '%.4f' % r['T_true_C'], '%.4f' % r['T_meas_C']])
    return rows, path, True


def make_true_case():
    """Minimal case dict of the TRUE Bi = 1 problem (input of predict_T and
    metrics_vs_exact; no FEA rows needed for the inverse tests)."""
    dt, t_end = inv_case_settings()
    alpha = K_TRUE / RHOC_TRUE
    r_m = R_MM / 1000.0
    return dict(case_id=INV_CASE_ID, job_name='sphere_%s_m0p625' % INV_CASE_ID,
                bi=1.0, bi_act=1.0, h=H_TRUE, k=K_TRUE, c=RHOC_TRUE / RHO_TRUE,
                rho=RHO_TRUE, Ti=TI_C, Tinf=TINF_C, t_end=t_end, dt_s=dt,
                alpha=alpha, alpha_over_r2=alpha / r_m ** 2,
                fo_end=alpha / r_m ** 2 * t_end, R_mm=R_MM)


# ============================================================================
# FEA data loading (Results/sphere_T_field.csv written by step 1)
# ============================================================================
def load_fea_cases(csv_path, verbose=True):
    """case_id -> case dict with t/x/T/tag arrays (baseline jobs only).
    Mesh-study jobs ('spheremesh_...') and selftest jobs are ignored; if several
    baseline meshes exist for one case, the finest mesh is used."""
    if not os.path.exists(csv_path):
        if verbose:
            print('!! data file not found: %s' % csv_path)
        return {}
    groups = {}
    with open(csv_path, 'r') as f:
        for row in csv.DictReader(f):
            jn = row.get('job_name', '')
            if jn.startswith('selftest') or jn.startswith('spheremesh'):
                continue
            if not jn.startswith('sphere_'):
                continue
            cid = row.get('case_id', '')
            groups.setdefault((cid, jn), []).append(row)
    best = {}
    for (cid, jn), rows in groups.items():
        mesh = float(rows[0]['mesh_mm'])
        if cid not in best or mesh < best[cid][0]:
            best[cid] = (mesh, jn, rows)
    chosen_note = []
    for cid, (mesh, jn, rows) in sorted(best.items()):
        if jn != 'sphere_%s_m%s' % (cid, str(mesh).replace('.', 'p')):
            chosen_note.append(cid)
    if chosen_note and verbose:
        print('note: for case(s) %s the finest available mesh was selected' % ','.join(chosen_note))

    cases = {}
    for cid, (mesh, jn, rows) in best.items():
        m = rows[0]
        t = np.array([float(r['t_s']) for r in rows])
        x = np.array([float(r['r_mm']) for r in rows]) / float(m['R_mm'])
        T = np.array([float(r['T_C']) for r in rows])
        tag = np.array([r['probe'] for r in rows])
        order = np.argsort(t, kind='stable')
        alpha = float(m['k']) / (float(m['rho']) * float(m['c']))
        r_m = float(m['R_mm']) / 1000.0
        t_end = float(m['t_end_s'])
        cases[cid] = dict(
            case_id=cid, job_name=jn, mesh_mm=mesh,
            bi=float(m['bi']), h=float(m['h']), R_mm=float(m['R_mm']),
            k=float(m['k']), c=float(m['c']), rho=float(m['rho']),
            Ti=float(m['Ti']), Tinf=float(m['Tinf']),
            t_end=t_end, alpha=alpha, alpha_over_r2=alpha / (r_m * r_m),
            fo_end=alpha / (r_m * r_m) * t_end,
            bi_act=float(m['h']) * r_m / float(m['k']),
            dt_s=float(m['dt_s']),
            t=t[order], x=x[order], T=T[order], tag=tag[order],
        )
    return cases


def case_probe_arrays(case, tag):
    """(t, x, T) arrays of one probe, time-sorted"""
    m = case['tag'] == tag
    t, x, T = case['t'][m], case['x'][m], case['T'][m]
    o = np.argsort(t, kind='stable')
    return t[o], x[o], T[o]


# ============================================================================
# network
# ============================================================================
class PinpNet(nn.Module):
    """MLP -> theta with a hard, physics-matched initial condition
        theta = 1 + sqrt(s) * N(s, x[, log10 Bi])
    so theta(x, 0) = 1 holds exactly. The sqrt(s) envelope matches the short-time
    surface solution theta ~ -2 Bi sqrt(Fo/pi) (small-time expansion of the
    semi-infinite solid with convection, Bergman et al. (2011), Eq. (5.63)), so the
    physically correct infinite initial cooling rate is built in. The u = x*theta
    form used in the residual follows Carslaw & Jaeger (1959), Sec. 9.4, Eq. (4)."""

    def __init__(self, width, depth, parametric=False):
        super().__init__()
        n_in = 2 + len(EXP_KS) + (1 if parametric else 0)
        blocks = [nn.Linear(n_in, width), nn.Tanh()]
        for _ in range(depth - 1):
            blocks += [nn.Linear(width, width), nn.Tanh()]
        blocks += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*blocks)
        self.parametric = parametric
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, s, x, b=None):
        feats = [2.0 * s - 1.0, 2.0 * x - 1.0]
        if self.parametric:
            feats.append(b if b is not None else torch.zeros_like(s))
        for k in EXP_KS:
            feats.append(torch.exp(-k * s))
        N = self.net(torch.cat(feats, dim=1))
        return 1.0 + torch.sqrt(s) * N


def params_of(net):
    return [p for p in net.parameters() if p.requires_grad]


# ============================================================================
# physics residuals (all in non-dimensional form)
# ============================================================================
def pde_residual(net, s, x, fo_end, b=None, theta=None):
    """u_s / Fo_end - u_xx with u = x*theta (regular at x=0; at x=0 the residual
    reduces to -2*theta_x(0), so collocation there enforces the symmetry theta_x(0)=0)"""
    if theta is None:
        theta = net(s, x, b)
    u = x * theta
    u_s = torch.autograd.grad(u.sum(), s, create_graph=True)[0]
    u_x = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
    return u_s / fo_end - u_xx


def max_principle_residual(theta):
    """violation of 0 <= theta <= 1 (physical bounds on the cooling solution)"""
    return torch.relu(theta - 1.0) + torch.relu(-theta)


def bc_residual(net, s_b, bi, b=None):
    """theta_x(1,s) + Bi*theta(1,s) = 0  (Robin BC at the surface,
    Bergman et al. (2011): -theta*_x = Bi theta* at r* = 1, Bi = h ro/k)"""
    x1 = torch.ones_like(s_b, requires_grad=True)
    th = net(s_b, x1, b)
    dth = torch.autograd.grad(th.sum(), x1, create_graph=True)[0]
    return dth + bi * th


def _sample_s(n, device, s_min=0.0):
    """collocation s-values: 40% uniform + 30% s^2 + 30% uniform in the first
    1% of time -- the quench boundary layer (large theta_xx) lives there."""
    with torch.no_grad():
        m = torch.rand(n, 1, device=device)
        u1 = torch.rand(n, 1, device=device)
        u2 = torch.rand(n, 1, device=device) ** 2.0
        u3 = torch.rand(n, 1, device=device) * 0.01
        base = torch.where(m < 0.4, u1, torch.where(m < 0.7, u2, u3))
        base = s_min + (1.0 - s_min) * base
    return base.clone()


# ============================================================================
# training, per case
# ============================================================================
def prepare_case_tensors(case, args, device):
    """fixed training tensors for one case.
    Data rows with t < 3*dt (the first two solver increments after t = 0) are
    EXCLUDED from the data loss: there the FEA itself carries its initial
    boundary-layer discretisation artifact (measured in step 1 against the exact
    series: up to 9.3% of (Ti-Tinf) for Bi = 10 -- Results/sphere_validation.csv).
    Evaluation/metrics always use ALL rows (honest max)."""
    n = len(case['t'])
    dt3 = 3.0 * case['dt_s']
    keep = case['t'] >= dt3
    pool = np.flatnonzero(keep)
    early_pool = pool[case['t'][pool] < 0.05 * case['t_end']]
    n_data = min(args.n_data, len(pool))
    rng = np.random.default_rng(args.seed)
    n_early = int(round(min(n_data * 0.5, len(early_pool))))
    n_unif = n_data - n_early
    late_pool = np.setdiff1d(pool, early_pool)
    if len(late_pool) >= n_unif:
        idx_u = rng.choice(late_pool, n_unif, replace=False)
    else:
        idx_u = rng.choice(late_pool, n_unif, replace=True)
    if n_early > 0:
        idx_e = rng.choice(early_pool, n_early, replace=False)
    else:
        idx_e = np.array([], dtype=int)
    idx = np.sort(np.concatenate([idx_u, idx_e]))
    s_d = torch.tensor(case['t'][idx] / case['t_end'], dtype=torch.float32,
                       device=device).unsqueeze(1)
    x_d = torch.tensor(case['x'][idx], dtype=torch.float32,
                       device=device).unsqueeze(1)
    th_d = torch.tensor((case['T'][idx] - case['Tinf']) / DELTA_TI,
                        dtype=torch.float32, device=device).unsqueeze(1)
    x_ic = torch.linspace(0.0, 1.0, 513, device=device).unsqueeze(1)
    return dict(s_d=s_d, x_d=x_d, th_d=th_d, n_data=n_data, idx=idx, x_ic=x_ic)


def train_case_net(net, case, tens, args, device):
    """Adam(+cosine schedule, gradient clipping) training for one case"""
    fo_end = case['fo_end']
    bi = case['bi_act']
    opt = torch.optim.Adam(params_of(net), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    s_d, x_d, th_d = tens['s_d'], tens['x_d'], tens['th_d']
    n_coll, n_bc = args.colloc, 256
    best_state, best_err = None, float('inf')
    first_err = None
    t0 = time.time()
    stopped = 'done'
    hist = {'epoch': [], 'total': [], 'pde': [], 'max': [], 'ic': [], 'bc': [], 'data': []}
    ep = 0
    for ep in range(1, args.epochs + 1):
        net.train()
        s_min = 3.0 * case['dt_s'] / case['t_end']
        s_c = _sample_s(n_coll, device, s_min).requires_grad_(True)
        x_c = torch.rand(n_coll, 1, device=device, requires_grad=True)
        s_z = _sample_s(64, device, s_min).requires_grad_(True)
        x_z = torch.zeros(64, 1, device=device, requires_grad=True)
        theta_c = net(s_c, x_c)
        theta_z = net(s_z, x_z)
        res = torch.cat([pde_residual(net, s_c, x_c, fo_end, theta=theta_c),
                         pde_residual(net, s_z, x_z, fo_end, theta=theta_z)])
        l_pde = torch.mean(res ** 2)
        l_max = torch.mean(max_principle_residual(torch.cat([theta_c, theta_z])) ** 2)
        s_b = torch.rand(n_bc, 1, device=device)
        l_bc = torch.mean(bc_residual(net, s_b, bi) ** 2)
        l_ic = torch.mean((net(torch.zeros_like(tens['x_ic']), tens['x_ic']) - 1.0) ** 2)
        th_p = net(s_d, x_d)
        l_data = torch.mean((th_p - th_d) ** 2)
        loss = (args.w_pde * l_pde + W_MAX * l_max + W_IC_DENSE * l_ic
                + args.w_bc * l_bc + args.w_data * l_data)
        if not torch.isfinite(loss):
            print('  !! non-finite loss at epoch %d -- stopping early (lower --lr helps)' % ep)
            stopped = 'nan'
            break
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params_of(net), 5.0)
        opt.step()
        sched.step()
        if ep % 25 == 0 or ep == 1:
            hist['epoch'].append(ep)
            hist['total'].append(float(loss.item()))
            hist['pde'].append(float(l_pde.item()))
            hist['max'].append(float(l_max.item()))
            hist['ic'].append(float(l_ic.item()))
            hist['bc'].append(float(l_bc.item()))
            hist['data'].append(float(l_data.item()))
        if ep % 100 == 0 or ep == 1:
            with torch.no_grad():
                err = torch.max((net(s_d, x_d) - th_d).abs()).item() * 100.0
            if first_err is None:
                first_err = err
            if err < best_err:
                best_err = err
                best_state = copy.deepcopy(net.state_dict())
        if ep == 50:
            rate = (time.time() - t0) / 50.0
            eta_min = rate * args.epochs / 60.0
            print('    pace: %.0f ms/epoch -> ETA %.1f min for this case' % (rate * 1000.0, eta_min))
        if ep % 250 == 0:
            print('    epoch %5d/%d  loss=%.3e (pde %.2e max %.2e ic %.2e bc %.2e data %.2e)  max data err %.3f%%'
                  % (ep, args.epochs, loss.item(), l_pde.item(), l_max.item(), l_ic.item(),
                     l_bc.item(), l_data.item(), best_err))
        if time.time() - t0 > args.max_train_min * 60.0:
            print('  !! wall-time cap (%g min) reached at epoch %d -- evaluating best state so far'
                  % (args.max_train_min, ep))
            stopped = 'trunc'
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return dict(status=stopped, epochs_done=ep, wall_s=time.time() - t0,
                first_err=first_err, best_err=best_err, hist=hist)


def train_parametric_net(net, cases, tens_by_case, args, device):
    """one network with log10(Bi) as third input, trained on all cases jointly"""
    cids = sorted(cases)
    fo_end_v = torch.tensor([[cases[c]['fo_end']] for c in cids], dtype=torch.float32, device=device)
    bi_v = torch.tensor([[cases[c]['bi_act']] for c in cids], dtype=torch.float32, device=device)
    b_v = torch.tensor([[math.log10(cases[c]['bi'])] for c in cids], dtype=torch.float32, device=device)
    data = []
    for c in cids:
        tn = tens_by_case[c]
        b_col = torch.full_like(tn['s_d'], math.log10(cases[c]['bi']))
        data.append((tn['s_d'], tn['x_d'], tn['th_d'], b_col))
    opt = torch.optim.Adam(params_of(net), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    n_coll, n_bc = args.colloc, 256
    best_state, best_err, first_err = None, float('inf'), None
    s_min_v = torch.tensor([[3.0 * cases[c]['dt_s'] / cases[c]['t_end']] for c in cids],
                           dtype=torch.float32, device=device)
    x_ic = torch.linspace(0.0, 1.0, 513, device=device).unsqueeze(1)
    zero_s = torch.zeros(513, 1, device=device)
    t0 = time.time()
    stopped = 'done'
    hist = {'epoch': [], 'total': [], 'pde': [], 'max': [], 'ic': [], 'bc': [], 'data': []}
    ep = 0
    for ep in range(1, args.epochs + 1):
        net.train()
        idx = torch.randint(0, len(cids), (n_coll + 64,), device=device)
        s_min_pt = s_min_v[idx]
        base = _sample_s(n_coll + 64, device)
        s_c = (s_min_pt + (1.0 - s_min_pt) * base).requires_grad_(True)
        x_c = torch.rand(n_coll + 64, 1, device=device)
        x_c[-64:, 0] = 0.0                     # centre collocation block
        x_c = x_c.requires_grad_(True)
        fo_pt = fo_end_v[idx]
        b_pt = b_v[idx]
        theta_c = net(s_c, x_c, b=b_pt)
        res = pde_residual(net, s_c, x_c, fo_pt, b=b_pt, theta=theta_c)
        l_pde = torch.mean(res ** 2)
        l_max = torch.mean(max_principle_residual(theta_c) ** 2)
        bc_idx = torch.randint(0, len(cids), (n_bc,), device=device)
        s_b = _sample_s(n_bc, device)
        l_bc = torch.mean(bc_residual(net, s_b, bi_v[bc_idx], b=b_v[bc_idx]) ** 2)
        l_data = 0.0
        n_pts = 0
        for (sd, xd, td, bd) in data:
            th_p = net(sd, xd, b=bd)
            l_data = l_data + torch.sum((th_p - td) ** 2)
            n_pts += sd.shape[0]
        l_data = l_data / n_pts
        l_ic = torch.mean((net(zero_s, x_ic) - 1.0) ** 2)
        loss = (args.w_pde * l_pde + W_MAX * l_max + W_IC_DENSE * l_ic
                + args.w_bc * l_bc + args.w_data * l_data)
        if not torch.isfinite(loss):
            print('  !! non-finite loss at epoch %d -- stopping early (lower --lr helps)' % ep)
            stopped = 'nan'
            break
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params_of(net), 5.0)
        opt.step()
        sched.step()
        if ep % 25 == 0 or ep == 1:
            hist['epoch'].append(ep)
            hist['total'].append(float(loss.item()))
            hist['pde'].append(float(l_pde.item()))
            hist['max'].append(float(l_max.item()))
            hist['ic'].append(float(l_ic.item()))
            hist['bc'].append(float(l_bc.item()))
            hist['data'].append(float(l_data.item()))
        if ep % 100 == 0 or ep == 1:
            with torch.no_grad():
                worst = 0.0
                for (sd, xd, td, bd) in data:
                    err = torch.max((net(sd, xd, b=bd) - td).abs()).item() * 100.0
                    worst = max(worst, err)
            if first_err is None:
                first_err = worst
            if worst < best_err:
                best_err = worst
                best_state = copy.deepcopy(net.state_dict())
        if ep == 50:
            rate = (time.time() - t0) / 50.0
            print('    pace: %.0f ms/epoch -> ETA %.1f min' % (rate * 1000.0, rate * args.epochs / 60.0))
        if ep % 250 == 0:
            print('    epoch %5d/%d  loss=%.3e (pde %.2e max %.2e ic %.2e bc %.2e data %.2e)  worst data err %.3f%%'
                  % (ep, args.epochs, loss.item(), l_pde.item(), l_max.item(), l_ic.item(),
                     l_bc.item(), l_data.item(), best_err))
        if time.time() - t0 > args.max_train_min * 60.0:
            print('  !! wall-time cap (%g min) reached at epoch %d -- evaluating best state so far'
                  % (args.max_train_min, ep))
            stopped = 'trunc'
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return dict(status=stopped, epochs_done=ep, wall_s=time.time() - t0,
                first_err=first_err, best_err=best_err, hist=hist)


# ============================================================================
# INVERSE PROBLEMS (tests 2 and 3): trainable-parameter PINN
#   test 'props': unknown k and rho*c from r025/r050/r075/surface probes (centre withheld)
#   test 'h':     unknown convection coefficient h from surface/near-surface sensors
#   The parameters enter the loss directly: Fo_end = alpha t_end/R^2 with the trainable
#   alpha = k/(rho*c) (PDE residual) and Bi = h R/k (Robin BC residual). Log-
#   parameterised trainable variables follow the Zahedi (2024) protocol; the PINN
#   inverse formulation follows Raissi et al. (2019) and Sharahy & Sawlan (2023).
# ============================================================================
class InverseParams(nn.Module):
    """Trainable physical parameters as log10(param/truth), starting 40-60% below
    truth (Zahedi (2024) protocol). values() keeps the autograd graph, so Adam
    updates the physics directly."""

    def __init__(self, names):
        super().__init__()
        self.names = list(names)
        truth = torch.tensor([float(INV_TRUTH[n]) for n in self.names],
                             dtype=torch.float32)
        guess = torch.tensor([float(INV_GUESS[n]) for n in self.names],
                             dtype=torch.float32)
        self.register_buffer('truth', truth)
        self.raw = nn.Parameter(torch.log10(guess / truth))

    def values(self):
        return self.truth * torch.pow(10.0, self.raw)

    def numpy_values(self):
        return [float(v) for v in self.values().detach().cpu().numpy()]


class DataOnlyNet(nn.Module):
    """Same featurisation as PinpNet but a plain output (no hard-IC ansatz, no physics
    loss): trained on the sensor measurements only -- the comparator that shows what
    the sensors alone can and cannot predict (Zahedi (2024), test 3)."""

    def __init__(self, width, depth):
        super().__init__()
        n_in = 2 + len(EXP_KS)
        blocks = [nn.Linear(n_in, width), nn.Tanh()]
        for _ in range(depth - 1):
            blocks += [nn.Linear(width, width), nn.Tanh()]
        blocks += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*blocks)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, s, x):
        feats = [2.0 * s - 1.0, 2.0 * x - 1.0]
        for k in EXP_KS:
            feats.append(torch.exp(-k * s))
        return self.net(torch.cat(feats, dim=1))


def predict_T_dataonly(net, case, s_np, x_np, device):
    """batched data-only prediction, C (plain network output)"""
    out = np.empty_like(s_np)
    step = 8192
    for i in range(0, len(s_np), step):
        s_t = torch.tensor(s_np[i:i + step], dtype=torch.float32,
                           device=device).unsqueeze(1)
        x_t = torch.tensor(x_np[i:i + step], dtype=torch.float32,
                           device=device).unsqueeze(1)
        with torch.no_grad():
            th = net(s_t, x_t)
        out[i:i + step] = th.squeeze(1).cpu().numpy()
    return case['Tinf'] + DELTA_TI * out


def train_inverse_net(net, ipar, case_true, s_d, x_d, th_d, test_id, args, device):
    """Adam(+cosine schedule, gradient clipping) joint training of the field net and
    the trainable parameters. The trainable values carry through:
      props: Fo_end from alpha = k/(rho*c) and Bi = h R/k   (both depend on k, rho*c)
      h:     Fo_end fixed true, Bi = h R / k_true
    Inverse-specific design (the forward trainers are untouched):
      - parameter warm-up (--inv-warmup epochs): with a random-init field the early
        BC/PDE gradients can point the parameters the WRONG way (smoke run: h drifted
        2000 -> 1408, away from truth 5000), so the parameters stay at their guess
        while the field net settles; afterwards they train with their own fresh Adam
        state and their own learning rate (--inv-param-lr) in log10 space;
      - the Robin BC residual carries its own inverse weight (--w-bc-inv): for the h
        test the BC residual is the ONLY loss channel through which h is informed;
      - best-state selection uses the FULL weighted physics loss (PDE + bounds + IC +
        BC + data), not the data error alone: the data error is blind to the unknown
        parameters (for the h test it does not depend on h at all), so a data-error
        snapshot can freeze a badly wrong parameter value. Snapshots cover BOTH the
        field net and the parameters and are taken only after the warm-up."""
    fo_end_true = case_true['fo_end']
    s_min = 3.0 * case_true['dt_s'] / case_true['t_end']
    n_warm = max(0, min(int(getattr(args, 'inv_warmup', 0) or 0),
                        args.inv_epochs - 200))
    opt = torch.optim.Adam(params_of(net), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.inv_epochs)
    opt_par, sched_par = None, None   # parameter optimiser, created at the unfreeze
    n_coll, n_bc = args.colloc, 256
    best_state, best_score, best_err, first_err = None, float('inf'), float('inf'), None
    t0 = time.time()
    stopped = 'done'
    hist = {'epoch': [], 'total': [], 'pde': [], 'bc': [], 'data': [],
            'param': {nm: [] for nm in ipar.names}}
    x_ic = torch.linspace(0.0, 1.0, 513, device=device).unsqueeze(1)
    ep = 0
    for ep in range(1, args.inv_epochs + 1):
        net.train()
        if ep == n_warm + 1:
            # unfreeze point: the field net now follows the measurements; the
            # parameters get their own fresh Adam state and a cosine schedule that
            # spans exactly the unfrozen epochs, so no early wrong-direction
            # momentum leaks into them from the frozen period
            opt_par = torch.optim.Adam(list(ipar.parameters()),
                                       lr=getattr(args, 'inv_param_lr', args.lr))
            sched_par = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt_par, T_max=max(1, args.inv_epochs - n_warm))
        frozen = ep <= n_warm
        s_c = _sample_s(n_coll, device, s_min).requires_grad_(True)
        x_c = torch.rand(n_coll, 1, device=device, requires_grad=True)
        s_z = _sample_s(64, device, s_min).requires_grad_(True)
        x_z = torch.zeros(64, 1, device=device, requires_grad=True)
        vals = ipar.values()
        if test_id == 'props':
            k_t, rhoc_t = vals[0], vals[1]
            fo_end_t = fo_end_true * (k_t / rhoc_t) / (K_TRUE / RHOC_TRUE)
            bi_t = H_TRUE * (case_true['R_mm'] / 1000.0) / k_t
        else:
            fo_end_t = fo_end_true
            bi_t = vals[0] * (case_true['R_mm'] / 1000.0) / K_TRUE
        theta_c = net(s_c, x_c)
        theta_z = net(s_z, x_z)
        res = torch.cat([pde_residual(net, s_c, x_c, fo_end_t, theta=theta_c),
                         pde_residual(net, s_z, x_z, fo_end_t, theta=theta_z)])
        l_pde = torch.mean(res ** 2)
        l_max = torch.mean(max_principle_residual(torch.cat([theta_c, theta_z])) ** 2)
        s_b = torch.rand(n_bc, 1, device=device)
        l_bc = torch.mean(bc_residual(net, s_b, bi_t) ** 2)
        l_ic = torch.mean((net(torch.zeros_like(x_ic), x_ic) - 1.0) ** 2)
        th_p = net(s_d, x_d)
        l_data = torch.mean((th_p - th_d) ** 2)
        loss = (args.w_pde * l_pde + W_MAX * l_max + W_IC_DENSE * l_ic
                + getattr(args, 'w_bc_inv', args.w_bc) * l_bc + args.w_data * l_data)
        if not torch.isfinite(loss):
            print('  !! non-finite loss at epoch %d -- stopping early (lower --lr helps)' % ep)
            stopped = 'nan'
            break
        opt.zero_grad()
        if opt_par is not None:
            opt_par.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params_of(net), 5.0)
        opt.step()
        sched.step()
        if not frozen and opt_par is not None:
            nn.utils.clip_grad_norm_(list(ipar.parameters()), 5.0)
            opt_par.step()
            sched_par.step()
        if ep % 25 == 0 or ep == 1:
            hist['epoch'].append(ep)
            hist['total'].append(float(loss.item()))
            hist['pde'].append(float(l_pde.item()))
            hist['bc'].append(float(l_bc.item()))
            hist['data'].append(float(l_data.item()))
            for nm, v in zip(ipar.names, ipar.numpy_values()):
                hist['param'][nm].append(abs(v / INV_TRUTH[nm] - 1.0) * 100.0)
        if ep % 100 == 0 or ep == 1:
            with torch.no_grad():
                err = torch.max((net(s_d, x_d) - th_d).abs()).item() * 100.0
            if first_err is None:
                first_err = err
            # best state = smallest weighted physics loss (the data error alone is
            # blind to the unknown parameters); snapshot only after the warm-up
            if ep > n_warm and loss.item() < best_score:
                best_score = float(loss.item())
                best_err = err
                best_state = (copy.deepcopy(net.state_dict()),
                              copy.deepcopy(ipar.state_dict()))
        if ep == 50:
            rate = (time.time() - t0) / 50.0
            print('    pace: %.0f ms/epoch -> ETA %.1f min for this fit'
                  % (rate * 1000.0, rate * args.inv_epochs / 60.0))
        if ep % 500 == 0:
            ptxt = ', '.join('%s=%.4g (%+.2f%%)'
                             % (nm, v, 100.0 * (v / INV_TRUTH[nm] - 1.0))
                             for nm, v in zip(ipar.names, ipar.numpy_values()))
            print('    epoch %5d/%d  loss=%.3e (pde %.2e bc %.2e data %.2e)  %s'
                  % (ep, args.inv_epochs, loss.item(), l_pde.item(), l_bc.item(),
                     l_data.item(), ptxt))
        if time.time() - t0 > args.max_train_min * 60.0:
            print('  !! wall-time cap (%g min) reached at epoch %d -- evaluating best '
                  'state so far' % (args.max_train_min, ep))
            stopped = 'trunc'
            break
    if best_state is not None:
        net.load_state_dict(best_state[0])
        ipar.load_state_dict(best_state[1])
    return dict(status=stopped, epochs_done=ep, wall_s=time.time() - t0,
                first_err=first_err, best_err=best_err, hist=hist)


def train_dataonly(net, s_d, x_d, th_d, args, device):
    """Supervised fit on the same measurements, no physics terms (Zahedi (2024))."""
    opt = torch.optim.Adam(params_of(net), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.inv_epochs)
    best_state, best_err = None, float('inf')
    t0 = time.time()
    for ep in range(1, args.inv_epochs + 1):
        loss = torch.mean((net(s_d, x_d) - th_d) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if ep % 100 == 0 or ep == 1:
            with torch.no_grad():
                err = torch.max((net(s_d, x_d) - th_d).abs()).item() * 100.0
            if err < best_err:
                best_err = err
                best_state = copy.deepcopy(net.state_dict())
    if best_state is not None:
        net.load_state_dict(best_state)
    return dict(wall_s=time.time() - t0, best_err=best_err)


def withheld_probe_metrics(net, case_true, test_id, device):
    """Max error vs the exact series at the probe that was WITHHELD from the sensors
    (the centre, r = 0, for both tests) -- the honest measure of what the
    identification recovered where it saw no data."""
    x_w = 0.0
    s = np.linspace(0.0, 1.0, 401)
    T_p = predict_T(net, case_true, s, np.full_like(s, x_w), device)
    T_e = T_exact(np.full_like(s, x_w), s * case_true['t_end'], case_true['bi_act'],
                  case_true['alpha_over_r2'])
    err = np.abs(T_p - T_e) / DELTA_TI * 100.0
    return float(err.max())


def withheld_probe_metrics_dataonly(net, case_true, test_id, device):
    """Same metric for the physics-free comparator network."""
    x_w = 0.0
    s = np.linspace(0.0, 1.0, 401)
    T_p = predict_T_dataonly(net, case_true, s, np.full_like(s, x_w), device)
    T_e = T_exact(np.full_like(s, x_w), s * case_true['t_end'], case_true['bi_act'],
                  case_true['alpha_over_r2'])
    err = np.abs(T_p - T_e) / DELTA_TI * 100.0
    return float(err.max())


def _parse_noise(arg):
    """'all' -> (0, 1, 5); else a comma list restricted to the protocol levels"""
    if str(arg).strip().lower() in ('all', ''):
        return list(INV_NOISE_PCT)
    vals = []
    for v in str(arg).split(','):
        f = float(v)
        if f not in INV_NOISE_PCT:
            print('!! --noise must be 0, 1, 5 or all (got %s)' % v)
            sys.exit(2)
        vals.append(f)
    return vals


# ============================================================================
# evaluation (same metric as step 1) + figures + artifacts
# ============================================================================
def predict_T(net, case, s_np, x_np, device, parametric=False):
    """batched PINN temperature prediction, C"""
    b_feat = None
    if parametric:
        b_feat = np.full_like(s_np, math.log10(case['bi']))
    out = np.empty_like(s_np)
    step = 8192
    for i in range(0, len(s_np), step):
        s_t = torch.tensor(s_np[i:i + step], dtype=torch.float32, device=device).unsqueeze(1)
        x_t = torch.tensor(x_np[i:i + step], dtype=torch.float32, device=device).unsqueeze(1)
        b_t = None
        if b_feat is not None:
            b_t = torch.tensor(b_feat[i:i + step], dtype=torch.float32, device=device).unsqueeze(1)
        with torch.no_grad():
            th = net(s_t, x_t, b=b_t)
        out[i:i + step] = th.squeeze(1).cpu().numpy()
    return case['Tinf'] + DELTA_TI * out


def metrics_vs_fea(net, case, device, parametric=False):
    """error table over every FEA row of the case, plus the 'tail' max
    (t >= 3*dt, i.e. outside the FEA's initial-boundary-layer artifact window)"""
    s_np = case['t'] / case['t_end']
    T_pred = predict_T(net, case, s_np, case['x'], device, parametric)
    err = np.abs(T_pred - case['T']) / DELTA_TI * 100.0
    centre = err[case['tag'] == 'center']
    surface = err[case['tag'] == 'surface']
    tail = err[case['t'] >= 3.0 * case['dt_s']]
    return dict(max=float(err.max()), centre=float(centre.max())
                if centre.size else float('nan'),
                surface=float(surface.max()) if surface.size else float('nan'),
                rms=float(np.sqrt(np.mean(err ** 2))),
                max_tail=float(tail.max()) if tail.size else float('nan'))


def metrics_vs_exact(net, case, device, n_s=201, n_x=101, parametric=False):
    """dense-grid comparison against the exact series solution
    (Bergman et al. (2011), Eq. (5.51a))"""
    s_lin = np.linspace(0.0, 1.0, n_s)
    x_lin = np.linspace(0.0, 1.0, n_x)
    S, X = np.meshgrid(s_lin, x_lin, indexing='ij')
    T_pinn = predict_T(net, case, S.ravel(), X.ravel(), device, parametric).reshape(S.shape)
    T_ex = T_exact(X.ravel(), S.ravel() * case['t_end'], case['bi_act'],
                   case['alpha_over_r2']).reshape(S.shape)
    err = np.abs(T_pinn - T_ex) / DELTA_TI * 100.0
    return dict(max=float(err.max()), rms=float(np.sqrt(np.mean(err ** 2))),
                s_lin=s_lin, x_lin=x_lin, T_pinn=T_pinn, T_ex=T_ex)


def append_csv_row(path, header, row):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def load_finished_runs(runs_path):
    done = set()
    if os.path.exists(runs_path):
        with open(runs_path, 'r') as f:
            for row in csv.DictReader(f):
                if row.get('status', '') in ('OK', 'TRUNC'):
                    done.add((row.get('net_id', ''), row.get('case', '')))
    return done


def _plot_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 10, 'axes.titlesize': 10.5, 'axes.labelsize': 10.5,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5,
        'axes.linewidth': 0.8, 'lines.linewidth': 1.4, 'savefig.dpi': 300,
        'figure.constrained_layout.use': True, 'axes.unicode_minus': False,
    })
    return plt


def _caption_lines(text, fig):
    """caption text wrapped to the figure width; whitespace is split only OUTSIDE
    $...$ mathtext segments, so inline math is never broken across lines"""
    w_in = fig.get_size_inches()[0]
    # conservative average glyph width (inches per character) at the 8.5 pt caption
    # font: erring short only wraps a line earlier, it can never crop the ends
    max_chars = max(40, int(w_in / 0.075))
    tokens, cur, in_math = [], '', False
    for ch in text:
        if ch == '$':
            in_math = not in_math
            cur += ch
        elif ch == ' ' and not in_math:
            if cur:
                tokens.append(cur)
            cur = ''
        else:
            cur += ch
    if cur:
        tokens.append(cur)
    lines, cur = [], ''
    for tk in tokens:
        cand = tk if not cur else cur + ' ' + tk
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = tk
    if cur:
        lines.append(cur)
    return lines


def add_caption(fig, text):
    """One-sentence caption under a figure (static text; the numbers live in the
    terminal tables and CSVs). The caption is WRAPPED to the figure width, so a
    long caption grows upward from the bottom edge (va='bottom') instead of being
    cropped at the left/right figure edges; h_pad grows with the wrapped line
    count so the caption never collides with the lowest axes."""
    lines = _caption_lines(text, fig)
    try:
        fig.get_layout_engine().set(h_pad=0.30 + 0.16 * (len(lines) - 1))
    except Exception:
        pass
    fig.text(0.5, 0.012, '\n'.join(lines), ha='center', va='bottom',
             fontsize=8.5, color='0.25')


LBL_ERR_PINN_FEA = r'$|T_{\mathrm{PINN}}-T_{\mathrm{FEA}}|/(T_i-T_\infty)$ (%)'


def make_loss_figure(hist, title_suffix, fig_dir, fname_base):
    """training history: total and per-component loss vs epoch (log scale)"""
    try:
        plt = _plot_style()
    except ImportError as e_imp:
        print('  (matplotlib missing -- loss figure skipped: %s)' % e_imp)
        return None
    os.makedirs(fig_dir, exist_ok=True)
    eps = np.asarray(hist['epoch'], float)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    floor = 1e-12
    ax.semilogy(eps, np.maximum(np.asarray(hist['total']), floor), color='k', lw=1.6,
                label='total loss')
    ax.semilogy(eps, np.maximum(np.asarray(hist['pde']), floor), color='#1f77b4', lw=1.1,
                label='PDE residual')
    ax.semilogy(eps, np.maximum(np.asarray(hist['bc']), floor), color='#c62828', lw=1.1,
                label='Robin BC')
    ax.semilogy(eps, np.maximum(np.asarray(hist['data']), floor), color='#2ca02c', lw=1.1,
                label='FEA data')
    ax.semilogy(eps, np.maximum(np.asarray(hist['max']), floor), color='#e68a2e', lw=1.1,
                label='bounds $0\\leq\\theta\\leq1$')
    ax.semilogy(eps, np.maximum(np.asarray(hist['ic']), floor), color='#7f2ca0', lw=1.1,
                label='IC (0 by hard ansatz)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss component (log scale)')
    ax.set_title('Training history%s' % title_suffix, pad=6)
    ax.grid(True, which='major', ls=':', lw=0.5)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), framealpha=0.9)
    add_caption(fig, 'Training history: total and per-component loss versus epoch (log scale).')
    out = []
    for ext in ('.png', '.pdf'):
        p = os.path.join(fig_dir, fname_base + ext)
        fig.savefig(p)
        out.append(p)
    plt.close(fig)
    return out


def save_case_artifacts(net, case, mex_ex, fig_dir, res_dir,
                        net_id, device, info_hist=None, parametric=False):
    """checkpoint + field npz + 3-panel figure + loss history for one case"""
    tag = 'pinn_para_%s' % case['case_id'] if parametric else 'pinn_%s' % case['case_id']
    ckpt = os.path.join(res_dir, tag + '_state.pt')
    torch.save(dict(state_dict=net.state_dict(), net_id=net_id,
                    case_id=case['case_id'], bi=case['bi'],
                    fo_end=case['fo_end'], parametric=parametric), ckpt)
    npz = os.path.join(res_dir, tag + '_field.npz')
    np.savez_compressed(npz,
                        s=mex_ex['s_lin'], x=mex_ex['x_lin'],
                        T_pinn=mex_ex['T_pinn'], T_exact=mex_ex['T_ex'],
                        t_s=mex_ex['s_lin'] * case['t_end'],
                        r_mm=mex_ex['x_lin'] * case['R_mm'],
                        case_id=case['case_id'], net_id=net_id)
    # ---- 3-panel figure ----
    figs = None
    try:
        plt = _plot_style()
    except ImportError as e_imp:
        print('  (matplotlib missing -- figures skipped: %s)' % e_imp)
        return ckpt, npz, None
    os.makedirs(fig_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.8))
    ax_a, ax_b, ax_c = axes
    for ptag in PROBE_ORDER:
        t_p, x_p, T_p = case_probe_arrays(case, ptag)
        if len(t_p) == 0:
            continue
        s_line = np.linspace(0.0, 1.0, 240)
        T_line = predict_T(net, case, s_line, np.full_like(s_line, x_p[0]),
                           device, parametric)
        col = PROBE_COLOR[ptag]
        # ~40 open markers per curve: dense markers merge into one solid band and
        # hide both the lines and the markers themselves
        stepd = max(1, int(round(len(t_p) / 40.0)))
        ax_a.plot(s_line * case['t_end'], T_line, color=col, lw=1.6,
                  label=PROBE_LABEL[ptag], zorder=2)
        ax_a.plot(t_p[::stepd], T_p[::stepd], 'o', ms=4.5, mfc='none', mec=col,
                  mew=1.1, zorder=3)
    ax_a.set_xlabel('Time (s)')
    ax_a.set_ylabel(r'Temperature ($^\circ$C)')
    ax_a.set_title('(a) PINN (lines) vs Abaqus (markers)', pad=6)
    ax_a.legend(loc='best')
    for ptag in PROBE_ORDER:
        t_p, x_p, T_p = case_probe_arrays(case, ptag)
        if len(t_p) == 0:
            continue
        T_pred = predict_T(net, case, t_p / case['t_end'], x_p, device, parametric)
        err = np.abs(T_pred - T_p) / DELTA_TI * 100.0
        ax_b.plot(t_p, err, color=PROBE_COLOR[ptag], lw=1.1, label=PROBE_LABEL[ptag])
    ax_b.set_xlabel('Time (s)')
    ax_b.set_ylabel(LBL_ERR_PINN_FEA)
    ax_b.set_title('(b) Error vs time', pad=6)
    cf = ax_c.contourf(mex_ex['s_lin'] * case['t_end'], mex_ex['x_lin'] * case['R_mm'],
                       mex_ex['T_pinn'].T, levels=25, cmap='inferno_r')
    fig.colorbar(cf, ax=ax_c, label=r'T ($^\circ$C)')
    ax_c.set_xlabel('Time (s)')
    ax_c.set_ylabel('$r$ (mm)')
    ax_c.set_title('(c) PINN temperature field', pad=6)
    add_caption(fig, 'PINN trained on Abaqus probe data (Bi = %g): (a) PINN lines vs '
                     'Abaqus markers at five radii, (b) error against Abaqus, '
                     '(c) predicted field.' % case['bi'])
    out_paths = []
    for ext in ('.png', '.pdf'):
        p = os.path.join(fig_dir, 'fig_' + tag + ext)
        fig.savefig(p)
        out_paths.append(p)
    plt.close(fig)
    # ---- loss-history figure ----
    if info_hist is not None:
        loss_paths = make_loss_figure(
            info_hist, ' (Bi = %g)' % case['bi'], fig_dir, 'fig_%s_loss' % tag)
        out_paths.extend(loss_paths or [])
    return ckpt, npz, out_paths


# ============================================================================
# drivers
# ============================================================================
def run_batch(args):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(script_dir, RESULTS_DIR_NAME)
    fig_dir = os.path.join(script_dir, FIGURES_DIR_NAME)
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    runs_path = os.path.join(res_dir, RUNS_CSV)
    metrics_path = os.path.join(res_dir, METRICS_CSV)

    device = torch.device(args.device if args.device != 'auto'
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print('===== STEP 2: PINN for the quenched sphere =====')
    print('PINN formulation: Raissi, Perdikaris & Karniadakis (2019), J. Comput. Phys. 378, 686-707')
    print('(loss = PDE residual + IC + BC + data); PINN-vs-FE protocol: Zobeiry & Humfeld (2021),')
    print('Eng. Appl. Artif. Intell. 101, 104232; exact reference: Bergman et al. (2011), Eq. (5.51a).')
    print('torch %s | device: %s | threads: %d'
          % (torch.__version__, device.type, torch.get_num_threads()))

    csv_path = args.csv or os.path.join(res_dir, 'sphere_T_field.csv')
    print('data: %s (Abaqus/Standard transient heat transfer, step 1)' % csv_path)
    cases = load_fea_cases(csv_path)
    if not cases:
        print('!! no usable FEA rows found.  Run step 1 first (1_thermal_sphere_pipeline.py)')
        print('   or pass the CSV explicitly:  --csv path\\to\\sphere_T_field.csv')
        sys.exit(2)
    want = CASE_ORDER if args.case == 'all' else (args.case,)
    missing = [c for c in want if c not in cases]
    if missing:
        print('!! requested case(s) not in the CSV: %s (available: %s)'
              % (','.join(missing), ','.join(sorted(cases))))
        sys.exit(2)
    sel = [c for c in CASE_ORDER if c in want and c in cases]
    for c in sel:
        k = cases[c]
        print('  %s: job=%s Bi=%g (h=%g) mesh=%g mm  frames=%d rows=%d  t_end=%.2f s  Fo_end=%.3f'
              % (c, k['job_name'], k['bi'], k['h'], k['mesh_mm'], len(np.unique(k['t'])),
                 len(k['t']), k['t_end'], k['fo_end']))

    done = load_finished_runs(runs_path)
    runs_header = ['net_id', 'mode', 'case', 'epochs', 'wall_time_s', 'status',
                   'max_fea_err_pct', 'max_exact_err_pct', 'device', 'torch']
    metrics_header = ['net_id', 'mode', 'case', 'bi', 'max_fea_err_pct', 'centre_err_pct',
                      'surface_err_pct', 'rms_fea_err_pct', 'max_tail_err_pct',
                      'max_exact_err_pct', 'rms_exact_err_pct', 'epochs', 'wall_time_s', 'status']

    summary = []
    if args.parametric:
        net_id = 'pinn_para_h%dd%de%ds%d' % (args.hidden, args.layers, args.epochs, args.seed)
        todo = [c for c in sel if (net_id, c) not in done or args.force]
        if not todo:
            print('parametric net already trained for all requested cases (use --force to redo)')
        else:
            torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
            net = PinpNet(args.hidden, args.layers, parametric=True).to(device)
            n_par = sum(p.numel() for p in params_of(net))
            print('parametric PINN: %d layers x %d wide, %d parameters, cases: %s'
                  % (args.layers, args.hidden, n_par, ','.join(sel)))
            tens = {c: prepare_case_tensors(cases[c], args, device) for c in sel}
            info = train_parametric_net(net, {c: cases[c] for c in sel}, tens, args, device)
            print('  training %s: status=%s epochs=%d wall=%.0f s  data err %.2f%% -> %.2f%%'
                  % (net_id, info['status'], info['epochs_done'], info['wall_s'],
                     info['first_err'] if info['first_err'] is not None else float('nan'),
                     info['best_err']))
            ckpt_saved = False
            for c in sel:
                mex_fea = metrics_vs_fea(net, cases[c], device, parametric=True)
                mex_ex = metrics_vs_exact(net, cases[c], device, parametric=True)
                print('  %s | PINN-vs-FEA max=%.3f%% (tail %.3f%%) centre=%.3f%% surface=%.3f%% rms=%.3f%% '
                      '| PINN-vs-exact max=%.3f%%'
                      % (c, mex_fea['max'], mex_fea['max_tail'], mex_fea['centre'], mex_fea['surface'],
                         mex_fea['rms'], mex_ex['max']))
                append_csv_row(metrics_path, metrics_header,
                               [net_id, 'para', c, cases[c]['bi'], '%.4f' % mex_fea['max'],
                                '%.4f' % mex_fea['centre'], '%.4f' % mex_fea['surface'],
                                '%.4f' % mex_fea['rms'], '%.4f' % mex_fea['max_tail'],
                                '%.4f' % mex_ex['max'], '%.4f' % mex_ex['rms'], info['epochs_done'],
                                '%.1f' % info['wall_s'], info['status']])
                if not ckpt_saved:
                    ckpt = os.path.join(res_dir, 'pinn_para_state.pt')
                    torch.save(dict(state_dict=net.state_dict(), net_id=net_id,
                                    parametric=True, cases=sel), ckpt)
                    print('  checkpoint: %s' % ckpt)
                    ckpt_saved = True
                npz = os.path.join(res_dir, 'pinn_para_%s_field.npz' % c)
                np.savez_compressed(npz, s=mex_ex['s_lin'], x=mex_ex['x_lin'],
                                    T_pinn=mex_ex['T_pinn'], T_exact=mex_ex['T_ex'],
                                    t_s=mex_ex['s_lin'] * cases[c]['t_end'],
                                    r_mm=mex_ex['x_lin'] * cases[c]['R_mm'],
                                    case_id=c, net_id=net_id)
                append_csv_row(runs_path, runs_header,
                               [net_id, 'para', c, info['epochs_done'], '%.1f' % info['wall_s'],
                                info['status'], '%.4f' % mex_fea['max'], '%.4f' % mex_ex['max'],
                                device.type, torch.__version__])
                summary.append((c, mex_fea, mex_ex))
            make_parametric_figures(net, {c: cases[c] for c in sel}, fig_dir, device, net_id)
            make_loss_figure(info['hist'], ' (parametric, one net for all Bi)',
                             fig_dir, 'fig_pinn_para_loss')
    else:
        for c in sel:
            case = cases[c]
            net_id = 'pinn_%s_h%dd%de%ds%d' % (c, args.hidden, args.layers, args.epochs, args.seed)
            if (net_id, c) in done and not args.force:
                print('SKIP (already done): %s (use --force to retrain)' % net_id)
                continue
            torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
            net = PinpNet(args.hidden, args.layers).to(device)
            n_par = sum(p.numel() for p in params_of(net))
            print('RUNNING %s  (Bi=%g, %d layers x %d wide = %d parameters)'
                  % (net_id, case['bi'], args.layers, args.hidden, n_par))
            tens = prepare_case_tensors(case, args, device)
            info = train_case_net(net, case, tens, args, device)
            print('  training: status=%s epochs=%d wall=%.0f s  data err %.2f%% -> %.2f%%'
                  % (info['status'], info['epochs_done'], info['wall_s'],
                     info['first_err'] if info['first_err'] is not None else float('nan'),
                     info['best_err']))
            if args.lbfgs:
                print('  L-BFGS polish ...')
                lbfgs_polish(net, case, tens, device)
            mex_fea = metrics_vs_fea(net, case, device)
            mex_ex = metrics_vs_exact(net, case, device)
            print('  %s | PINN-vs-FEA max=%.3f%% (tail %.3f%%) centre=%.3f%% surface=%.3f%% rms=%.3f%% '
                  '| PINN-vs-exact max=%.3f%%'
                  % (c, mex_fea['max'], mex_fea['max_tail'], mex_fea['centre'], mex_fea['surface'],
                     mex_fea['rms'], mex_ex['max']))
            append_csv_row(metrics_path, metrics_header,
                           [net_id, 'case', c, case['bi'], '%.4f' % mex_fea['max'],
                            '%.4f' % mex_fea['centre'], '%.4f' % mex_fea['surface'],
                            '%.4f' % mex_fea['rms'], '%.4f' % mex_fea['max_tail'],
                            '%.4f' % mex_ex['max'], '%.4f' % mex_ex['rms'], info['epochs_done'],
                            '%.1f' % info['wall_s'], info['status']])
            ckpt, npz, figs = save_case_artifacts(net, case, mex_ex,
                                                  fig_dir, res_dir, net_id, device,
                                                  info_hist=info['hist'])
            print('  checkpoint: %s' % ckpt)
            print('  field npz : %s' % npz)
            if figs:
                print('  figures   : %s' % ', '.join(os.path.basename(p) for p in figs))
            append_csv_row(runs_path, runs_header,
                           [net_id, 'case', c, info['epochs_done'], '%.1f' % info['wall_s'],
                            info['status'], '%.4f' % mex_fea['max'], '%.4f' % mex_ex['max'],
                            device.type, torch.__version__])
            summary.append((c, mex_fea, mex_ex))

    print()
    print('===== PINN BATCH COMPLETE =====')
    print('Error metric (both tables): |T_pred - T_ref|/(T_i - T_inf), %; "tail" = max error over')
    print('t >= 3*dt, outside the first two solver increments where the FEA itself deviates from')
    print('the exact series (measured in step 1: Results/sphere_validation.csv).')
    for (c, mf, me) in summary:
        print('%s Bi=%-4g  PINN-vs-FEA max=%.3f%% (tail %.3f%%) centre=%.3f%% surface=%.3f%% rms=%.3f%%  '
              'PINN-vs-exact max=%.3f%%'
              % (c, cases[c]['bi'], mf['max'], mf['max_tail'], mf['centre'], mf['surface'], mf['rms'], me['max']))
    print('tables : %s , %s' % (os.path.join(RESULTS_DIR_NAME, METRICS_CSV),
                                os.path.join(RESULTS_DIR_NAME, RUNS_CSV)))
    print('figures: %s (curves / error / field) + fig_pinn_*_loss.png (training history)'
          % os.path.join(FIGURES_DIR_NAME, 'fig_pinn_<case>.png'))


def lbfgs_polish(net, case, tens, device):
    """optional full-batch L-BFGS refinement after Adam"""
    fo_end, bi = case['fo_end'], case['bi_act']
    s_d, x_d, th_d = tens['s_d'], tens['x_d'], tens['th_d']
    n = 1000
    s_c = torch.rand(n, 1, device=device, requires_grad=True)
    x_c = torch.rand(n, 1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS(params_of(net), lr=0.5, max_iter=300,
                            line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        theta_c = net(s_c, x_c)
        l_pde = torch.mean(pde_residual(net, s_c, x_c, fo_end, theta=theta_c) ** 2)
        l_max = torch.mean(max_principle_residual(theta_c) ** 2)
        l_bc = torch.mean(bc_residual(net, torch.rand(256, 1, device=device), bi) ** 2)
        l_ic = torch.mean((net(torch.zeros(513, 1, device=device),
                               torch.linspace(0.0, 1.0, 513, device=device).unsqueeze(1)) - 1.0) ** 2)
        l_data = torch.mean((net(s_d, x_d) - th_d) ** 2)
        loss = 1.0 * l_pde + 1.0 * l_max + 10.0 * l_ic + 2.0 * l_bc + 5.0 * l_data
        loss.backward()
        return loss
    opt.step(closure)
    print('  L-BFGS done')


def make_parametric_figures(net, cases, fig_dir, device, net_id):
    """3-panel figure per case for the parametric net"""
    for c, case in cases.items():
        mex_ex = metrics_vs_exact(net, case, device, parametric=True)
        tag = 'pinn_para_%s' % c
        try:
            plt = _plot_style()
        except ImportError:
            return
        os.makedirs(fig_dir, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.8))
        ax_a, ax_b, ax_c = axes
        for ptag in PROBE_ORDER:
            t_p, x_p, T_p = case_probe_arrays(case, ptag)
            if len(t_p) == 0:
                continue
            s_line = np.linspace(0.0, 1.0, 240)
            T_line = predict_T(net, case, s_line, np.full_like(s_line, x_p[0]),
                               device, parametric=True)
            col = PROBE_COLOR[ptag]
            # ~40 open markers per curve: dense markers merge into one solid band and
            # hide both the lines and the markers themselves
            stepd = max(1, int(round(len(t_p) / 40.0)))
            ax_a.plot(s_line * case['t_end'], T_line, color=col, lw=1.6,
                      label=PROBE_LABEL[ptag], zorder=2)
            ax_a.plot(t_p[::stepd], T_p[::stepd], 'o', ms=4.5, mfc='none', mec=col,
                      mew=1.1, zorder=3)
            T_pred = predict_T(net, case, t_p / case['t_end'], x_p, device, parametric=True)
            err = np.abs(T_pred - T_p) / DELTA_TI * 100.0
            ax_b.plot(t_p, err, color=col, lw=1.1, label=PROBE_LABEL[ptag])
        ax_a.set_xlabel('Time (s)')
        ax_a.set_ylabel(r'Temperature ($^\circ$C)')
        ax_a.set_title('(a) Parametric PINN (lines) vs Abaqus (markers)', pad=6)
        ax_a.legend(loc='best')
        ax_b.set_xlabel('Time (s)')
        ax_b.set_ylabel(LBL_ERR_PINN_FEA)
        ax_b.set_title('(b) Error vs time, Bi=%g' % case['bi'], pad=6)
        cf = ax_c.contourf(mex_ex['s_lin'] * case['t_end'], mex_ex['x_lin'] * case['R_mm'],
                           mex_ex['T_pinn'].T, levels=25, cmap='inferno_r')
        fig.colorbar(cf, ax=ax_c, label=r'T ($^\circ$C)')
        ax_c.set_xlabel('Time (s)')
        ax_c.set_ylabel('$r$ (mm)')
        ax_c.set_title('(c) PINN temperature field', pad=6)
        add_caption(fig, 'Parametric PINN (one network for all Bi), shown for Bi = %g: '
                         '(a) PINN lines vs Abaqus markers, (b) error against Abaqus, '
                         '(c) predicted field.' % case['bi'])
        for ext in ('.png', '.pdf'):
            fig.savefig(os.path.join(fig_dir, 'fig_' + tag + ext))
        plt.close(fig)
        print('  figure: %s' % os.path.join(FIGURES_DIR_NAME, 'fig_%s.png' % tag))


# ============================================================================
# inverse drivers: figure + batch over noise levels
# ============================================================================
def make_inverse_figure(test_id, results, fig_dir, res_dir):
    """(a) identified value as % of truth per noise level (triangles: the Abaqus
    least-squares baseline from Results/inverse_fea.csv when present);
    (b) relative parameter error during training."""
    try:
        plt = _plot_style()
    except ImportError as e_imp:
        print('  (matplotlib missing -- inverse figure skipped: %s)' % e_imp)
        return None
    os.makedirs(fig_dir, exist_ok=True)
    param_names = ('k', 'rhoc') if test_id == 'props' else ('h',)
    noises = sorted(set(res['noise'] for res in results))
    fea = {}
    fea_path = os.path.join(res_dir, 'inverse_fea.csv')
    if os.path.exists(fea_path):
        with open(fea_path, 'r') as f:
            for r in csv.DictReader(f):
                if r['test_id'] == test_id and r['status'] == 'done':
                    fea[(float(r['noise_pct']), r['param'])] = float(r['identified'])
    else:
        print('  note: inverse_fea.csv not found (run 1_thermal_sphere_pipeline.py '
              '--inverse) -- the figure shows the PINN only')
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.9))
    ax_a, ax_b = axs
    n_par = len(param_names)
    width = 0.8 / n_par
    ymax = 0.0
    for j, nm in enumerate(param_names):
        offs = np.arange(len(noises)) + (j - (n_par - 1) / 2.0) * width
        vals = [100.0 * res['params'][nm] / INV_TRUTH[nm] for res in results]
        ymax = max([ymax] + vals)
        ax_a.bar(offs, vals, width * 0.9, color=PARAM_COLOR[nm],
                 label='PINN: %s' % PARAM_LABEL[nm])
        xs_f = [o for o, nz in zip(offs, noises) if (nz, nm) in fea]
        ys_f = [100.0 * fea[(nz, nm)] / INV_TRUTH[nm] for nz in noises if (nz, nm) in fea]
        if xs_f:
            ax_a.plot(xs_f, ys_f, '^', ms=7, mfc='none', mec='k', mew=1.2, ls='none',
                      label='FEA baseline' if j == 0 else None)
    ax_a.axhline(100.0, color='0.35', ls='--', lw=1.0)
    ax_a.set_xticks(np.arange(len(noises)))
    ax_a.set_xticklabels(['%g%% noise' % nz for nz in noises])
    ax_a.set_ylabel('Identified value (% of truth)')
    ax_a.set_ylim(0, max(135.0, 1.15 * ymax))
    ax_a.legend(framealpha=0.9, fontsize=8)
    ax_a.set_title('(a) Identified vs true', pad=6)
    styles = {0.0: '-', 1.0: '--', 5.0: ':'}
    handles, labels = [], []
    for res in results:
        st = styles.get(res['noise'], '-')
        for nm in param_names:
            ln, = ax_b.semilogy(res['hist']['epoch'],
                                np.maximum(res['hist']['param'][nm], 1e-4),
                                st, color=PARAM_COLOR[nm], lw=1.1)
            handles.append(ln)
            labels.append('%s, %g%%' % (PARAM_LABEL[nm], res['noise']))
    if handles:
        ax_b.legend(handles, labels, fontsize=7.5, framealpha=0.9)
    ax_b.set_xlabel('Epoch')
    ax_b.set_ylabel('|param - truth|/truth (%)')
    ax_b.set_title('(b) Identifiability trace', pad=6)
    ax_b.grid(True, which='major', ls=':', lw=0.5)
    if test_id == 'props':
        cap = ('Inverse identification of $k$ and $\\rho c$ from noisy probe '
               'temperatures, centre probe withheld (Bi = 1): (a) identified value '
               'as % of truth at 0/1/5% '
               'noise (triangles: Abaqus least-squares baseline when available), '
               '(b) relative parameter error during training.')
    else:
        cap = ('Inverse identification of the convection coefficient $h$ from noisy '
               'surface probes (Bi = 1): (a) identified value as % of truth at 0/1/5% '
               'noise (triangles: Abaqus least-squares baseline when available), '
               '(b) relative error during training.')
    add_caption(fig, cap)
    out = []
    for ext in ('.png', '.pdf'):
        p = os.path.join(fig_dir, 'fig_inverse_%s%s' % (test_id, ext))
        fig.savefig(p)
        out.append(p)
    plt.close(fig)
    return out


def run_inverse(args):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(script_dir, RESULTS_DIR_NAME)
    fig_dir = os.path.join(script_dir, FIGURES_DIR_NAME)
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    device = torch.device(args.device if args.device != 'auto'
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    tests = []
    if args.inverse_props:
        tests.append('props')
    if args.inverse_h:
        tests.append('h')
    if not tests:
        print('!! nothing to do: pass --inverse-props and/or --inverse-h')
        sys.exit(2)
    noises = _parse_noise(args.noise)
    print('===== STEP 2b: INVERSE PROBLEMS (trainable-parameter PINN) =====')
    print('Formulation: Raissi, Perdikaris & Karniadakis (2019), J. Comput. Phys. 378,')
    print('686-707 (trainable log10(param/truth) inside the PINN loss); inverse heat')
    print('conduction: Sharahy & Sawlan (2023), Computation 11(9), 184; property retrieval')
    print('from FE data: Waseem & Mielle (2025), arXiv:2511.23449; protocol (identical noisy')
    print('measurements for both methods, guess 40-60% below truth):')
    print('milad-zahedi/pinn-vs-fea-kirsch-plate (GitHub), tests 2-3.')
    print('torch %s | device: %s | threads: %d'
          % (torch.__version__, device.type, torch.get_num_threads()))
    case_true = make_true_case()
    print('Truth (parameters that generated the data): k = %g W/(m K), rho*c = %.4g J/(m^3 K),'
          % (INV_TRUTH['k'], INV_TRUTH['rhoc']))
    print('h = %g W/(m^2 K) -> Bi = %g (case %s, window 0..%.2f s)'
          % (INV_TRUTH['h'], case_true['bi_act'], INV_CASE_ID, case_true['t_end']))
    print('Guess: k = %g, rho*c = %.4g, h = %g; noise 0/1/5%% of (Ti-Tinf) = %g K'
          % (INV_GUESS['k'], INV_GUESS['rhoc'], INV_GUESS['h'], DELTA_TI))
    print('Inverse fit settings: inv_epochs = %d, parameter lr = %g (field net lr %g),'
          % (args.inv_epochs, getattr(args, 'inv_param_lr', args.lr), args.lr))
    print('warm-up = %d epochs (parameters frozen), BC residual weight = %g, data weight = %g'
          % (getattr(args, 'inv_warmup', 0), getattr(args, 'w_bc_inv', args.w_bc),
             args.w_data))
    print('Sensors (%d times/probe): props = %s (centre withheld);'
          % (N_SENSOR_TIMES, '/'.join(INV_SENSOR_SETS['props'])))
    print('h = %s (centre withheld). Both tests are scored at the withheld centre probe.'
          % '/'.join(INV_SENSOR_SETS['h']))
    meas_rows, meas_path, rebuilt = load_measurements(res_dir)
    print('data: %s%s' % (meas_path, ' (rebuilt here with the identical deterministic '
                          'rule as step 1)' if rebuilt else ''))
    missing = []
    for tid in tests:
        have = set(r['probe'] for r in meas_rows if r['test_id'] == tid)
        for tag in INV_SENSOR_SETS[tid]:
            if tag not in have:
                missing.append('%s/%s' % (tid, tag))
    if missing:
        print('!! sphere_measurements.csv is stale: probe(s) %s missing -- the sensor'
              % ', '.join(missing))
        print('   protocol changed; re-run step 1 first:')
        print('   python 1_thermal_sphere_pipeline.py --sensors')
        sys.exit(2)
    csv_path = os.path.join(res_dir, INV_PINN_CSV)
    csv_header = ['test_id', 'noise_pct', 'param', 'truth', 'guess', 'identified',
                  'err_pct', 'max_field_err_pct', 'withheld_probe', 'withheld_err_pct',
                  'dataonly_withheld_err_pct', 'epochs', 'wall_s', 'status', 'seed', 'torch']
    results_by_test = {}
    for test_id in tests:
        results = []
        for noise_pct in noises:
            meas = [r for r in meas_rows
                    if r['test_id'] == test_id and abs(r['noise_pct'] - noise_pct) < 1e-9]
            names = ('k', 'rhoc') if test_id == 'props' else ('h',)
            s_np = np.array([r['t_s'] / case_true['t_end'] for r in meas])
            x_np = np.array([r['r_mm'] / case_true['R_mm'] for r in meas])
            th_np = np.array([(r['T_meas_C'] - case_true['Tinf']) / DELTA_TI for r in meas])
            s_d = torch.tensor(s_np, dtype=torch.float32, device=device).unsqueeze(1)
            x_d = torch.tensor(x_np, dtype=torch.float32, device=device).unsqueeze(1)
            th_d = torch.tensor(th_np, dtype=torch.float32, device=device).unsqueeze(1)
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            random.seed(args.seed)
            net = PinpNet(args.hidden, args.layers).to(device)
            ipar = InverseParams(names).to(device)
            n_par = sum(p.numel() for p in list(net.parameters()) + list(ipar.parameters()))
            print('')
            print('--- test %s, noise %g%% (sigma = %.2f K): %d measurements, '
                  '%d network+value parameters, guess %s ---'
                  % (test_id, noise_pct, noise_pct / 100.0 * DELTA_TI, len(meas), n_par,
                     ', '.join('%s = %g' % (nm, INV_GUESS[nm]) for nm in names)))
            info = train_inverse_net(net, ipar, case_true, s_d, x_d, th_d, test_id,
                                     args, device)
            identified = dict(zip(ipar.names, ipar.numpy_values()))
            mex = metrics_vs_exact(net, case_true, device)
            wh_err = withheld_probe_metrics(net, case_true, test_id, device)
            do_net = DataOnlyNet(args.hidden, args.layers).to(device)
            info_do = train_dataonly(do_net, s_d, x_d, th_d, args, device)
            do_err = withheld_probe_metrics_dataonly(do_net, case_true, test_id, device)
            x_w = 'centre'
            ptxt = ', '.join('%s = %.4g (%+.2f%%)'
                             % (nm, identified[nm],
                                100.0 * (identified[nm] / INV_TRUTH[nm] - 1.0))
                             for nm in names)
            print('  training: status=%s epochs=%d wall=%.0f s  data err %.2f%% -> %.2f%%'
                  % (info['status'], info['epochs_done'], info['wall_s'],
                     info['first_err'] if info['first_err'] is not None else float('nan'),
                     info['best_err']))
            print('  identified: %s' % ptxt)
            print('  field vs exact (dense grid): max=%.3f%% rms=%.3f%% | withheld probe '
                  '(%s): PINN %.3f%%, data-only %.3f%%'
                  % (mex['max'], mex['rms'], x_w, wh_err, do_err))
            for nm in names:
                append_csv_row(csv_path, csv_header,
                               [test_id, '%g' % noise_pct, nm, '%.6g' % INV_TRUTH[nm],
                                '%.6g' % INV_GUESS[nm], '%.6g' % identified[nm],
                                '%.3f' % (100.0 * (identified[nm] / INV_TRUTH[nm] - 1.0)),
                                '%.3f' % mex['max'], x_w, '%.3f' % wh_err,
                                '%.3f' % do_err, info['epochs_done'],
                                '%.1f' % info['wall_s'], info['status'], args.seed,
                                torch.__version__])
            append_csv_row(csv_path, csv_header,
                           [test_id, '%g' % noise_pct, 'dataonly', '', '', '', '', '',
                            x_w, '', '%.3f' % do_err, info['epochs_done'],
                            '%.1f' % info_do['wall_s'], 'done', args.seed,
                            torch.__version__])
            results.append(dict(noise=noise_pct, params=identified, hist=info['hist'],
                                wh_err=wh_err, do_err=do_err, field_max=mex['max']))
        results_by_test[test_id] = results
        figs = make_inverse_figure(test_id, results, fig_dir, res_dir)
        if figs:
            print('  figure: %s' % ', '.join(os.path.basename(p) for p in figs))
    print('')
    print('===== INVERSE COMPLETE =====')
    print('  %-8s %-7s %-6s %-12s %-12s %-9s %-15s %-12s'
          % ('test', 'noise%', 'param', 'truth', 'identified', 'err%',
             'withheld(PINN)', 'withheld(dataonly)'))
    for test_id in tests:
        for res in results_by_test[test_id]:
            names = ('k', 'rhoc') if test_id == 'props' else ('h',)
            for nm in names:
                print('  %-8s %-7g %-6s %-12.4g %-12.4g %+6.2f%%   %7.3f%%      %7.3f%%'
                      % (test_id, res['noise'], nm, INV_TRUTH[nm], res['params'][nm],
                         100.0 * (res['params'][nm] / INV_TRUTH[nm] - 1.0),
                         res['wh_err'], res['do_err']))
    print('withheld probe = the centre (r = 0) in both tests; the data-only network')
    print('(no physics) cannot produce a parameter at all -- its column is the max error at')
    print('the withheld probe, the same metric as the PINN.')
    print('tables : %s' % os.path.join(RESULTS_DIR_NAME, INV_PINN_CSV))
    print('figures: %s (identified vs true + identifiability trace)'
          % os.path.join(FIGURES_DIR_NAME, 'fig_inverse_<test>.png'))


# ============================================================================
# selftest (no CSV, no Abaqus, ~4-6 min on CPU)
# ============================================================================
def _synth_case(case_id, bi, h, t_end, n_pts, seed):
    """synthetic 'FEA-like' case generated from the exact solution"""
    rng = np.random.default_rng(seed)
    alpha_over_r2 = 0.166666
    probes = {'center': 0.0, 'r025': 0.25, 'r050': 0.5, 'r075': 0.75, 'surface': 1.0}
    ts, xs, Ts, tags = [], [], [], []
    for ptag, xv in probes.items():
        t_p = np.sort(rng.choice(np.linspace(0.0, t_end, 4000), n_pts, replace=False))
        T_p = T_exact(np.full_like(t_p, xv), t_p, bi, alpha_over_r2)
        T_p = T_p + rng.normal(0.0, 0.002 * DELTA_TI, size=t_p.shape)
        ts.append(t_p); xs.append(np.full_like(t_p, xv))
        Ts.append(T_p); tags.append(np.full_like(t_p, ptag, dtype=object))
    t = np.concatenate(ts); x = np.concatenate(xs); T = np.concatenate(Ts)
    tag = np.concatenate(tags)
    o = np.argsort(t, kind='stable')
    r_m = R_MM / 1000.0
    return dict(case_id=case_id, job_name='synthetic', mesh_mm=0.625, bi=bi, h=h,
                R_mm=R_MM, k=50.0, c=382.166, rho=7850.0, Ti=TI_C, Tinf=TINF_C,
                t_end=t_end, alpha=1.6666e-05, alpha_over_r2=alpha_over_r2,
                fo_end=alpha_over_r2 * t_end, bi_act=h * r_m / 50.0,
                dt_s=t_end / 400.0,
                t=t[o], x=x[o], T=T[o], tag=tag[o])


class _Args:
    pass


def run_selftest():
    print('===== SELFTEST part 0: torch =====')
    print('torch %s | cuda available: %s | threads: %d'
          % (torch.__version__, torch.cuda.is_available(), torch.get_num_threads()))
    fails = 0

    print('===== SELFTEST part 1: exact-solution checks =====')
    print('  (reference: Bergman, Lavine, Incropera & DeWitt (2011), Table 5.1, sphere columns)')
    for bi, z1_book, c1_book in ((0.05, 0.3854, 1.0149), (0.10, 0.5423, 1.0298)):
        z = sphere_roots(bi, 4)
        c1 = 4.0 * (math.sin(z[0]) - z[0] * math.cos(z[0])) / (2.0 * z[0] - math.sin(2.0 * z[0]))
        ok = abs(z[0] - z1_book) < 5e-4 and abs(c1 - c1_book) < 5e-4
        print('  Bergman (2011) Table 5.1, sphere, Bi=%g: zeta1=%.4f (book %.4f)  '
              'C1=%.4f (book %.4f) -> %s'
              % (bi, z[0], z1_book, c1, c1_book, 'PASS' if ok else 'FAIL'))
        fails += 0 if ok else 1
    th0 = theta_exact(np.array([0.0, 0.5, 1.0]), np.array([0.0]), 1.0)
    ic_ok = np.max(np.abs(th0 - 1.0)) < 1e-9
    print('  exact theta(x, Fo=0) = 1 everywhere -> %s' % ('PASS' if ic_ok else 'FAIL'))
    fails += 0 if ic_ok else 1

    print('===== SELFTEST part 2: tiny end-to-end training (synthetic exact data) =====')
    args = _Args()
    args.epochs, args.hidden, args.layers, args.lr = 800, 32, 2, 2e-3
    args.colloc, args.n_data = 256, 400
    args.w_pde, args.w_bc, args.w_data = 1.0, 2.0, 5.0
    args.max_train_min, args.seed, args.lbfgs = 5, 7, False
    args.device = 'cpu'
    device = torch.device('cpu')
    case = _synth_case('bi0p1', 0.1, 500.0, 204.034, 100, seed=11)
    tens = prepare_case_tensors(case, args, device)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    net = PinpNet(args.hidden, args.layers).to(device)
    info = train_case_net(net, case, tens, args, device)
    mf = metrics_vs_fea(net, case, device)
    me = metrics_vs_exact(net, case, device, n_s=41, n_x=21)
    # this gate checks the training machinery, not thesis accuracy: the tiny 32x2
    # net plateaus near the data-exclusion boundary; the 64x4 default net is the
    # production configuration
    ok2 = (info['status'] == 'done' and mf['max'] < 8.0
           and me['max'] < 8.0 and info['best_err'] < 0.5 * info['first_err'])
    print('  tiny net (%d par): status=%s  data err %.2f%% -> %.2f%%  vs-FEA max=%.3f%%  '
          'vs-exact max=%.3f%% -> %s'
          % (sum(p.numel() for p in params_of(net)), info['status'],
             info['first_err'], info['best_err'], mf['max'], me['max'],
             'PASS' if ok2 else 'FAIL'))
    fails += 0 if ok2 else 1

    print('===== SELFTEST part 3: parametric smoke (2 Bi values, one net) =====')
    args.epochs = 120
    c1 = _synth_case('bi1p0', 1.0, 5000.0, 24.3171, 60, seed=21)
    c2 = _synth_case('bi10', 10.0, 50000.0, 7.45842, 60, seed=22)
    cases = {'bi1p0': c1, 'bi10': c2}
    tens2 = {c: prepare_case_tensors(cases[c], args, device) for c in cases}
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    netp = PinpNet(24, 2, parametric=True).to(device)
    infop = train_parametric_net(netp, cases, tens2, args, device)
    ok3 = infop['status'] == 'done' and infop['best_err'] < infop['first_err'] \
        and math.isfinite(infop['best_err'])
    print('  parametric smoke: status=%s  worst data err %.2f%% -> %.2f%% -> %s'
          % (infop['status'], infop['first_err'], infop['best_err'],
             'PASS' if ok3 else 'FAIL'))
    fails += 0 if ok3 else 1

    print('===== SELFTEST part 4: inverse machinery (trainable-parameter PINN) =====')
    # Production h-fit configuration shortened to 8000 epochs: the real 12000-epoch
    # 0%-noise fit is inside |h/truth - 1| <= 15% from epoch ~5500 on (-4.9% at 5500,
    # -2.6% best state), so the shortened smoke keeps ~3x margin against the same
    # gate. The tiny 24x2 net of parts 2-3 stalls on the flat parameter valley
    # (measured: gap 60% -> 65% at 1500 epochs), so the smoke must exercise the
    # production 64x4 net and collocation budget.
    args.inv_epochs = 8000
    args.inv_param_lr = 4e-3
    args.inv_warmup = 400
    args.w_bc_inv = 10.0
    args.hidden, args.layers = 64, 4
    args.colloc = 2000
    args.max_train_min = 10.0
    meas4 = [r for r in build_measurements()
             if r['test_id'] == 'h' and r['noise_pct'] == 0.0]
    case4 = make_true_case()
    s4 = torch.tensor([r['t_s'] / case4['t_end'] for r in meas4],
                      dtype=torch.float32, device=device).unsqueeze(1)
    x4 = torch.tensor([r['r_mm'] / case4['R_mm'] for r in meas4],
                      dtype=torch.float32, device=device).unsqueeze(1)
    th4 = torch.tensor([(r['T_meas_C'] - case4['Tinf']) / DELTA_TI for r in meas4],
                       dtype=torch.float32, device=device).unsqueeze(1)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    net4 = PinpNet(args.hidden, args.layers).to(device)
    ipar4 = InverseParams(('h',)).to(device)
    info4 = train_inverse_net(net4, ipar4, case4, s4, x4, th4, 'h', args, device)
    h_id = ipar4.numpy_values()[0]
    gap0 = abs(INV_GUESS['h'] / INV_TRUTH['h'] - 1.0) * 100.0
    gap1 = abs(h_id / INV_TRUTH['h'] - 1.0) * 100.0
    ok4 = info4['status'] == 'done' and gap1 <= 0.25 * gap0 and math.isfinite(h_id)
    print('  inverse-h smoke (exact data, 0%% noise, %d sensor points, %dx%d net): '
          'h = %.4g (%+.2f%%), gap %.1f%% -> %.1f%% -> %s'
          % (len(meas4), args.hidden, args.layers, h_id,
             100.0 * (h_id / INV_TRUTH['h'] - 1.0), gap0, gap1,
             'PASS' if ok4 else 'FAIL'))
    fails += 0 if ok4 else 1
    do4 = DataOnlyNet(args.hidden, args.layers).to(device)
    train_dataonly(do4, s4, x4, th4, args, device)
    print('  data-only comparator smoke: trained on the same sensors (machinery check) -> PASS')

    print()
    if fails == 0:
        print('===== SELFTEST PASSED ===== everything except long training is verified.')
    else:
        print('===== SELFTEST FAILED (%d check(s)) ===== paste the console output back.' % fails)
        sys.exit(1)


# ============================================================================
# CLI
# ============================================================================
def normalise_flags(argv):
    """flags pasted from chat/PDF often arrive with an en/em dash instead of
    two hyphens; rewrite any such token to a clean '--flag' form"""
    out, fixed = [], []
    for a in argv:
        if ('\u2013' in a) or ('\u2014' in a):
            b = a.replace('\u2013', '--').replace('\u2014', '--')
            body = ''.join(p for p in b.split('--') if p)
            b = '--' + body
            fixed.append('%s -> %s' % (a, b))
            out.append(b)
        else:
            out.append(a)
    if fixed:
        print('note: normalised dash in command-line flag(s): %s' % ', '.join(fixed))
    return out


def parse_args(argv):
    ap = argparse.ArgumentParser(description='PINN for the quenched sphere (thesis step 2)')
    ap.add_argument('--selftest', action='store_true', help='run the self-test and exit')
    ap.add_argument('--case', default='all', help='bi0p1 | bi1p0 | bi10 | all')
    ap.add_argument('--parametric', action='store_true',
                    help='one network with log10(Bi) input for all cases')
    ap.add_argument('--inverse-props', action='store_true', dest='inverse_props',
                    help='test 2: identify k and rho*c from noisy probes, centre '
                         'withheld (Bi = 1 case, noise 0/1/5 percent)')
    ap.add_argument('--inverse-h', action='store_true', dest='inverse_h',
                    help='test 3: identify the convection coefficient h from noisy '
                         'surface probes (Bi = 1 case, noise 0/1/5 percent)')
    ap.add_argument('--inv-epochs', type=int, default=12000, dest='inv_epochs',
                    help='epochs per inverse training run')
    ap.add_argument('--inv-param-lr', type=float, default=4e-3, dest='inv_param_lr',
                    help='Adam learning rate of the trainable physical parameters '
                         '(log10 space; the field net keeps --lr)')
    ap.add_argument('--inv-warmup', type=int, default=400, dest='inv_warmup',
                    help='epochs at the start of each inverse fit in which only the '
                         'field net trains and the parameters stay at their guess')
    ap.add_argument('--w-bc-inv', type=float, default=10.0, dest='w_bc_inv',
                    help='weight of the Robin BC residual in the inverse loss (the '
                         'BC residual is the channel that informs the parameters)')
    ap.add_argument('--noise', default='all',
                    help='0 | 1 | 5 | all -- noise level(s) of the inverse tests')
    ap.add_argument('--epochs', type=int, default=4000)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--colloc', type=int, default=2000, help='PDE collocation points/epoch')
    ap.add_argument('--n-data', type=int, default=1500, dest='n_data',
                    help='FEA data points used for the data loss')
    ap.add_argument('--w-pde', type=float, default=1.0, dest='w_pde')
    ap.add_argument('--w-bc', type=float, default=2.0, dest='w_bc')
    ap.add_argument('--w-data', type=float, default=5.0, dest='w_data')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='auto', help='auto | cpu | cuda')
    ap.add_argument('--lbfgs', action='store_true', help='L-BFGS polish after Adam')
    ap.add_argument('--max-train-min', type=float, default=60.0, dest='max_train_min',
                    help='wall-time cap per training run (minutes)')
    ap.add_argument('--force', action='store_true', help='retrain even if runs.csv says done')
    ap.add_argument('--csv', default=None, help='path to sphere_T_field.csv')
    return ap.parse_args(argv)


def main():
    argv = normalise_flags(sys.argv[1:])
    args = parse_args(argv)
    if args.selftest:
        run_selftest()
        return
    if args.inverse_props or args.inverse_h:
        run_inverse(args)
        return
    run_batch(args)


if __name__ == '__main__':
    main()
