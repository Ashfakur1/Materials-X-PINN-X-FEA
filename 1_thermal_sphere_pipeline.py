# -*- coding: utf-8 -*-
"""
Transient quench cooling of a solid sphere (R = 10 mm, T_i = 850 C, T_inf = 30 C,
h = 500/5000/50000 W/(m^2 K) -> Bi = hR/k = 0.1/1/10), solved with Abaqus/Standard
(axisymmetric DCAX4/DCAX3 transient heat transfer) and validated against the exact
series solution.

Exact solution references:
  - Bergman, Lavine, Incropera & DeWitt (2011), "Fundamentals of Heat and Mass
    Transfer", 7th ed., Wiley, Sec. 5.6.1, Eqs. (5.51a-c) and Table 5.1 (sphere).
  - Carslaw & Jaeger (1959), "Conduction of Heat in Solids", 2nd ed., Oxford,
    Sec. 9.4 (pp. 237-239): sphere with radiation (convection) at the surface.

PINN benchmark context: Raissi, Perdikaris & Karniadakis (2019), J. Comput. Phys.
378, 686-707; Zobeiry & Humfeld (2021), Eng. Appl. Artif. Intell. 101, 104232
(PINN vs FE comparison protocol).

Inverse tests (FEA baseline, `--inverse`): the synthetic-measurement protocol follows
milad-zahedi/pinn-vs-fea-kirsch-plate (GitHub), tests 2 (unknown material) and
3 (unknown load): measurements = exact series with the TRUE parameters + Gaussian
noise of 0/1/5% of (T_i - T_inf), identical data for both methods, starting guess
40-60% below truth. Inverse heat conduction context: Sharahy & Sawlan (2023),
"Estimation of Temperature-Dependent Thermal Conductivity and Heat Capacity Given
Boundary Data", Computation 11(9), 184. DOI: 10.3390/computation11090184.
"""
from __future__ import print_function

try:
    from abaqus import *
    from abaqusConstants import *
    INSIDE_ABAQUS = True
except ImportError:
    INSIDE_ABAQUS = False

import sys
import os
import csv
import glob
import math
import time
import shutil
import subprocess

# ---------------------------------------------------------------
# Shared config (everything the --extract side needs travels through run_params.txt)
# ---------------------------------------------------------------
PARAMS_FILE = 'run_params.txt'
RESULTS_LONG = 'sphere_T_field.csv'
RESULTS_SUMMARY = 'sphere_runs.csv'
RESULTS_VALIDATION = 'sphere_validation.csv'
# self-test artifacts live in the SAME Results/ and Figures/ folders, only with
# distinct file names so they can never mix with the Abaqus results
RESULTS_LONG_SELFTEST = 'sphere_T_field_selftest.csv'
RESULTS_VALIDATION_SELFTEST = 'sphere_validation_selftest.csv'

# ---- case definition (SI units; the deck builder converts to the mm set) ----
R_MM = 10.0                              # sphere radius (project definition)
K_CONDUCT = 50.0                         # W/(m K)   (project definition)
RHO_KGM3 = 7850.0                        # kg/m^3    (project definition)
RHOC_JM3K = 3.0e6                        # volumetric heat capacity J/(m^3 K) = rho*c
C_JKGK = RHOC_JM3K / RHO_KGM3            # specific heat J/(kg K) = 382.166
TI_C = 850.0                             # initial temperature (project definition)
TINF_C = 30.0                            # sink temperature (project definition)

# Bi = h*R/k (Bergman et al. (2011), Eq. (5.51c): Bi = h*ro/k) -> 0.1 / 1 / 10
BI_CASES = [('bi0p1', 500.0), ('bi1p0', 5000.0), ('bi10', 50000.0)]

DEFAULT_SEED_MM = R_MM / 16.0
MESH_STUDY_CASE = 'bi1p0'
MESH_SEEDS_MM = [R_MM / 4.0, R_MM / 8.0, R_MM / 16.0, R_MM / 32.0]

# ---- inverse problem (tests 2 and 3) ----------------------------------------
# Protocol (milad-zahedi/pinn-vs-fea-kirsch-plate, GitHub): both methods (Abaqus inside
# scipy.optimize.least_squares here, PINN in 2_pinn_sphere.py) fit the SAME synthetic
# measurements, generated from the exact series with the TRUE parameters plus Gaussian
# noise; the starting guess is deliberately 40-60% below truth.
INV_CASE_ID = 'bi1p0'                     # inverse tests run on the Bi = 1 forward case
INV_TRUTH = {'k': K_CONDUCT, 'rhoc': RHOC_JM3K, 'h': dict(BI_CASES)[INV_CASE_ID]}
INV_GUESS = {'k': 25.0, 'rhoc': 1.5e6, 'h': 2000.0}    # starting guesses (50-60% low)
INV_NOISE_PCT = (0.0, 1.0, 5.0)           # sigma = pct/100 * (T_i - T_inf)
INV_SENSOR_SETS = {'props': ('r025', 'r050', 'r075', 'surface'),  # surface + interior probes
                   'h': ('r075', 'surface')}                      # surface/near-surface sensors
N_SENSOR_TIMES = 60                       # samples per probe, uniform in time
INV_PARAM_BOUNDS = (0.05, 20.0)           # trial/truth ratio bounds for every parameter
RESULTS_MEAS = 'sphere_measurements.csv'
RESULTS_INVERSE_FEA = 'inverse_fea.csv'
RESULTS_LONG_TRIAL = 'sphere_T_field_inverse.csv'

N_OUT_FRAMES = 60
MAX_STEPS = 20000
# 30 series terms keep the plotted exact curve clean down to Fo ~ 1e-3; at Fo = 0
# the truncated series is NOT accurate (error grows ~ Bi), so sphere_exact_T
# special-cases Fo = 0 with the exact initial condition T = Ti.
SERIES_TERMS = 30
PROBE_FRACTIONS = (0.25, 0.50, 0.75)
PROBE_TAGS = ('r025', 'r050', 'r075')


# ================================================================
# EXACT SOLUTION (driver side, numpy)
#   theta(x, Fo) = sum Cn exp(-zn^2 Fo) sin(zn x)/(zn x)   [Bergman (2011) Eq. 5.51a]
#   Cn = 4 (sin zn - zn cos zn)/(2 zn - sin 2 zn)         [Bergman (2011) Eq. 5.51b]
#   1 - zn cot zn = Bi  (Bi = h ro/k)                     [Bergman (2011) Eq. 5.51c]
#   equivalent eigenvalue form tan zn = zn/(1 - Bi)       [Carslaw & Jaeger (1959) Sec. 9.4]
# ================================================================
def sphere_eigenvalues(bi, n_terms):
    """Positive roots of 1 - z cot z = Bi; exactly one root per (k*pi, (k+1)*pi)
    interval (Sturm-Liouville). Bi = 1 puts every root exactly on (k+1/2)*pi, so
    each pi-piece is scanned for the sign change (or a near-exact hit) and bisected."""
    import numpy as np
    def g(z):
        return 1.0 - z / np.tan(z) - bi
    roots = []
    piece = 0
    while len(roots) < n_terms and piece < n_terms + 3:
        lo = piece * math.pi + (1e-12 if piece == 0 else 1e-8)
        hi = (piece + 1) * math.pi - 1e-8
        zs = np.linspace(lo, hi, 4001)
        gs = g(zs)
        for i in np.where(np.abs(gs) < 1e-10)[0]:
            r = float(zs[i])
            if not roots or r > roots[-1] + 1e-6:
                roots.append(r)
        sgn = np.sign(gs[:-1]) * np.sign(gs[1:])
        for i in np.where(sgn < 0)[0]:
            a, b, fa = float(zs[i]), float(zs[i + 1]), float(gs[i])
            for _ in range(80):
                m = 0.5 * (a + b)
                fm = g(m)
                if fa * fm <= 0.0:
                    b = m
                else:
                    a, fa = m, fm
            r = 0.5 * (a + b)
            if not roots or r > roots[-1] + 1e-6:
                roots.append(r)
        piece += 1
    if len(roots) < n_terms:
        raise ValueError('only %d eigenvalue(s) found for Bi=%g' % (len(roots), bi))
    return np.array(roots[:n_terms])


def sphere_coefficients(zeta):
    """Cn = 4 (sin z - z cos z)/(2 z - sin 2 z)   [Bergman (2011) Eq. 5.51b]"""
    import numpy as np
    return 4.0 * (np.sin(zeta) - zeta * np.cos(zeta)) / (2.0 * zeta - np.sin(2.0 * zeta))


def sphere_exact_T(r_mm, t_s, bi, ti_c, tinf_c):
    """Exact T(r, t) in C [Bergman (2011) Eq. 5.51a], with x = r/R and Fo = alpha t/R^2.
    At Fo = 0 the initial condition T = Ti is returned exactly (a truncated series
    at Fo = 0 is off by an amount that grows ~ Bi)."""
    import numpy as np
    zeta = sphere_eigenvalues(bi, SERIES_TERMS)
    cn = sphere_coefficients(zeta)
    x = np.asarray(r_mm, float) / R_MM
    alpha = K_CONDUCT / RHOC_JM3K                       # m^2/s
    fo = alpha * np.asarray(t_s, float) / (R_MM / 1000.0) ** 2
    x, fo = np.broadcast_arrays(x, fo)
    out = np.zeros(x.shape, float)
    for i in range(SERIES_TERMS):
        out += cn[i] * np.sinc(zeta[i] * x / math.pi) * np.exp(-zeta[i] ** 2 * fo)
    out = np.where(fo < 1e-12, 1.0, out)
    return tinf_c + (ti_c - tinf_c) * out


def _trapz(y, x):
    import numpy as np
    x = np.asarray(x, float); y = np.asarray(y, float)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) * 0.5))


def case_settings(bi):
    """(dt, t_end, n_steps, freq, rate). The first decay rate of the exact series is
    rate = z1^2 alpha/R^2 (1/s); the backward-Euler transient error ~ rate*dt/2 sets
    dt = min(0.05, 0.005/rate) and t_end = 10/rate (10 time constants)."""
    zeta = sphere_eigenvalues(bi, 2)
    alpha = K_CONDUCT / RHOC_JM3K
    rate = float(zeta[0]) ** 2 * alpha / (R_MM / 1000.0) ** 2
    dt = min(0.05, 0.005 / rate)
    t_end = 10.0 / rate
    n_steps = int(math.ceil(t_end / dt))
    if n_steps > MAX_STEPS:
        n_steps = MAX_STEPS
    dt = t_end / n_steps
    freq = max(1, int(round(n_steps / float(N_OUT_FRAMES))))
    return dt, t_end, n_steps, freq, rate


# ================================================================
# INVERSE MEASUREMENT DATA (exact series + noise, fully deterministic)
#   measurements = T_exact(true parameters) + N(0, sigma), sigma = pct/100*(Ti-Tinf)
#   (protocol: milad-zahedi/pinn-vs-fea-kirsch-plate, tests 2-3; the exact series is
#   Bergman et al. (2011), Eq. (5.51a-c))
# ================================================================
def inv_measurement_seed(test_id, noise_pct):
    """Fixed seeds keep the measurements byte-identical across runs AND across the two
    scripts, so the PINN and the FEA baseline fit exactly the same data."""
    return {'props': 1100, 'h': 2200}[test_id] + int(round(noise_pct * 10.0))


def inv_t_end():
    """Measurement window = t_end of the Bi = 1 forward case (case_settings of the
    true parameters): the inverse tests see the same time span as step 1."""
    h_true = dict(BI_CASES)[INV_CASE_ID]
    bi_true = h_true * (R_MM / 1000.0) / K_CONDUCT
    _, t_end, _, _, _ = case_settings(bi_true)
    return t_end


def build_measurements():
    """Rows for Results/sphere_measurements.csv. For every test and noise level the
    exact-series temperature at the sensor set plus N(0, sigma) noise. Deterministic:
    2_pinn_sphere.py rebuilds this table with the same seeds in the same order and
    gets identical values, so there is exactly one measurement data set."""
    import numpy as np
    t_end = inv_t_end()
    delta_t = TI_C - TINF_C
    bi_true = INV_TRUTH['h'] * (R_MM / 1000.0) / INV_TRUTH['k']
    r_by_tag = {'center': 0.0, 'r025': 0.25 * R_MM, 'r050': 0.5 * R_MM,
                'r075': 0.75 * R_MM, 'surface': R_MM}
    rows = []
    for test_id in ('props', 'h'):
        for noise_pct in INV_NOISE_PCT:
            sigma = noise_pct / 100.0 * delta_t
            rng = np.random.default_rng(inv_measurement_seed(test_id, noise_pct))
            times = np.linspace(0.0, t_end, N_SENSOR_TIMES)
            for tag in INV_SENSOR_SETS[test_id]:
                r_mm = r_by_tag[tag]
                T_true = sphere_exact_T(np.full(times.shape, r_mm), times,
                                        bi_true, TI_C, TINF_C)
                noise = rng.normal(0.0, sigma, times.shape) if sigma > 0.0 \
                    else np.zeros(times.shape)
                for k in range(times.shape[0]):
                    rows.append(dict(test_id=test_id, noise_pct=noise_pct,
                                     sigma_K=sigma, probe=tag, r_mm=r_mm,
                                     t_s=float(times[k]), T_true_C=float(T_true[k]),
                                     T_meas_C=float(T_true[k] + noise[k])))
    return rows


def write_measurements(results_dir):
    """Write the measurement table (used by BOTH scripts); returns (path, rows)."""
    rows = build_measurements()
    path = os.path.join(results_dir, RESULTS_MEAS)
    with open(path, 'w') as f:
        w = csv.writer(f)
        w.writerow(['test_id', 'noise_pct', 'sigma_K', 'probe', 'r_mm', 't_s',
                    'T_true_C', 'T_meas_C'])
        for r in rows:
            w.writerow([r['test_id'], '%g' % r['noise_pct'], '%.4f' % r['sigma_K'],
                        r['probe'], '%.4f' % r['r_mm'], '%.6f' % r['t_s'],
                        '%.4f' % r['T_true_C'], '%.4f' % r['T_meas_C']])
    return path, rows


def read_measurements(results_dir):
    """Read Results/sphere_measurements.csv; None when the file does not exist."""
    path = os.path.join(results_dir, RESULTS_MEAS)
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, 'r') as f:
        for r in csv.DictReader(f):
            rows.append(dict(test_id=r['test_id'], noise_pct=float(r['noise_pct']),
                             probe=r['probe'], r_mm=float(r['r_mm']), t_s=float(r['t_s']),
                             T_true_C=float(r['T_true_C']), T_meas_C=float(r['T_meas_C'])))
    return rows


# ================================================================
# KEYWORD DECK BUILDER (quarter-disc fan mesh, DCAX4 + DCAX3, *SFILM on the arc)
# ================================================================
def build_inp(job_name, mesh_mm, dest_dir, R_mm, k_si, c_si, rho_si, h_si,
              ti_c, tinf_c, dt, t_end, n_steps, freq):
    """Write <dest_dir>/<job_name>.inp. Quarter-disc fan mesh {r>=0, z>=0, r^2+z^2<=R^2}:
    the r=0 edge is the axis of revolution, the z=0 equator edge carries the natural
    zero-flux boundary (dT/dz = T'(s) z/s = 0 at z = 0, satisfied identically by the
    spherically symmetric exact solution), the outer arc carries *SFILM. nr radial
    rings rounded up to a multiple of 4 -> probe nodes exactly at r/R = 0, .25, .5, .75, 1."""
    k_mm = k_si                        # W/(m K)  == mW/(mm K)
    c_mm = c_si * 1.0e3                # J/(kg K) -> mJ/(kg K)
    rho_mm = rho_si * 1.0e-9           # kg/m^3   -> kg/mm^3
    h_mm = h_si * 1.0e-3               # W/(m^2 K) -> mW/(mm^2 K)
    bi = h_si * (R_mm / 1000.0) / k_si

    nr = int(round(R_mm / float(mesh_mm)))
    if nr < 4:
        nr = 4
    while nr % 4:
        nr += 1
    ntheta = int(round((math.pi / 2.0) * R_mm / float(mesh_mm)))
    if ntheta < 6:
        ntheta = 6

    def ring_label(j, k):
        return 1 + (j - 1) * (ntheta + 1) + (k + 1)

    node_lines = ['%d, %.10g, %.10g' % (1, 0.0, 0.0)]
    n_nodes = 1 + nr * (ntheta + 1)
    for j in range(1, nr + 1):
        rho = R_mm * j / float(nr)
        for k in range(0, ntheta + 1):
            th = (math.pi / 2.0) * k / float(ntheta)
            node_lines.append('%d, %.10g, %.10g'
                              % (ring_label(j, k), rho * math.cos(th), rho * math.sin(th)))

    tri_lines = []
    for k in range(0, ntheta):
        tri_lines.append('%d, %d, %d, %d'
                         % (k + 1, 1, ring_label(1, k), ring_label(1, k + 1)))
    n_tri = ntheta
    quad_lines, arc_lines = [], []
    eid = ntheta
    for j in range(2, nr + 1):
        for k in range(0, ntheta):
            eid += 1
            line = '%d, %d, %d, %d, %d' % (eid, ring_label(j - 1, k), ring_label(j, k),
                                           ring_label(j, k + 1), ring_label(j - 1, k + 1))
            if j == nr:
                arc_lines.append(line)
            else:
                quad_lines.append(line)
    n_quad = len(quad_lines)
    n_arc = len(arc_lines)
    n_elem = n_tri + n_quad + n_arc

    L = []
    w = L.append
    w('*HEADING')
    w('Transient quench cooling of a solid sphere (axisymmetric quarter section)')
    w('job %s -- generated by 1_thermal_sphere_pipeline.py' % job_name)
    w('R=%.10g mm, seed=%.10g mm, h=%.10g W/(m2K) -> Bi=%.6g, dt=%.10g s, t_end=%.10g s'
      % (R_mm, mesh_mm, h_si, bi, dt, t_end))
    w('*PREPRINT, ECHO=NO, MODEL=NO, HISTORY=NO')
    w('*NODE, NSET=NALL')
    L.extend(node_lines)
    w('*ELEMENT, TYPE=DCAX3, ELSET=ECORE')
    L.extend(tri_lines)
    w('*ELEMENT, TYPE=DCAX4, ELSET=EBODY')
    L.extend(quad_lines)
    w('*ELEMENT, TYPE=DCAX4, ELSET=EARC')
    L.extend(arc_lines)
    w('*ELSET, ELSET=EALL')
    w('ECORE')
    w('EBODY')
    w('EARC')
    w('*MATERIAL, NAME=BALLSTEEL')
    w('*CONDUCTIVITY')
    w('%.6g' % k_mm)
    w('*SPECIFIC HEAT')
    w('%.6g' % c_mm)
    w('*DENSITY')
    w('%.10g' % rho_mm)
    w('*SOLID SECTION, ELSET=EALL, MATERIAL=BALLSTEEL')
    w(',')
    w('*SURFACE, NAME=SOARC, TYPE=ELEMENT')
    w('EARC, S2')
    w('*INITIAL CONDITIONS, TYPE=TEMPERATURE')
    w('NALL, %.6g' % ti_c)
    w('*STEP, INC=%d' % (n_steps + 50))
    w('*HEAT TRANSFER')
    w('%.10g, %.10g, %.10g, %.10g' % (dt, t_end, dt, dt))
    w('*SFILM')
    w('SOARC, F, %.6g, %.10g' % (tinf_c, h_mm))
    w('*NODE FILE, FREQUENCY=%d' % freq)
    w('NT')
    w('*END STEP')

    out_path = os.path.join(dest_dir, job_name + '.inp')
    with open(out_path, 'w') as f:
        f.write('\n'.join(L) + '\n')
    return dict(nr=nr, ntheta=ntheta, n_nodes=n_nodes, n_tri=n_tri, n_quad=n_quad,
                n_arc=n_arc, n_elem=n_elem, bi=bi, inc=n_steps + 50, out_path=out_path)


# ================================================================
# DRIVER MODE helpers
# ================================================================
def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


ARTIFACT_EXTRA_PATTERNS = ('abaqus.rpy*', 'abaqus.rec*')


def harvest_artifacts(abaqus_dir, job_name=None):
    """Move job files (inp/odb/sta/msg/dat/log/lck/run.log) into Abaqus/ (nothing deleted)."""
    ensure_dir(abaqus_dir)
    if job_name:
        patterns = [job_name + '.*'] + list(ARTIFACT_EXTRA_PATTERNS)
    else:
        patterns = ['sphere_*.*', 'spheremesh_*.*'] + list(ARTIFACT_EXTRA_PATTERNS)
    moved = 0
    for pat in patterns:
        for fname in glob.glob(pat):
            if not os.path.isfile(fname):
                continue
            dest = os.path.join(abaqus_dir, fname)
            if os.path.exists(dest):
                try:
                    os.remove(dest)
                except OSError:
                    pass
            try:
                shutil.move(fname, abaqus_dir)
                moved += 1
            except (OSError, IOError) as e_mv:
                print('  (harvest move failed: %s -- %s)' % (fname, e_mv))
    return moved


SCRATCH_EXTS = ('.lck', '.odb', '.sta', '.msg', '.dat', '.log', '.run.log',
                '.sim', '.prt', '.stt', '.abq', '.abqerr', '.023')
EXTRACT_STATUS_FILE = 'sphere_extract_status.txt'


def read_text_safe(path):
    try:
        with open(path, 'r') as f:
            return f.read()
    except (IOError, OSError):
        return ''


def tail_of(path, n):
    lines = [ln.rstrip() for ln in read_text_safe(path).splitlines()]
    if not lines:
        return ['<file missing or empty: %s>' % path]
    return lines[-n:]


def clean_job_scratch(job_name):
    """Delete leftover artifacts of THIS job before submitting (a stale .lck makes
    abaqus refuse to start; a stub .odb would poison the extraction)."""
    removed = 0
    for ext in SCRATCH_EXTS:
        p = job_name + ext
        if os.path.exists(p):
            try:
                os.remove(p)
                removed += 1
            except OSError:
                pass
    if removed:
        print('  cleaned %d stale artifact file(s) of %s before submitting'
              % (removed, job_name))


def solver_verdict(job_name):
    """Decide solver completion from the artifacts (the abaqus exit code is NOT
    usable: abaqus.bat returns 0 even for jobs that die instantly)."""
    runlog = read_text_safe(job_name + '.run.log')
    sta = read_text_safe(job_name + '.sta')
    msg = read_text_safe(job_name + '.msg')
    dat = read_text_safe(job_name + '.dat')
    odb = job_name + '.odb'
    err_lines = [ln.strip() for ln in (msg + '\n' + dat).splitlines()
                 if '***ERROR' in ln.upper()]
    if err_lines:
        return False, 'solver reported ***ERROR: ' + ' | '.join(err_lines[:3])
    done = ('COMPLETED' in runlog.upper()) or ('SUCCESSFULLY' in sta.upper())
    if not done:
        if not runlog.strip() and not sta.strip():
            return False, ('no solver output at all (no .sta, empty .run.log) -- the abaqus '
                           'command produced nothing: broken PATH/licence environment?')
        return False, 'no completion marker in .run.log/.sta -- the job died before finishing'
    if not os.path.exists(odb):
        return False, 'completion marker found but %s does not exist' % odb
    sz = os.path.getsize(odb)
    if sz < 20480:
        return False, 'completion marker found but %s is only %d bytes (stub ODB)' % (odb, sz)
    return True, 'completed'


def print_solver_error(job_name, reason):
    print('')
    print('==============================================================+')
    print('SOLVER ERROR: job %s did not complete -- %s' % (job_name, reason))
    err_lines = [ln.rstrip() for ln in (read_text_safe(job_name + '.msg') + '\n' +
                                        read_text_safe(job_name + '.dat')).splitlines()
                 if '***ERROR' in ln.upper()]
    if err_lines:
        print('--- ***ERROR lines from %s.msg/.dat (first 10) ---' % job_name)
        for ln in err_lines[:10]:
            print('  ' + ln)
    print('--- tail of %s.sta (last 15 lines) ---' % job_name)
    for ln in tail_of(job_name + '.sta', 15):
        print('  ' + ln)
    print('--- tail of %s.run.log (last 12 lines) ---' % job_name)
    for ln in tail_of(job_name + '.run.log', 12):
        print('  ' + ln)
    print('(the full files are harvested into Abaqus/ right after this block)')
    print('==============================================================+')


def abaqus_preflight():
    print('Preflight: abaqus information=release ...')
    try:
        p = subprocess.Popen('abaqus information=release', shell=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out, _ = p.communicate()
        if isinstance(out, bytes):
            out = out.decode('utf-8', 'replace')
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if p.returncode == 0 and lines:
            print('  abaqus answers: %s' % lines[0][:110])
            return
        print('  !! the abaqus command failed (returncode %s):' % p.returncode)
        for ln in lines[:10]:
            print('     ' + ln[:120])
        print('  jobs will most likely fail -- run the pipeline from the Abaqus command')
        print('  window (Start > Simulia > Abaqus Command) or fix PATH/licence first.')
    except OSError as e_cmd:
        print('  !! could not run the "abaqus" command: %s' % e_cmd)
        print('  abaqus.bat is not on PATH in this window -- run the pipeline from the')
        print('  Abaqus command window (Start > Simulia > Abaqus Command), or fix PATH.')


def _write_extract_status(status, reason=''):
    try:
        with open(EXTRACT_STATUS_FILE, 'w') as f:
            f.write(status + '\n' + (reason or '') + '\n')
    except (IOError, OSError):
        pass


def read_extract_status():
    """The exit code of `abaqus python` is swallowed by abaqus.bat, so the --extract
    child writes this sentinel status file instead."""
    txt = read_text_safe(EXTRACT_STATUS_FILE)
    if not txt.strip():
        return 'UNKNOWN', ('no status written -- "abaqus python" died before the extraction '
                           'started (see its console output above)')
    lines = txt.strip().splitlines()
    first = lines[0].strip().upper()
    reason = lines[1].strip() if len(lines) > 1 else ''
    if first == 'OK':
        return 'OK', ''
    return first or 'UNKNOWN', reason


def get_completed_job_names(results_file):
    if not os.path.exists(results_file):
        return set()
    done = set()
    with open(results_file, 'r') as f:
        for row in csv.DictReader(f):
            if row.get('job_name') and row.get('status') == 'OK':
                done.add(row['job_name'])
    return done


def append_summary_row(results_file, fields, row):
    """Append one summary row, replacing any previous row of the same job_name.
    Python 2.7 compatible (also runs inside abaqus python)."""
    header = ['job_name', 'case_id', 'bi', 'h_w_m2k', 'mesh_mm', 'dt_s', 't_end_s',
              'n_steps', 'n_elements', 'n_nodes', 'n_frames', 'wall_time_s', 'status']
    jn = row.get('job_name', '')
    rows = []
    if os.path.exists(results_file):
        with open(results_file, 'r') as f:
            rows = [r for r in csv.reader(f) if r]
    rows = [r for r in rows if r[0] != jn]
    if not any(r[0] == 'job_name' for r in rows):
        rows.insert(0, header)
    rows.append([row.get(h, '') for h in header])
    with open(results_file, 'w') as f:
        csv.writer(f).writerows(rows)


def drop_job_rows_from_csv(csv_path, job_name):
    """Remove every data row of job_name from a CSV, so a re-extraction REPLACES
    instead of duplicating. Python 2.7 compatible (runs inside abaqus python)."""
    if not os.path.exists(csv_path):
        return
    with open(csv_path, 'r') as f:
        rows = [r for r in csv.reader(f) if r]
    kept = [r for r in rows if r[0] != job_name]
    if len(kept) == len(rows):
        return
    tmp = csv_path + '.tmp'
    with open(tmp, 'w') as f:
        csv.writer(f).writerows(kept)
    os.remove(csv_path)
    os.rename(tmp, csv_path)


def run_one_job(job_name, case_id, h, mesh_mm, results_dir, abaqus_dir, this_file):
    """Write run_params.txt + the keyword deck, clean stale artifacts, run the solver,
    judge completion from the artifacts, then run the ODB extraction and judge it
    from its sentinel status file."""
    bi = h * (R_MM / 1000.0) / K_CONDUCT
    dt, t_end, n_steps, freq, rate = case_settings(bi)
    print('  case %s: Bi=%.3g rate=%.4g 1/s -> dt=%.4g s, t_end=%.4g s, n_steps=%d, freq=%d'
          % (case_id, bi, rate, dt, t_end, n_steps, freq))
    script_dir = os.getcwd()
    with open(PARAMS_FILE, 'w') as f:
        f.write('%.10g\n%.10g\n%.10g\n%.10g\n%.10g\n%.10g\n%.10g\n%.10g\n%.10g\n%s\n%.10g\n%s\n%s\n%s\n'
                % (R_MM, K_CONDUCT, C_JKGK, RHO_KGM3, h, TI_C, TINF_C,
                   t_end, dt, job_name, mesh_mm, results_dir, RESULTS_LONG, script_dir))
    info = build_inp(job_name, mesh_mm, '.', R_MM, K_CONDUCT, C_JKGK, RHO_KGM3, h,
                     TI_C, TINF_C, dt, t_end, n_steps, freq)
    print('  deck: %s (%d nodes, %d elements: %d DCAX3 pole + %d interior + %d film quads)'
          % (os.path.basename(info['out_path']), info['n_nodes'], info['n_elem'],
             info['n_tri'], info['n_quad'], info['n_arc']))
    clean_job_scratch(job_name)
    t0 = time.time()
    try:
        rc = subprocess.call('abaqus job=%s input=%s.inp interactive > %s.run.log 2>&1'
                             % (job_name, job_name, job_name), shell=True)
    except OSError as e_cmd:
        print('  !! could not run the "abaqus" command: %s' % e_cmd)
        print('     run from the Abaqus command window, or check that abaqus.bat is on PATH.')
        sys.exit(1)
    completed, reason = solver_verdict(job_name)
    if not completed:
        if rc:
            reason = reason + ' (abaqus returncode %s)' % rc
        print_solver_error(job_name, reason)
        harvest_artifacts(abaqus_dir, job_name)
        print('  !! FAILED: %s -- no OK row landed in Results/%s' % (job_name, RESULTS_SUMMARY))
        print('     the real error text is in the SOLVER ERROR block above and in')
        print('     Abaqus/%s.msg / Abaqus/%s.sta / Abaqus/%s.run.log' % (job_name, job_name, job_name))
        return False
    if os.path.exists(EXTRACT_STATUS_FILE):
        try:
            os.remove(EXTRACT_STATUS_FILE)
        except OSError:
            pass
    try:
        subprocess.call('abaqus python %s --extract' % os.path.basename(this_file), shell=True)
    except OSError as e_cmd:
        print('  !! could not run "abaqus python": %s' % e_cmd)
        harvest_artifacts(abaqus_dir, job_name)
        return False
    ext_status, ext_reason = read_extract_status()
    harvest_artifacts(abaqus_dir, job_name)
    done = job_name in get_completed_job_names(os.path.join(results_dir, RESULTS_SUMMARY))
    if not done:
        print('  !! FAILED: %s -- no OK row landed in Results/%s' % (job_name, RESULTS_SUMMARY))
        print('     the solve completed (Abaqus/%s.sta, Abaqus/%s.run.log); the extraction'
              % (job_name, job_name))
        print('     failed -- read the EXTRACT ERROR block printed above (full traceback).')
        if ext_reason:
            print('     extract status -> %s: %s' % (ext_status, ext_reason))
        return False
    print('  OK: %s (%.0f s wall time)' % (job_name, time.time() - t0))
    return True


REF_CITATION = (
    'Exact reference: Bergman, Lavine, Incropera & DeWitt (2011), "Fundamentals of Heat and\n'
    '  Mass Transfer", 7th ed., Sec. 5.6.1, Eqs. (5.51a-c), Table 5.1 (sphere);\n'
    '  Carslaw & Jaeger (1959), "Conduction of Heat in Solids", 2nd ed., Sec. 9.4 (pp. 237-239).'
)


def run_batch():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    results_dir = os.path.join(script_dir, 'Results')
    abaqus_dir = os.path.join(script_dir, 'Abaqus')
    ensure_dir(results_dir)
    ensure_dir(abaqus_dir)
    ensure_dir(os.path.join(script_dir, 'Figures'))
    summary_file = os.path.join(results_dir, RESULTS_SUMMARY)
    this_file = os.path.abspath(__file__)

    print('===== STEP 1: FEA forward problem -- transient quench of a solid sphere =====')
    print('R = %g mm, T_i = %g C, T_inf = %g C, k = %g W/(m K), rho*c = %.3g J/(m^3 K)'
          % (R_MM, TI_C, TINF_C, K_CONDUCT, RHOC_JM3K))
    print('h = %s W/(m^2 K) -> Bi = hR/k = 0.1 / 1 / 10 (Bergman et al. (2011), Eq. (5.51c): Bi = h*ro/k)'
          % '/'.join('%g' % h for _, h in BI_CASES))
    print(REF_CITATION)
    print('CSV -> %s' % results_dir)
    print('Abaqus artifacts (inp/odb/sta/msg/log) -> %s' % abaqus_dir)
    abaqus_preflight()
    completed = get_completed_job_names(summary_file)
    if completed:
        print('Resume: %d job(s) already OK in Results/%s -- skipped.'
              % (len(completed), RESULTS_SUMMARY))

    failed = []
    for case_id, h in BI_CASES:
        bi = h * (R_MM / 1000.0) / K_CONDUCT
        job_name = 'sphere_%s_m%s' % (case_id, str(DEFAULT_SEED_MM).replace('.', 'p'))
        if job_name in completed:
            print('SKIP (already done): %s' % job_name)
            continue
        print('RUNNING: %s (h=%g W/m2K, Bi=%g, mesh %.4g mm)' % (job_name, h, bi, DEFAULT_SEED_MM))
        if not run_one_job(job_name, case_id, h, DEFAULT_SEED_MM, results_dir,
                           abaqus_dir, this_file):
            failed.append(job_name)

    print('\n===== BATCH COMPLETE =====  failed: %s' % (failed if failed else 'none'))
    validate_and_report(results_dir)
    make_figures(results_dir, os.path.join(script_dir, 'Figures'))
    make_reference_figures(os.path.join(script_dir, 'Figures'))


def run_mesh_study():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    results_dir = os.path.join(script_dir, 'Results')
    abaqus_dir = os.path.join(script_dir, 'Abaqus')
    ensure_dir(results_dir)
    ensure_dir(abaqus_dir)
    ensure_dir(os.path.join(script_dir, 'Figures'))
    summary_file = os.path.join(results_dir, RESULTS_SUMMARY)
    this_file = os.path.abspath(__file__)

    h = dict(BI_CASES)[MESH_STUDY_CASE]
    bi = h * (R_MM / 1000.0) / K_CONDUCT
    print('===== MESH CONVERGENCE STUDY (case %s, Bi = %g) =====' % (MESH_STUDY_CASE, bi))
    print(REF_CITATION)
    abaqus_preflight()
    completed = get_completed_job_names(summary_file)
    for seed in MESH_SEEDS_MM:
        job_name = 'spheremesh_%s_m%s' % (MESH_STUDY_CASE, str(seed).replace('.', 'p'))
        if job_name in completed:
            print('SKIP (already done): %s' % job_name)
            continue
        print('MESH RUN: seed=%.4g mm (Bi=%g) -> %s' % (seed, bi, job_name))
        if not run_one_job(job_name, MESH_STUDY_CASE, h, seed, results_dir,
                           abaqus_dir, this_file):
            print('  !! mesh-study job failed; convergence figure will be incomplete.')
    print('Mesh study done -> Results/%s' % RESULTS_VALIDATION)
    validate_and_report(results_dir)
    make_figures(results_dir, os.path.join(script_dir, 'Figures'))
    make_reference_figures(os.path.join(script_dir, 'Figures'))


# ---------------------------------------------------------------
# Post-processing: exact-vs-Abaqus comparison from the long CSV
# ---------------------------------------------------------------
def read_long_csv(results_dir, long_name):
    """job_name -> {tag: [(t_s, r_mm, T_C), ...]} in time order; duplicate
    (job, probe, t) rows are collapsed keeping the last occurrence."""
    import collections
    path = os.path.join(results_dir, long_name)
    if not os.path.exists(path):
        return {}
    jobs = collections.OrderedDict()
    with open(path, 'r') as f:
        for row in csv.DictReader(f):
            j = row['job_name']
            if j not in jobs:
                jobs[j] = collections.OrderedDict()
            tag = row['probe']
            jobs[j].setdefault(tag, {}).setdefault(
                round(float(row['t_s']), 9), []).append(
                (float(row['t_s']), float(row['r_mm']), float(row['T_C'])))
    out = collections.OrderedDict()
    for j, tags in jobs.items():
        out[j] = collections.OrderedDict()
        for tag, dd in tags.items():
            out[j][tag] = [dd[k][-1] for k in sorted(dd.keys())]
    return out


def validate_and_report(results_dir, long_name=RESULTS_LONG,
                        val_name=RESULTS_VALIDATION):
    """Compare every stored probe point with the exact series (Bergman et al. (2011)
    Eq. (5.51a); Carslaw & Jaeger (1959) Sec. 9.4) and write the validation CSV."""
    import numpy as np
    results_file = os.path.join(results_dir, val_name)
    jobs = read_long_csv(results_dir, long_name)
    if not jobs:
        print('Validation skipped: %s missing/empty (run the batch first)' % long_name)
        return []
    delta_t = TI_C - TINF_C
    rows = []
    print('Validation vs exact series -- error = |T_fea - T_exact|/(T_i - T_inf), %')
    print('  (exact solution: Bergman et al. (2011) Eq. (5.51a-c); Carslaw & Jaeger (1959) Sec. 9.4)')
    print('  %-24s %-6s %-9s %-9s %-9s %-9s' % ('job', 'Bi', 'seed(mm)', 'max', 'centre', 'surface'))
    for job_name, probes in jobs.items():
        errs, per_tag = [], {}
        for tag, pts in probes.items():
            t = np.array([p[0] for p in pts])
            r = np.array([p[1] for p in pts])
            T = np.array([p[2] for p in pts])
            bi = float(job_name.split('_')[1][2:].replace('p', '.'))
            T_ex = sphere_exact_T(r, t, bi, TI_C, TINF_C)
            e = np.abs(T - T_ex) / delta_t
            errs.extend(e.tolist())
            per_tag[tag] = (e.max(), T_ex)
        mesh_mm = float(job_name.split('_m')[1].replace('p', '.'))
        row = dict(job_name=job_name, bi=bi, mesh_mm=mesh_mm,
                   n_frames=len(per_tag['center'][1]) if 'center' in per_tag else 0,
                   max_err_norm=max(errs),
                   center_err_norm=per_tag.get('center', (float('nan'),))[0],
                   surface_err_norm=per_tag.get('surface', (float('nan'),))[0],
                   rms_err_norm=float(np.sqrt(np.mean(np.array(errs) ** 2))))
        rows.append(row)
        print('  %-24s %-6g %-9g %-9.3f %-9.3f %-9.3f'
              % (job_name, bi, mesh_mm, 100 * row['max_err_norm'],
                 100 * row['center_err_norm'], 100 * row['surface_err_norm']))
    with open(results_file, 'w') as f:
        w = csv.writer(f)
        w.writerow(['job_name', 'bi', 'mesh_mm', 'n_frames', 'max_err_norm',
                    'center_err_norm', 'surface_err_norm', 'rms_err_norm'])
        for row in rows:
            w.writerow([row['job_name'], row['bi'], row['mesh_mm'], row['n_frames'],
                        row['max_err_norm'], row['center_err_norm'],
                        row['surface_err_norm'], row['rms_err_norm']])
    print('Validation written: %s' % results_file)
    return rows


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


LBL_ERR_FEA_EXACT = r'$|T_{\mathrm{FEA}}-T_{\mathrm{exact}}|/(T_i-T_\infty)$ (%)'
TAG_LABEL = {'center': 'centre $r=0$', 'r025': '$r=R/4$', 'r050': '$r=R/2$',
             'r075': '$r=3R/4$', 'surface': 'surface $r=R$'}
TAG_COL = {'center': '#1f3a93', 'r025': '#2ca02c', 'r050': '#e68a2e',
           'r075': '#7f2ca0', 'surface': '#c62828'}


def make_figures(results_dir, fig_dir, long_name=RESULTS_LONG, suffix=''):
    """(a) cooling curves Abaqus vs exact + (b) error vs time; (c) mesh convergence."""
    jobs = read_long_csv(results_dir, long_name)
    if not jobs:
        print('Figures skipped: %s missing/empty' % long_name)
        return
    try:
        plt = _plot_style()
        import numpy as np
    except ImportError as e_imp:
        print('matplotlib/numpy missing -- figures skipped (%s)' % e_imp)
        return
    ensure_dir(fig_dir)
    delta_t = TI_C - TINF_C

    def plot_job(ax_a, ax_b, job_name, probes):
        bi = float(job_name.split('_')[1][2:].replace('p', '.'))
        for tag, pts in probes.items():
            t = np.array([p[0] for p in pts])
            r = np.array([p[1] for p in pts])
            T = np.array([p[2] for p in pts])
            te = np.linspace(0.0, max(t.max(), 1e-9), 400)
            Tex = sphere_exact_T(np.full_like(te, r[0]), te, bi, TI_C, TINF_C)
            col = TAG_COL.get(tag, '0.4')
            lbl = TAG_LABEL.get(tag, tag)
            # ~40 open markers per curve: dense markers merge into one solid band and
            # hide both the lines and the markers themselves
            k_mark = max(1, int(round(len(t) / 40.0)))
            ax_a.plot(te, Tex, color=col, lw=1.6, label=lbl, zorder=2)
            ax_a.plot(t[::k_mark], T[::k_mark], 'o', ms=4.5, mfc='none', mec=col,
                      mew=1.1, zorder=3)
            e = np.abs(T - sphere_exact_T(r, t, bi, TI_C, TINF_C)) / delta_t * 100.0
            ax_b.plot(t, e, color=col, lw=1.2, label=lbl)
        ax_a.set_xlabel('Time (s)')
        ax_a.set_ylabel(r'Temperature ($^\circ$C)')
        ax_b.set_xlabel('Time (s)')
        ax_b.set_ylabel(LBL_ERR_FEA_EXACT)

    out = []
    # ---- figure 1: cooling curves + error, one job (first in the CSV) ----
    job_name = list(jobs.keys())[0]
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.5))
    plot_job(axs[0], axs[1], job_name, jobs[job_name])
    axs[0].set_title('(a) Cooling curves: FEA (markers) vs exact (lines)', pad=6)
    axs[1].set_title('(b) Validation error vs time', pad=6)
    axs[0].legend(framealpha=0.9)
    axs[1].legend(framealpha=0.9)
    if suffix:
        cap = ('Self-test: synthetic probe data with 0.2% noise against the exact series '
               'solution; open markers synthetic, lines exact.')
    else:
        cap = ('Abaqus cooling curves at five radii against the exact series solution '
               '(Bergman et al. (2011), Eq. (5.51a-c)): lines exact, open markers FEA.')
    add_caption(fig, cap)
    for ext in ('.png', '.pdf'):
        p = os.path.join(fig_dir, 'fig_sphere_validation' + suffix + ext)
        fig.savefig(p)
        out.append(os.path.basename(p))
    plt.close(fig)

    # ---- figure 2: mesh convergence (all jobs whose name starts with spheremesh_) ----
    mesh_jobs = [(j, jobs[j]) for j in jobs.keys() if j.startswith('spheremesh_')]
    if mesh_jobs:
        pts = []
        for job_name, probes in mesh_jobs:
            bi = float(job_name.split('_')[1][2:].replace('p', '.'))
            mesh_mm = float(job_name.split('_m')[1].replace('p', '.'))
            e = []
            for tag, pr in probes.items():
                t = np.array([p[0] for p in pr])
                r = np.array([p[1] for p in pr])
                T = np.array([p[2] for p in pr])
                e.extend((np.abs(T - sphere_exact_T(r, t, bi, TI_C, TINF_C)) / delta_t).tolist())
            pts.append((mesh_mm, max(e) * 100.0))
        pts.sort(reverse=True)
        fig2, ax = plt.subplots(figsize=(4.4, 3.5))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', color='#1f3a93', lw=1.4)
        ax.set_xscale('log')
        ax.invert_xaxis()
        # fixed ticks with the actual element sizes (avoids overlapping 10^n labels)
        import matplotlib.ticker as mticker
        ax.set_xticks([p[0] for p in pts])
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: '%g' % v))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.minorticks_off()
        ax.set_xlabel('Element size (mm)')
        ax.set_ylabel('Max ' + LBL_ERR_FEA_EXACT)
        ax.set_title('Mesh convergence (Bi = %s)' % MESH_STUDY_CASE[2:].replace('p', '.'),
                     pad=6)
        ax.grid(True, which='major', ls=':', lw=0.5)
        add_caption(fig2, 'Mesh convergence at Bi = 1: the maximum FEA error against '
                          'the exact series decreases as the element size is refined.')
        for ext in ('.png', '.pdf'):
            p = os.path.join(fig_dir, 'fig_sphere_mesh_study' + suffix + ext)
            fig2.savefig(p)
            out.append(os.path.basename(p))
        plt.close(fig2)
    print('Figures saved: %s' % ', '.join(out))


def make_reference_figures(fig_dir):
    """Two data-independent reference figures:
    (1) geometry/boundary-condition schematic of the axisymmetric quarter section;
    (2) radial temperature profiles theta(x) of the exact series at several Fo.
    Both need no Abaqus output."""
    try:
        plt = _plot_style()
        import numpy as np
        import matplotlib
    except ImportError as e_imp:
        print('matplotlib missing -- reference figures skipped (%s)' % e_imp)
        return
    ensure_dir(fig_dir)
    out = []

    # ---- (1) geometry schematic ----
    import matplotlib.patches as mpatches
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    th = np.linspace(0.0, math.pi / 2.0, 181)
    verts = np.column_stack([np.r_[0.0, R_MM * np.cos(th)], np.r_[0.0, R_MM * np.sin(th)]])
    ax.add_patch(mpatches.Polygon(verts, closed=True, facecolor='#dbe9f6',
                                  edgecolor='none', zorder=0))
    # fan mesh impression (rings + spokes)
    for frac in (0.25, 0.5, 0.75):
        rr = frac * R_MM
        ax.plot(rr * np.cos(th), rr * np.sin(th), color='0.62', lw=0.5, zorder=1)
        ax.plot([0, rr], [0, 0], color='0.62', lw=0.5, zorder=1)
    for a in np.linspace(0.0, math.pi / 2.0, 7):
        ax.plot([0, R_MM * math.cos(a)], [0, R_MM * math.sin(a)],
                color='0.62', lw=0.5, zorder=1)
    ax.plot(R_MM * np.cos(th), R_MM * np.sin(th), color='#c62828', lw=2.0, zorder=3)
    ax.plot([0, R_MM], [0, 0], color='#1f3a93', lw=2.0, zorder=3)
    ax.plot([0, 0], [0, R_MM], color='#2ca02c', lw=2.0, zorder=3)
    for a in np.linspace(0.15, 1.42, 8):
        x0, y0 = (R_MM + 0.35) * math.cos(a), (R_MM + 0.35) * math.sin(a)
        x1, y1 = (R_MM + 1.05) * math.cos(a), (R_MM + 1.05) * math.sin(a)
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', color='#c62828', lw=1.0))
    fr = R_MM / math.sqrt(2.0)
    ax.text((R_MM + 2.4) * 0.7071, (R_MM + 2.4) * 0.7071, 'convection\n$h$, $T_\\infty$',
            color='#c62828', ha='left', va='center', fontsize=10)
    ax.text(R_MM * 0.5, -0.55, 'equator: zero flux (symmetry)',
            color='#1f3a93', ha='center', va='top', fontsize=9.5)
    ax.text(-0.55, R_MM * 0.52, 'axis of\nrevolution', color='#2ca02c',
            ha='right', va='center', fontsize=9.5)
    ax.text(R_MM * 0.42, R_MM * 0.30, '$T(r, 0) = T_i$ (uniform)', fontsize=9.5)
    probe_r = [0.0, 0.25 * R_MM, 0.5 * R_MM, 0.75 * R_MM, R_MM]
    ax.plot(probe_r, [0.0] * 5, 'o', ms=6, mfc='w', mec='k', mew=1.1,
            zorder=4, label='probe nodes: $r = 0$, 0.25$R$, 0.5$R$, 0.75$R$, $R$')
    ax.annotate('$T_i$ = %g $^\\circ$C, $T_\\infty$ = %g $^\\circ$C' % (TI_C, TINF_C),
                xy=(0.02, 0.02), xycoords='axes fraction', fontsize=9.5, va='bottom')
    ax.set_xlim(-2.4, R_MM + 3.6)
    ax.set_ylim(-1.9, R_MM + 2.35)
    ax.set_aspect('equal')
    ax.axis('off')
    # title drawn INSIDE the data area (an axes title sat at the very top edge of the
    # figure and was cropped); legend moved below it so the two never collide
    ax.text(0.5 * (-2.4 + R_MM + 3.6), R_MM + 2.25,
            'Geometry and boundary conditions\n(axisymmetric quarter section)',
            ha='center', va='top', fontsize=10.5)
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.86), frameon=False)
    add_caption(fig, 'Axisymmetric quarter section of the quenched sphere: convection '
                     '($h$, $T_\\infty$) on the surface $r=R$, zero-flux symmetry on the '
                     'equator and the axis of revolution, probe radii marked.')
    for ext in ('.png', '.pdf'):
        p = os.path.join(fig_dir, 'fig_sphere_geometry' + ext)
        fig.savefig(p)
        out.append(os.path.basename(p))
    plt.close(fig)

    # ---- (2) radial profiles of the exact series ----
    alpha = K_CONDUCT / RHOC_JM3K
    r_m = R_MM / 1000.0
    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=True)
    fos_all = (0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
    vmin, vmax = 0.01, 2.0
    cmap = matplotlib.cm.viridis
    norm = matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax)
    x = np.linspace(0.0, 1.0, 201)
    for ax, (cid, h) in zip(axs, BI_CASES):
        bi = h * (R_MM / 1000.0) / K_CONDUCT
        _, t_end, _, _, _ = case_settings(bi)
        fo_end = alpha * t_end / r_m ** 2          # Fo at t_end (Bergman: Fo = alpha t/ro^2)
        fos = [f for f in fos_all if f <= fo_end]
        for f_v in fos:
            t = f_v * r_m ** 2 / alpha
            T = sphere_exact_T(x * R_MM, np.full_like(x, t), bi, TI_C, TINF_C)
            theta = (T - TINF_C) / (TI_C - TINF_C)
            ax.plot(x, theta, color=cmap(norm(f_v)), lw=1.4)
        ax.set_title('Bi = %g' % bi, pad=6)
        ax.set_xlabel('$r/R$')
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, ls=':', lw=0.5)
    axs[0].set_ylabel(r'$\theta=(T-T_\infty)/(T_i-T_\infty)$')
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                      ax=axs, orientation='vertical', fraction=0.035, pad=0.02)
    cb.set_ticks([f for f in fos_all if f <= vmax])
    cb.set_ticklabels(['%g' % f for f in fos_all if f <= vmax])
    cb.set_label('$Fo=\\alpha t/R^2$')
    add_caption(fig, 'Radial temperature profiles of the exact series solution '
                     '(Bergman et al. (2011), Eq. (5.51a)) at several Fourier numbers '
                     'for Bi = 0.1, 1 and 10.')
    for ext in ('.png', '.pdf'):
        p = os.path.join(fig_dir, 'fig_sphere_profiles' + ext)
        fig.savefig(p)
        out.append(os.path.basename(p))
    plt.close(fig)
    print('Reference figures saved: %s' % ', '.join(out))


# ================================================================
# INVERSE PROBLEM (FEA baseline, tests 2 and 3):
#   Abaqus transient solves inside scipy.optimize.least_squares
#   test 'props': unknown k and rho*c from r025/r050/r075/surface probes (centre withheld)
#   test 'h':     unknown convection coefficient h from surface/near-surface sensors
#   Protocol: milad-zahedi/pinn-vs-fea-kirsch-plate (GitHub), tests 2-3 -- identical
#   noisy measurements for both methods (the PINN side is 2_pinn_sphere.py
#   --inverse-props / --inverse-h), starting guess 40-60% below truth.
# ================================================================
def _inv_noise_tag(noise_pct):
    return ('%g' % noise_pct).replace('.', 'p') + 'pct'


def run_trial_job(job_name, k_si, rhoc_si, h_si, mesh_mm, results_dir, abaqus_dir,
                  this_file):
    """One transient solve with trial parameters (rho fixed, c = rho*c/rho so the deck's
    *DENSITY/*SPECIFIC HEAT pair carries the trial rho*c). Returns {tag: (t, T)} for the
    five probes, or None when the solve or extraction failed."""
    import numpy as np
    rho_si = RHO_KGM3
    c_si = rhoc_si / rho_si
    bi_true = INV_TRUTH['h'] * (R_MM / 1000.0) / INV_TRUTH['k']
    dt, t_end, n_steps, freq, rate = case_settings(bi_true)   # fixed measurement window
    script_dir = os.getcwd()
    with open(PARAMS_FILE, 'w') as f:
        f.write('%.10g\n%.10g\n%.10g\n%.10g\n%.10g\n%.10g\n%.10g\n%.10g\n%.10g\n%s\n%.10g\n%s\n%s\n%s\n'
                % (R_MM, k_si, c_si, rho_si, h_si, TI_C, TINF_C,
                   t_end, dt, job_name, mesh_mm, results_dir, RESULTS_LONG_TRIAL, script_dir))
    build_inp(job_name, mesh_mm, '.', R_MM, k_si, c_si, rho_si, h_si,
              TI_C, TINF_C, dt, t_end, n_steps, freq)
    clean_job_scratch(job_name)
    t0 = time.time()
    try:
        subprocess.call('abaqus job=%s input=%s.inp interactive > %s.run.log 2>&1'
                        % (job_name, job_name, job_name), shell=True)
    except OSError as e_cmd:
        print('  !! could not run the "abaqus" command: %s' % e_cmd)
        print('     run from the Abaqus command window, or check that abaqus.bat is on PATH.')
        return None
    completed, reason = solver_verdict(job_name)
    if not completed:
        print_solver_error(job_name, reason)
        harvest_artifacts(abaqus_dir, job_name)
        return None
    if os.path.exists(EXTRACT_STATUS_FILE):
        try:
            os.remove(EXTRACT_STATUS_FILE)
        except OSError:
            pass
    try:
        subprocess.call('abaqus python %s --extract' % os.path.basename(this_file), shell=True)
    except OSError as e_cmd:
        print('  !! could not run "abaqus python": %s' % e_cmd)
        harvest_artifacts(abaqus_dir, job_name)
        return None
    ext_status, ext_reason = read_extract_status()
    harvest_artifacts(abaqus_dir, job_name)
    jobs = read_long_csv(results_dir, RESULTS_LONG_TRIAL)
    if job_name not in jobs:
        print('  !! extraction failed for %s (status %s: %s)'
              % (job_name, ext_status, ext_reason))
        return None
    out = {}
    for tag, pts in jobs[job_name].items():
        t = np.array([p[0] for p in pts])
        T = np.array([p[2] for p in pts])
        o = np.argsort(t, kind='stable')
        out[tag] = (t[o], T[o])
    print('    solve %s done (%.0f s wall)' % (job_name, time.time() - t0))
    return out


def _inv_residual_factory(test_id, noise_pct, meas_rows, t_meas, mesh_mm,
                          results_dir, abaqus_dir, this_file):
    """residual(x) for scipy.optimize.least_squares with x = log10(trial/truth) per
    parameter; every residual evaluation = one Abaqus transient solve."""
    import numpy as np
    delta_t = TI_C - TINF_C
    tags = INV_SENSOR_SETS[test_id]
    T_meas = {}
    for tag in tags:
        pts = sorted((r for r in meas_rows if r['probe'] == tag), key=lambda r: r['t_s'])
        T_meas[tag] = np.array([p['T_meas_C'] for p in pts])
    state = {'n': 0}

    def residual(x):
        state['n'] += 1
        if test_id == 'props':
            k_si = INV_TRUTH['k'] * 10.0 ** x[0]
            rhoc_si = INV_TRUTH['rhoc'] * 10.0 ** x[1]
            h_si = INV_TRUTH['h']
            print('    eval %02d: k=%.4g W/(m K), rho*c=%.4g J/(m^3 K)'
                  % (state['n'], k_si, rhoc_si))
            job_name = 'invprops_n%s_e%02d' % (_inv_noise_tag(noise_pct), state['n'])
        else:
            k_si = INV_TRUTH['k']
            rhoc_si = INV_TRUTH['rhoc']
            h_si = INV_TRUTH['h'] * 10.0 ** x[0]
            print('    eval %02d: h=%.4g W/(m^2 K)' % (state['n'], h_si))
            job_name = 'invh_n%s_e%02d' % (_inv_noise_tag(noise_pct), state['n'])
        probes = run_trial_job(job_name, k_si, rhoc_si, h_si, mesh_mm,
                               results_dir, abaqus_dir, this_file)
        if probes is None:
            raise RuntimeError('trial solve %s failed' % job_name)
        parts = []
        for tag in tags:
            t_arr, T_arr = probes[tag]
            T_i = np.interp(t_meas, t_arr, T_arr)
            parts.append((T_i - T_meas[tag]) / delta_t)
        return np.concatenate(parts)

    return residual


def _parse_inv_selection():
    """--inv-test props|h|both, --inv-noise all|0,1,5, --max-evals N"""
    def val(flag, default):
        if flag in sys.argv and sys.argv.index(flag) + 1 < len(sys.argv):
            return sys.argv[sys.argv.index(flag) + 1]
        return default
    raw = (val('--inv-test', 'both') or 'both').lower()
    if raw in ('both', 'all'):
        tests = ['props', 'h']
    elif raw in ('props', 'h'):
        tests = [raw]
    else:
        print('!! --inv-test must be props | h | both (got %r)' % raw)
        sys.exit(2)
    raw_n = (val('--inv-noise', 'all') or 'all').strip()
    if raw_n in ('all', ''):
        noises = list(INV_NOISE_PCT)
    else:
        try:
            noises = [float(v) for v in raw_n.split(',')]
        except ValueError:
            print('!! --inv-noise must be "all" or a comma list like 0,1,5')
            sys.exit(2)
        bad = [v for v in noises if v not in INV_NOISE_PCT]
        if bad:
            print('!! noise level(s) %s not among %s' % (bad, list(INV_NOISE_PCT)))
            sys.exit(2)
    try:
        max_evals = int(val('--max-evals', '30'))
    except ValueError:
        print('!! --max-evals must be an integer')
        sys.exit(2)
    return tests, noises, max_evals


def run_inverse_fea():
    import numpy as np
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    results_dir = os.path.join(script_dir, 'Results')
    abaqus_dir = os.path.join(script_dir, 'Abaqus')
    ensure_dir(results_dir)
    ensure_dir(abaqus_dir)
    ensure_dir(os.path.join(script_dir, 'Figures'))
    this_file = os.path.abspath(__file__)
    try:
        from scipy.optimize import least_squares
    except ImportError:
        print('!! scipy is required for the FEA baseline:  pip install scipy')
        sys.exit(2)
    tests, noises, max_evals = _parse_inv_selection()
    bi_true = INV_TRUTH['h'] * (R_MM / 1000.0) / INV_TRUTH['k']
    print('===== INVERSE PROBLEM: FEA baseline (Abaqus inside scipy least_squares) =====')
    print('Protocol (milad-zahedi/pinn-vs-fea-kirsch-plate, GitHub, tests 2-3): both')
    print('methods fit the SAME synthetic measurements = exact series with the TRUE')
    print('parameters + Gaussian noise; PINN side: 2_pinn_sphere.py --inverse-props/--inverse-h.')
    print('Truth (parameters that generated the data): k = %g W/(m K), rho*c = %.4g J/(m^3 K),'
          % (INV_TRUTH['k'], INV_TRUTH['rhoc']))
    print('h = %g W/(m^2 K) -> Bi = %g (case %s)' % (INV_TRUTH['h'], bi_true, INV_CASE_ID))
    print('Starting guess: k = %g, rho*c = %.4g, h = %g (50-60%% below truth);'
          % (INV_GUESS['k'], INV_GUESS['rhoc'], INV_GUESS['h']))
    print('bounds trial/truth in [%g, %g].' % INV_PARAM_BOUNDS)
    print('Sensors (%d times per probe, 0..%.2f s): props = %s (centre withheld);'
          % (N_SENSOR_TIMES, inv_t_end(), '/'.join(INV_SENSOR_SETS['props'])))
    print('           h = %s (centre withheld). Noise sigma = pct/100 * (Ti-Tinf) = %g K.'
          % ('/'.join(INV_SENSOR_SETS['h']), TI_C - TINF_C))
    print('Each residual evaluation = one Abaqus transient solve (mesh %.4g mm);'
          % DEFAULT_SEED_MM)
    print('up to %d solves per fit -- narrow scope with --inv-test / --inv-noise.' % max_evals)
    meas_path, all_meas = write_measurements(results_dir)
    print('Measurements written: %s' % meas_path)
    delta_t = TI_C - TINF_C
    rows = []
    for test_id in tests:
        for noise_pct in noises:
            meas = [r for r in all_meas
                    if r['test_id'] == test_id and abs(r['noise_pct'] - noise_pct) < 1e-9]
            times = sorted(set(round(r['t_s'], 9) for r in meas))
            t_meas = np.array(times)
            names = ('k', 'rhoc') if test_id == 'props' else ('h',)
            x0 = np.array([math.log10(INV_GUESS[n] / INV_TRUTH[n]) for n in names])
            lo, hi = math.log10(INV_PARAM_BOUNDS[0]), math.log10(INV_PARAM_BOUNDS[1])
            bounds = ([lo] * len(names), [hi] * len(names))
            print('')
            print('--- test %s, noise %g%% (sigma = %.2f K), %d measurements, guess %s = %s ---'
                  % (test_id, noise_pct, noise_pct / 100.0 * delta_t, len(meas),
                     '/'.join(names), ', '.join('%g' % INV_GUESS[n] for n in names)))
            residual = _inv_residual_factory(test_id, noise_pct, meas, t_meas,
                                             DEFAULT_SEED_MM, results_dir, abaqus_dir,
                                             this_file)
            t0 = time.time()
            status, sol = 'done', None
            try:
                sol = least_squares(residual, x0, bounds=bounds, diff_step=1e-2,
                                    max_nfev=max_evals)
            except RuntimeError as e_fail:
                print('  !! fit aborted: %s' % e_fail)
                status = 'solver_error'
            wall = time.time() - t0
            if sol is not None:
                # sol.status > 0 = a convergence tolerance was met; 0 = max_nfev cap
                if sol.status <= 0:
                    status = 'max_evals'
            if sol is not None:
                vals = {n: INV_TRUTH[n] * 10.0 ** xv for n, xv in zip(names, sol.x)}
                if test_id == 'props':
                    print('  identified: k = %.4g W/(m K) (%+.2f%%), rho*c = %.4g J/(m^3 K) (%+.2f%%)'
                          % (vals['k'], 100.0 * (vals['k'] / INV_TRUTH['k'] - 1.0),
                             vals['rhoc'], 100.0 * (vals['rhoc'] / INV_TRUTH['rhoc'] - 1.0)))
                else:
                    print('  identified: h = %.4g W/(m^2 K) (%+.2f%%)'
                          % (vals['h'], 100.0 * (vals['h'] / INV_TRUTH['h'] - 1.0)))
                print('  solves = %d, residual cost = %.4g, wall = %.0f s'
                      % (sol.nfev, sol.cost, wall))
            for n in names:
                rows.append(dict(
                    test_id=test_id, noise_pct=noise_pct, param=n,
                    truth=INV_TRUTH[n], guess=INV_GUESS[n],
                    identified=(INV_TRUTH[n] * 10.0 ** sol.x[names.index(n)])
                    if sol is not None else float('nan'),
                    n_solves=(sol.nfev if sol is not None else 0),
                    wall_time_s=wall, status=status))
    path = os.path.join(results_dir, RESULTS_INVERSE_FEA)
    with open(path, 'w') as f:
        w = csv.writer(f)
        w.writerow(['test_id', 'noise_pct', 'param', 'truth', 'guess', 'identified',
                    'err_pct', 'n_solves', 'wall_time_s', 'status'])
        for r in rows:
            err = ('%.3f' % (100.0 * (r['identified'] / r['truth'] - 1.0))
                   if r['status'] == 'done' else '')
            w.writerow([r['test_id'], '%g' % r['noise_pct'], r['param'],
                        '%.6g' % r['truth'], '%.6g' % r['guess'],
                        '%.6g' % r['identified'], err, r['n_solves'],
                        '%.0f' % r['wall_time_s'], r['status']])
    print('')
    print('===== FEA INVERSE COMPLETE =====')
    print('  %-8s %-7s %-6s %-12s %-12s %-8s' % ('test', 'noise%', 'param', 'truth',
                                                 'identified', 'err%'))
    for r in rows:
        err = ('%+.2f' % (100.0 * (r['identified'] / r['truth'] - 1.0))
               if r['status'] == 'done' else r['status'])
        print('  %-8s %-7g %-6s %-12.4g %-12.4g %-8s'
              % (r['test_id'], r['noise_pct'], r['param'], r['truth'],
                 r['identified'], err))
    print('table: %s' % path)
    print('every trial solve is logged in Results/%s (job names invprops_*/invh_*)'
          % RESULTS_SUMMARY)


def run_sensors():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    results_dir = os.path.join(script_dir, 'Results')
    ensure_dir(results_dir)
    bi_true = INV_TRUTH['h'] * (R_MM / 1000.0) / INV_TRUTH['k']
    print('===== SENSOR DATA: synthetic measurements for the inverse tests =====')
    print('Measurements = exact series (Bergman et al. (2011), Eq. (5.51a-c)) with the')
    print('TRUE parameters + Gaussian noise. Truth: k = %g W/(m K), rho*c = %.4g J/(m^3 K),'
          % (INV_TRUTH['k'], INV_TRUTH['rhoc']))
    print('h = %g W/(m^2 K) -> Bi = %g. Noise 0/1/5%% of (Ti - Tinf) = %g K; window 0..%.2f s;'
          % (INV_TRUTH['h'], bi_true, TI_C - TINF_C, inv_t_end()))
    print('%d times per probe. Props test sensors (centre withheld): %s; h test sensors'
          % (N_SENSOR_TIMES, ', '.join(INV_SENSOR_SETS['props'])))
    print('(centre withheld): %s.' % ', '.join(INV_SENSOR_SETS['h']))
    path, rows = write_measurements(results_dir)
    counts = {}
    for r in rows:
        key = (r['test_id'], r['noise_pct'])
        counts[key] = counts.get(key, 0) + 1
    for key in sorted(counts):
        print('  test %s, noise %g%%: %d measurements' % (key[0], key[1], counts[key]))
    print('Data written: %s (2_pinn_sphere.py reads this same file)' % path)


# ================================================================
# SELFTEST (no Abaqus needed): exact-solution checks + synthetic
# post-processing + deck verification, all into Results/ and Figures/
# ================================================================
def _selftest_deck(script_dir):
    """SELFTEST part 3: build the keyword deck for the default seed and verify, WITHOUT
    Abaqus: positive element areas, arc faces on the sphere surface, exact probe radii,
    and the deck keyword lines."""
    print('\n===== SELFTEST part 3: keyword deck + fan mesh =====')
    h = dict(BI_CASES)[MESH_STUDY_CASE]
    bi = h * (R_MM / 1000.0) / K_CONDUCT
    dt, t_end, n_steps, freq, rate = case_settings(bi)
    d = os.path.join(script_dir, 'Results')
    ensure_dir(d)
    info = build_inp('sphere_inp_selftest', DEFAULT_SEED_MM, d, R_MM, K_CONDUCT, C_JKGK,
                     RHO_KGM3, h, TI_C, TINF_C, dt, t_end, n_steps, freq)
    ok = []
    nodes = {}
    tris = []
    quads_body, quads_arc = [], []
    mode = None
    with open(info['out_path'], 'r') as f:
        for raw in f:
            ln = raw.strip()
            up = ln.upper()
            if up.startswith('*'):
                if up.startswith('*NODE FILE'):
                    mode = None          # an output request inside the step, NOT a node block
                elif up.startswith('*NODE'):
                    mode = 'node'
                elif 'DCAX3' in up:
                    mode = 'tri'
                elif 'DCAX4' in up:
                    mode = 'arc' if 'EARC' in up else 'body'
                else:
                    mode = None
                continue
            if not ln:
                continue
            parts = [p.strip() for p in ln.split(',')]
            if mode == 'node':
                nodes[int(parts[0])] = (float(parts[1]), float(parts[2]))
            elif mode == 'tri':
                tris.append([int(p) for p in parts[1:]])
            elif mode == 'body':
                quads_body.append([int(p) for p in parts[1:]])
            elif mode == 'arc':
                quads_arc.append([int(p) for p in parts[1:]])

    def area(poly):
        acc = 0.0
        for i in range(len(poly)):
            x1, y1 = nodes[poly[i]]
            x2, y2 = nodes[poly[(i + 1) % len(poly)]]
            acc += x1 * y2 - x2 * y1
        return 0.5 * acc

    good = (len(nodes) == info['n_nodes'] and len(tris) == info['n_tri']
            and len(quads_body) == info['n_quad'] and len(quads_arc) == info['n_arc'])
    ok.append(good)
    print('  counts (nodes/tris/body/arc): deck %d/%d/%d/%d vs builder %d/%d/%d/%d -> %s'
          % (len(nodes), len(tris), len(quads_body), len(quads_arc),
             info['n_nodes'], info['n_tri'], info['n_quad'], info['n_arc'],
             'PASS' if good else 'FAIL'))
    bad_dom = 0
    for (x, y) in nodes.values():
        if x < -1e-9 or y < -1e-9 or x * x + y * y > R_MM * R_MM * (1.0 + 1e-9):
            bad_dom += 1
    ok.append(bad_dom == 0)
    print('  node domain violations (r<0 / z<0 / outside sphere): %d -> %s'
          % (bad_dom, 'PASS' if bad_dom == 0 else 'FAIL'))
    bad_area = 0
    for poly in tris:
        if area(poly) <= 0.0:
            bad_area += 1
    for poly in quads_body + quads_arc:
        if area(poly) <= 0.0:
            bad_area += 1
    ok.append(bad_area == 0)
    print('  non-positive-area elements: %d -> %s' % (bad_area, 'PASS' if bad_area == 0 else 'FAIL'))
    targets = [('center', 0.0), ('r025', 0.25), ('r050', 0.5), ('r075', 0.75), ('surface', 1.0)]
    lbl_bad = 0
    for tag, frac in targets:
        want = frac * R_MM
        got = min(nodes.items(), key=lambda kv: abs(kv[1][0] - want) + abs(kv[1][1]))
        if abs(got[1][0] - want) > 1e-9 * R_MM or abs(got[1][1]) > 1e-9 * R_MM:
            lbl_bad += 1
            print('    probe %s: wanted r=%.6g, nearest node %d at (%.10g, %.10g)'
                  % (tag, want, got[0], got[1][0], got[1][1]))
    ok.append(lbl_bad == 0)
    print('  probe nodes exact at r/R = 0, .25, .5, .75, 1 on z=0: %s'
          % ('PASS' if lbl_bad == 0 else 'FAIL'))
    bad_face = 0
    for poly in quads_arc:
        for lbl in (poly[1], poly[2]):
            x, y = nodes[lbl]
            if abs(x * x + y * y - R_MM * R_MM) > 1e-6 * R_MM * R_MM:
                bad_face += 1
    ok.append(bad_face == 0)
    print('  S2 edges of film quads off the sphere surface: %d -> %s'
          % (bad_face, 'PASS' if bad_face == 0 else 'FAIL'))
    text = open(info['out_path'], 'r').read()
    checks = [('*HEAT TRANSFER' in text), ('*SFILM' in text),
              ('SOARC, F, %.6g, ' % TINF_C) in text,
              ('*STEP, INC=%d' % info['inc']) in text,
              ('*NODE FILE, FREQUENCY=%d' % freq) in text,
              ('NALL, %.6g' % TI_C) in text,
              ('EARC, S2' in text)]
    ok.extend(checks)
    print('  deck keywords (HEAT TRANSFER/SFILM/INC/FREQUENCY/IC/surface): -> %s'
          % ('PASS' if all(checks) else 'FAIL'))
    print('  deck kept for inspection: %s' % info['out_path'])
    return all(ok)


def run_selftest():
    import numpy as np
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    results_dir = os.path.join(script_dir, 'Results')
    fig_dir = os.path.join(script_dir, 'Figures')
    ensure_dir(results_dir)
    ensure_dir(fig_dir)
    print('===== SELFTEST part 1: exact-solution checks =====')
    print('  (reference: Bergman, Lavine, Incropera & DeWitt (2011), Table 5.1, sphere columns;\n'
          '   Carslaw & Jaeger (1959), Sec. 9.4)')
    ok = []
    # (1) eigenvalues + C1 vs Bergman Table 5.1 (sphere)
    for bi_t, (z_t, c_t) in {0.05: (0.3854, 1.0149), 0.10: (0.5423, 1.0298)}.items():
        z1 = float(sphere_eigenvalues(bi_t, 1)[0])
        c1 = float(sphere_coefficients(np.array([z1]))[0])
        good = abs(z1 - z_t) < 5e-4 and abs(c1 - c_t) < 5e-4
        ok.append(good)
        print('  Bergman (2011) Table 5.1, sphere, Bi=%.2f: zeta1=%.4f (book %.4f)  '
              'C1=%.4f (book %.4f) -> %s'
              % (bi_t, z1, z_t, c1, c_t, 'PASS' if good else 'FAIL'))
    # (2) IC / (3) Robin BC / (4) PDE residual / (5) energy balance / (6) one-term
    h = 500.0
    bi = h * (R_MM / 1000.0) / K_CONDUCT
    alpha = K_CONDUCT / RHOC_JM3K
    R_m = R_MM / 1000.0
    r_probe = np.array([0.25, 0.5, 0.75, 0.999]) * R_MM
    ic_err = float(np.max(np.abs(sphere_exact_T(r_probe, 0.0, bi, TI_C, TINF_C) - TI_C) / TI_C))
    ok.append(ic_err < 0.01)
    print('  initial condition T(r, 0) = Ti: max residual = %.2e -> %s'
          % (ic_err, 'PASS' if ic_err < 0.01 else 'FAIL'))
    d = 1e-7 * R_MM
    bc_err = 0.0
    for t in (0.5, 5.0, 20.0, 60.0, 200.0):
        Ts = float(sphere_exact_T(R_MM, t, bi, TI_C, TINF_C))
        dTdr = (float(sphere_exact_T(R_MM - d, t, bi, TI_C, TINF_C)) -
                float(sphere_exact_T(R_MM - 2 * d, t, bi, TI_C, TINF_C))) / d   # K/mm
        lhs = -K_CONDUCT * dTdr * 1000.0                   # W/m^2 (K/mm -> K/m is *1000)
        rhs = h * (Ts - TINF_C)
        bc_err = max(bc_err, abs(lhs - rhs) / h / (TI_C - TINF_C))
    ok.append(bc_err < 1e-4)
    print('  Robin BC -k*dT/dr = h*(Ts-Tinf) at r=R: max residual = %.2e -> %s'
          % (bc_err, 'PASS' if bc_err < 1e-4 else 'FAIL'))
    rng = np.random.default_rng(7)
    pde_err = 0.0
    dr_mm, dt_ = 2e-3 * R_MM, 0.02
    for _ in range(8):
        x = rng.uniform(0.15, 0.85); t = rng.uniform(2.0, 150.0)
        r = x * R_MM
        dTdt = (float(sphere_exact_T(r, t + dt_, bi, TI_C, TINF_C)) -
                float(sphere_exact_T(r, t - dt_, bi, TI_C, TINF_C))) / (2 * dt_)
        h_ = 2e-3 * R_MM
        def Tp(rr):
            return (float(sphere_exact_T(rr + h_, t, bi, TI_C, TINF_C)) -
                    float(sphere_exact_T(rr - h_, t, bi, TI_C, TINF_C))) / (2 * h_)  # K/mm
        g = lambda rr: rr ** 2 * Tp(rr)
        lap = (g(r + dr_mm) - g(r - dr_mm)) / (2 * dr_mm) / r ** 2            # K/mm^2
        lap_SI = lap * 1e6                                                    # K/m^2
        scale = alpha * (TI_C - TINF_C) / R_m ** 2
        pde_err = max(pde_err, abs(dTdt - alpha * lap_SI) / scale)
    ok.append(pde_err < 5e-4)
    print('  PDE residual dT/dt = alpha*(2/r*dT/dr + d2T/dr2): max = %.2e -> %s'
          % (pde_err, 'PASS' if pde_err < 5e-4 else 'FAIL'))
    xs = np.linspace(0, 1, 2000)
    def theta_bar(t):
        th = (sphere_exact_T(xs * R_MM, t, bi, TI_C, TINF_C) - TINF_C) / (TI_C - TINF_C)
        return 3.0 * _trapz(xs ** 2 * th, xs)
    t1, t2 = 10.0, 100.0
    ts = np.linspace(t1, t2, 4000)
    flux = 3.0 * bi * np.array([(float(sphere_exact_T(R_MM, t, bi, TI_C, TINF_C)) - TINF_C)
                                / (TI_C - TINF_C) for t in ts])
    eb = abs((theta_bar(t2) - theta_bar(t1)) + _trapz(flux, alpha * ts / R_m ** 2)) \
         / abs(theta_bar(t2) - theta_bar(t1))
    ok.append(eb < 0.01)
    print('  energy balance d(mean theta)/dFo = -3*Bi*theta_s: error = %.2e -> %s'
          % (eb, 'PASS' if eb < 0.01 else 'FAIL'))
    zeta1 = float(sphere_eigenvalues(bi, 1)[0])
    c1 = float(sphere_coefficients(np.array([zeta1]))[0])
    for fo_t in (0.2, 0.5, 1.0):
        t = fo_t * R_m ** 2 / alpha
        full = float(sphere_exact_T(0.0, t, bi, TI_C, TINF_C))
        one = TINF_C + (TI_C - TINF_C) * c1 * math.exp(-zeta1 ** 2 * fo_t)
        d = abs(full - one) / full
        thr = 0.05 if fo_t < 0.3 else 0.015
        ok.append(d < thr)
        print('  one-term approx (Bergman Eq. 5.53a, Fo=%.1f): diff=%.2e -> %s'
              % (fo_t, d, 'PASS' if d < thr else 'FAIL'))
    if not all(ok):
        print('SELFTEST part 1 FAILED -- do not run the FEA before this is green.')
        sys.exit(1)

    print('\n===== SELFTEST part 2: post-processing chain on synthetic data =====')
    h_mid = dict(BI_CASES)[MESH_STUDY_CASE]
    bi = h_mid * (R_MM / 1000.0) / K_CONDUCT
    dt, t_end, n_steps, freq, rate = case_settings(bi)
    job_name = 'selftest_%s_m%s' % (MESH_STUDY_CASE, str(DEFAULT_SEED_MM).replace('.', 'p'))
    n_frames = n_steps // freq + 1
    times = np.linspace(0.0, t_end, n_frames)
    rng = np.random.default_rng(1)
    path = os.path.join(results_dir, RESULTS_LONG_SELFTEST)
    with open(path, 'w') as f:
        w = csv.writer(f)
        w.writerow(['job_name', 'case_id', 'bi', 'mesh_mm', 'R_mm', 'k', 'c', 'rho', 'h',
                    'Ti', 'Tinf', 'dt_s', 't_end_s', 'probe', 'node_label', 'r_mm', 't_s', 'T_C'])
        for tag, frac in [('center', 0.0), ('r025', 0.25), ('r050', 0.5),
                          ('r075', 0.75), ('surface', 1.0)]:
            r_mm = frac * R_MM
            Tex = sphere_exact_T(np.full(times.shape, r_mm), times, bi, TI_C, TINF_C)
            Tsyn = Tex + rng.normal(0.0, 0.002 * (TI_C - TINF_C), times.shape)
            for k in range(n_frames):
                w.writerow([job_name, MESH_STUDY_CASE, bi, DEFAULT_SEED_MM, R_MM, K_CONDUCT,
                            C_JKGK, RHO_KGM3, h_mid, TI_C, TINF_C, dt, t_end, tag, -1,
                            r_mm, '%.6g' % times[k], '%.4f' % Tsyn[k]])
    print('  synthetic job written: %s (%d frames x 5 probes, noise 0.2%% of Ti-Tinf)'
          % (job_name, n_frames))
    rows = validate_and_report(results_dir, RESULTS_LONG_SELFTEST, RESULTS_VALIDATION_SELFTEST)
    make_figures(results_dir, fig_dir, RESULTS_LONG_SELFTEST, suffix='_selftest')
    exp = 0.002 * 2.93            # expected max |N(0, 0.002*dtT)| over ~300 samples ~ 2.93 sigma
    got = rows[0]['max_err_norm'] if rows else float('nan')
    good = abs(got - exp) < 0.35 * exp
    print('  expected max|err| ~ %.3f%% (noise floor, 2.93 sigma), got %.3f%% -> %s'
          % (100 * exp, 100 * got, 'PASS' if good else 'FAIL'))

    deck_ok = _selftest_deck(script_dir)

    print('\n===== SELFTEST part 4: inverse baseline machinery (no Abaqus) =====')
    try:
        from scipy.optimize import least_squares
        has_scipy = True
    except ImportError:
        has_scipy = False
        print('  scipy missing -- inverse machinery check skipped (pip install scipy)')
    if has_scipy:
        def _exact_T_trial(r_mm, t_s, bi, alpha, ti_c, tinf_c):
            """sphere_exact_T with a trial diffusivity (inverse selftest only); same
            truncated series as Bergman et al. (2011), Eq. (5.51a)."""
            zeta = sphere_eigenvalues(bi, SERIES_TERMS)
            cn = sphere_coefficients(zeta)
            x = np.asarray(r_mm, float) / R_MM
            fo = alpha * np.asarray(t_s, float) / (R_MM / 1000.0) ** 2
            x, fo = np.broadcast_arrays(x, fo)
            out = np.zeros(x.shape, float)
            for i in range(SERIES_TERMS):
                out += cn[i] * np.sinc(zeta[i] * x / math.pi) * np.exp(-zeta[i] ** 2 * fo)
            theta = np.where(fo < 1e-12, 1.0, out)
            return tinf_c + (ti_c - tinf_c) * theta
        rng4 = np.random.default_rng(23)
        times4 = np.linspace(0.0, inv_t_end(), 30)
        bi4 = INV_TRUTH['h'] * (R_MM / 1000.0) / INV_TRUTH['k']
        alpha4 = INV_TRUTH['k'] / INV_TRUTH['rhoc']
        r4 = {'center': 0.0, 'r025': 0.25 * R_MM, 'r050': 0.5 * R_MM,
              'r075': 0.75 * R_MM, 'surface': R_MM}
        meas4 = {}
        for tg in INV_SENSOR_SETS['props']:
            T4 = _exact_T_trial(np.full(times4.shape, r4[tg]), times4, bi4, alpha4,
                                TI_C, TINF_C)
            meas4[tg] = T4 + rng4.normal(0.0, 0.001 * (TI_C - TINF_C), times4.shape)

        def res4(x):
            k_t = INV_TRUTH['k'] * 10.0 ** x[0]
            rhoc_t = INV_TRUTH['rhoc'] * 10.0 ** x[1]
            bi_t = INV_TRUTH['h'] * (R_MM / 1000.0) / k_t
            parts = []
            for tg in INV_SENSOR_SETS['props']:
                Tt = _exact_T_trial(np.full(times4.shape, r4[tg]), times4, bi_t,
                                    k_t / rhoc_t, TI_C, TINF_C)
                parts.append((Tt - meas4[tg]) / (TI_C - TINF_C))
            return np.concatenate(parts)
        x0_4 = np.array([math.log10(INV_GUESS['k'] / INV_TRUTH['k']),
                         math.log10(INV_GUESS['rhoc'] / INV_TRUTH['rhoc'])])
        lo4, hi4 = math.log10(INV_PARAM_BOUNDS[0]), math.log10(INV_PARAM_BOUNDS[1])
        sol4 = least_squares(res4, x0_4, bounds=([lo4, lo4], [hi4, hi4]),
                             diff_step=1e-2, max_nfev=60)
        k_id = INV_TRUTH['k'] * 10.0 ** sol4.x[0]
        rhoc_id = INV_TRUTH['rhoc'] * 10.0 ** sol4.x[1]
        ek = 100.0 * (k_id / INV_TRUTH['k'] - 1.0)
        erc = 100.0 * (rhoc_id / INV_TRUTH['rhoc'] - 1.0)
        inv_ok = abs(ek) < 5.0 and abs(erc) < 5.0
        ok.append(inv_ok)
        print('  synthetic 2-parameter inversion (exact data + 0.1%% noise): k err %+.2f%%, '
              'rho*c err %+.2f%% (%d evaluations) -> %s'
              % (ek, erc, sol4.nfev, 'PASS' if inv_ok else 'FAIL'))

    make_reference_figures(fig_dir)

    verdict = all(ok) and good and deck_ok
    print('\n===== SELFTEST %s =====' % ('PASSED' if verdict else 'FAILED'))
    if not verdict:
        sys.exit(1)


# ================================================================
# --EXTRACT MODE (runs under `abaqus python <this file> --extract`;
# abaqus python is Python 2.7 -- stdlib only, no numpy, no f-strings here)
# ================================================================
def run_abaqus_extract():
    """Run the extraction; any exception prints a loud EXTRACT ERROR block with the
    traceback and exits 1. The outcome is also written to the sentinel file
    sphere_extract_status.txt (abaqus.bat swallows the child exit code)."""
    _write_extract_status('FAILED', 'extraction did not finish')
    try:
        _run_abaqus_extract_inner()
    except SystemExit:
        raise
    except Exception:
        import traceback
        try:
            _write_extract_status('FAILED',
                                  traceback.format_exc().strip().splitlines()[-1][:200])
        except Exception:
            pass
        print('')
        print('==============================================================+')
        print('EXTRACT ERROR: the ODB extraction failed -- traceback follows:')
        traceback.print_exc()
        print('Fix the reason above and re-run the pipeline (jobs already marked OK')
        print('in Results/%s are skipped automatically on resume).' % RESULTS_SUMMARY)
        print('==============================================================+')
        sys.exit(1)
    _write_extract_status('OK')


def _run_abaqus_extract_inner():
    """Read run_params.txt, open <job>.odb with odbAccess, extract T(r,t) at the five
    probe nodes on the z=0 symmetry line, REPLACE this job's rows in the long CSV and
    write one summary row with status OK. Nothing belonging to the ODB is touched
    after odb.close()."""
    try:
        from odbAccess import openOdb
    except ImportError:
        print('--extract must run under "abaqus python" (odbAccess is missing here).')
        sys.exit(1)
    t0 = time.time()
    if not os.path.exists(PARAMS_FILE):
        raise RuntimeError(
            "\n\n=====================================================\n"
            "Could not find '%s' in this folder: %s\n\n"
            "Do not run --extract by hand -- it is called by the driver:\n"
            "  python 1_thermal_sphere_pipeline.py\n"
            "(the driver writes run_params.txt before every job)\n"
            "=====================================================\n" % (PARAMS_FILE, os.getcwd())
        )
    with open(PARAMS_FILE, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    if len(lines) < 13:
        raise RuntimeError("run_params.txt needs 14 lines, found %d: %r"
                           % (len(lines), lines))
    R_mm, k_si, c_si, rho_si, h_si, ti_c, tinf_c, t_end, dt = [float(x) for x in lines[0:9]]
    job_name = lines[9]
    mesh_mm = float(lines[10])
    results_dir = lines[11]
    long_basename = lines[12]
    odb_dir = lines[13] if len(lines) > 13 else os.getcwd()
    bi = h_si * (R_mm / 1000.0) / k_si
    n_steps = max(1, int(round(t_end / dt)))
    freq = max(1, int(round(n_steps / float(N_OUT_FRAMES))))
    case_id = job_name.split('_')[1]

    odb_path = os.path.join(odb_dir, job_name + '.odb')
    if not os.path.exists(odb_path):
        raise RuntimeError(
            'no ODB at %s -- the solver produced none. Extraction only runs after a '
            'completed solve, so this means the ODB disappeared after the solver step '
            '(disk full? antivirus?) or run_params.txt points at the wrong directory.'
            % odb_path)
    odb = openOdb(odb_path, readOnly=True)
    inst = None
    inst_names = []
    for key in odb.rootAssembly.instances.keys():
        cand = odb.rootAssembly.instances[key]
        inst_names.append(key)
        try:
            n_cand = len(cand.nodes)
        except Exception:
            n_cand = 0
        if n_cand > 0:
            inst = cand
            break
    if inst is None:
        odb.close()
        raise RuntimeError(
            'no part instance with nodes found in %s (%d bytes; instances=%r; steps=%r) -- '
            'an ODB like this is the stub left behind when the solver dies before writing '
            'the model data; the real solver error is in Abaqus/%s.msg / .run.log'
            % (odb_path, os.path.getsize(odb_path), inst_names,
               list(odb.steps.keys()), job_name))
    n_elem = len(inst.elements)
    n_nodes = len(inst.nodes)
    if n_elem <= 0 or n_nodes <= 0:
        odb.close()
        raise RuntimeError('empty instance in the ODB (%d elements, %d nodes)' % (n_elem, n_nodes))
    snames = list(odb.steps.keys())
    step = odb.steps[snames[-1]]
    frames = step.frames
    if len(frames) < 6:
        odb.close()
        raise RuntimeError('only %d frames written -- unexpected for n_steps=%d, freq=%d'
                           % (len(frames), n_steps, freq))
    t_first_frame = float(frames[0].frameValue)
    n_frames = len(frames)

    def nt_field(fr):
        fo = fr.fieldOutputs
        keys = fo.keys()
        if 'NT11' in keys:
            return fo['NT11']
        if 'NT' in keys:
            return fo['NT']
        raise RuntimeError('no NT11/NT field in the frame at t=%g' % fr.frameValue)

    # ---- probe nodes on the z=0 symmetry line (exact radii by mesh construction) ----
    tol = 1e-6 * R_mm
    bottom = []
    for nd in inst.nodes:
        x, y = nd.coordinates[0], nd.coordinates[1]
        if abs(y) < tol:
            bottom.append((nd.label, x))
    bottom.sort(key=lambda tn: tn[1])
    if len(bottom) < 5 or bottom[0][1] > 0.01 * R_mm or bottom[-1][1] < 0.99 * R_mm:
        odb.close()
        raise RuntimeError('symmetry-line nodes not found as expected '
                           '(%d line nodes, r span %.4g..%.4g mm) -- the deck was not built '
                           'by this pipeline?' % (len(bottom),
                                                  bottom[0][1] if bottom else -1,
                                                  bottom[-1][1] if bottom else -1))
    probes = [('center', bottom[0][0], bottom[0][1])]
    for tag, frac in zip(PROBE_TAGS, PROBE_FRACTIONS):
        target = frac * R_mm
        lbl, r_actual = min(bottom, key=lambda tn: abs(tn[1] - target))
        if abs(r_actual - target) > 1e-6 * R_mm:
            odb.close()
            raise RuntimeError('probe %s: no node exactly at r=%.6g mm (nearest %.6g) -- '
                               'the fan mesh guard nr%%4 is broken' % (tag, target, r_actual))
        probes.append((tag, lbl, r_actual))
    probes.append(('surface', bottom[-1][0], bottom[-1][1]))
    probe_labels = set(tn[1] for tn in probes)
    print('  probes: %s' % ', '.join(['%s: node %d @ r=%.4g mm' % (tg, lb, rr)
                                      for tg, lb, rr in probes]))

    csv_path = os.path.join(results_dir, long_basename)
    drop_job_rows_from_csv(csv_path, job_name)
    has_header = False
    if os.path.exists(csv_path):
        with open(csv_path, 'r') as f:
            first = f.readline()
        has_header = first.split(',')[0].strip() == 'job_name'
    new_file = not has_header
    n_rows = 0
    t_center_first, t_center_last = None, None
    with open(csv_path, 'a') as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(['job_name', 'case_id', 'bi', 'mesh_mm', 'R_mm', 'k', 'c', 'rho', 'h',
                        'Ti', 'Tinf', 'dt_s', 't_end_s', 'probe', 'node_label',
                        'r_mm', 't_s', 'T_C'])
        for fr in frames:
            t_s = fr.frameValue
            nt = nt_field(fr)
            temp_by_label = {}
            for v in nt.values:
                lbl = v.nodeLabel
                if lbl in probe_labels:
                    temp_by_label[lbl] = v.data
            for tag, lbl, r_actual in probes:
                if lbl not in temp_by_label:
                    continue
                T = temp_by_label[lbl]
                if tag == 'center':
                    if t_center_first is None:
                        t_center_first = T
                    t_center_last = T
                w.writerow([job_name, case_id, '%.6g' % bi, '%.6g' % mesh_mm,
                            '%.6g' % R_mm, '%.6g' % k_si, '%.6g' % c_si, '%.6g' % rho_si,
                            '%.6g' % h_si, '%.6g' % ti_c, '%.6g' % tinf_c,
                            '%.6g' % dt, '%.6g' % t_end, tag, lbl,
                            '%.6g' % r_actual, '%.6g' % t_s, '%.6f' % T])
                n_rows += 1
    odb.close()

    # ---- loud sanity checks (plain floats only -- nothing from the ODB after close) ----
    if t_center_first is None or t_center_last is None:
        raise RuntimeError('the centre probe appeared in no frame -- probe labels do not '
                           'match the ODB nodes (see the probe list printed above)')
    if t_first_frame < 0.5 * dt and abs(t_center_first - ti_c) > 2.0:
        raise RuntimeError('frame-0 centre temperature is %.2f C, expected %.2f C -- '
                           'the initial condition did NOT apply (check *INITIAL CONDITIONS '
                           'in the deck)' % (t_center_first, ti_c))
    if t_center_last > ti_c - 0.9 * (ti_c - tinf_c):
        raise RuntimeError('the sphere barely cooled (final centre %.1f C) -- check the step '
                           'time or the film condition' % t_center_last)

    append_summary_row(os.path.join(results_dir, RESULTS_SUMMARY), None,
                       dict(job_name=job_name, case_id=case_id, bi='%.6g' % bi,
                            h_w_m2k='%.6g' % h_si, mesh_mm='%.6g' % mesh_mm,
                            dt_s='%.6g' % dt, t_end_s='%.6g' % t_end, n_steps=n_steps,
                            n_elements=n_elem, n_nodes=n_nodes,
                            n_frames=n_frames,
                            wall_time_s='%.0f' % (time.time() - t0), status='OK'))
    print('  OK: %s | %d elements, %d nodes, %d frames, %d CSV rows, %.0f s'
          % (job_name, n_elem, n_nodes, n_frames, n_rows, time.time() - t0))


# ================================================================
# DISPATCH
# ================================================================
# flag-like arguments pasted from chat/PDF often arrive with an en/em dash instead
# of two hyphens; normalise flag tokens only, real paths are never touched
def _normalize_dash_args(argv):
    known = ('selftest', 'mesh-study', 'figs-only', 'extract', 'sensors', 'inverse')
    out, changed = [], []
    for a in argv:
        b = a
        rest = None
        if a and a[0] != '-' and not a[0].isalnum():
            j = 0
            while j < len(a) and not a[j].isalnum():
                j += 1
            rest = a[j:]
        elif a.startswith('-') and not a.startswith('--'):
            rest = a[1:]
        if rest in known:
            b = '--' + rest
        out.append(b)
        if b != a:
            changed.append('%r -> %r' % (a, b))
    if changed:
        print('note: normalised dash in command-line flag(s): %s' % ', '.join(changed))
    return out


sys.argv = _normalize_dash_args(sys.argv)

if '--extract' in sys.argv:
    # this check MUST come first: under `abaqus python` the INSIDE_ABAQUS guard
    # below must never shadow the extraction route
    run_abaqus_extract()
    sys.exit(0)
elif INSIDE_ABAQUS:
    print('This script builds a keyword deck and runs the solver itself.')
    print('Run it from a normal command window (python, not abaqus cae):')
    print('    python 1_thermal_sphere_pipeline.py')
    sys.exit(0)

if '--selftest' in sys.argv:
    run_selftest()
elif '--sensors' in sys.argv:
    run_sensors()
elif '--inverse' in sys.argv:
    run_inverse_fea()
elif '--figs-only' in sys.argv:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    validate_and_report(os.path.join(script_dir, 'Results'))
    make_figures(os.path.join(script_dir, 'Results'), os.path.join(script_dir, 'Figures'))
    make_reference_figures(os.path.join(script_dir, 'Figures'))
elif '--mesh-study' in sys.argv:
    run_mesh_study()
else:
    run_batch()
sys.exit(0)
