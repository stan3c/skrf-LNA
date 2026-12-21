# -*- coding: utf-8 -*-
"""
===============================================================================
 LNA TRANSISTOR CAPABILITY REPORT                              lna_report.py
===============================================================================
 Reads Touchstone (.s2p) models of low-noise transistors (with or without
 noise data, any vendor, any format) and writes a self-contained HTML report
 that shows what the device can do in an LNA:

   - gains (|S21|^2, MSG/MAG, Mason's U, associated gain), fT / fmax estimates
   - stability (K, |Delta|, mu, mu') over the whole model range
   - noise (NFmin, NF @ 50 ohm, Gamma_opt / Z_opt, Rn, Tmin, noise measure)
   - Smith charts at several design frequencies: stability regions, constant
     NF, constant available-gain (GA) and power-gain (GP) contours
   - NF/GA compromise table: optimum source/load impedances for every design
     frequency and every allowed NF penalty (targets for AWR / ADS)
   - design variants side by side (50 ohm, noise match, compromise, max gain)
   - stabilization study (collector shunt/series R, feedback; base R only as
     last resort) with the noise cost of each option
   - simple matching (lumped L-sections, ideal / E-series / finite Q, and a
     microstrip single-stub version on a user-defined laminate) - only to show
     how matching affects NF, gain, return loss and stability
   - comparison of several models (transistors or bias points)

 Every figure is also saved as a separate 300-dpi PNG (folder png/).

 Run: Spyder 6 / Python 3.14 (F5) or "python lna_report.py".
 Requires: numpy, scipy, matplotlib, scikit-rf (tested with 2.3.0).

 Original idea and first version: Przem (2021), inspired by the scikit-rf
 LNA example by rdireen. Rewritten from scratch - v2.0 (2026-12-18).
===============================================================================
"""

# =============================================================================
# 1. USER SETTINGS
# =============================================================================
# Models to analyse. "file" may be absolute or relative to this script.
# "design_freqs_hz" (optional) overrides DESIGN_FREQS_HZ for that model.
# "label" (optional) is the name used in the report.
MODELS = [
    {#"file": "BFU725F_2V_5mA_S_N.s2p",
     #"label": "BFU725F  2 V / 5 mA",
     "file": "BFU520_05V0_010mA_NF_SP.s2p",
     "label": "BFU520  5 V / 10 mA",
     "design_freqs_hz": [0.9e9, 2.4e9, 4.8e9]},
    # {"file": "BFU520_05V0_010mA_NF_SP.s2p", "label": "BFU520 5 V / 10 mA"},
]

# Default design frequencies [Hz] - a list of points. For a band use e.g.
#   DESIGN_FREQS_HZ = list(np.linspace(0.8e9, 1.0e9, 5))
DESIGN_FREQS_HZ = [0.9e9, 2.4e9, 4.8e9]

# Frequencies for the detailed Smith charts. None = all design frequencies
# (if there are more than MAX_SMITH_FREQS, the first, middle and last ones
# plus evenly spaced others are taken).
SMITH_FREQS_HZ = None
MAX_SMITH_FREQS = 6

OUTPUT_DIR = "lna_reports"        # relative to this script (or absolute)
Z0 = 50.0                         # reference impedance of the report [ohm]

# --- noise / gain contours ----------------------------------------------------
NF_CIRCLES_DB = [0.1, 0.2, 0.3, 0.5, 1.0]        # NF = NFmin + these values
GAIN_CONTOUR_OFFSETS_DB = [-3, -2, -1, 0, 1, 2]  # GA/GP relative to the
                                                 # noise-match design gain
# --- NF/GA compromise table ---------------------------------------------------
DNF_TABLE_DB = [0.0, 0.1, 0.2, 0.3, 0.5]         # allowed NF penalty
GAMMA_MARGIN = 0.95   # |Gamma_in| and |Gamma_out| of a design must stay below
                      # this value (distance from the stability boundary)

# --- stability ------------------------------------------------------------------
MU_TARGET = 1.05          # wanted minimum of mu over STAB_F_RANGE_HZ (soft)
STAB_F_RANGE_HZ = None    # (fmin, fmax) for the stability check; None = model
STABILIZATION = "AUTO"    # "AUTO" | None (no stabilization) |
                          # {"topology": "C_SHUNT_R", "R": 220.0} |
                          # {"topology": "COMBO", "feedback_R": 4700,
                          #  "series_R": 22, "shunt_R": 220, "shunt_L": 0}
ALLOW_BASE_RESISTOR = False   # base series R used by AUTO only if True or if
                              # nothing else reaches MU_TARGET
# Topologies studied. Values: E12 resistors between r_min and r_max.
# C_block = DC-blocking capacitor, L = inductor in the branch [H].
STAB_TOPOLOGIES = {
    "C_SHUNT_R":   dict(desc="collector: shunt R to ground (via C_block)",
                        r_min=10, r_max=10e3, C_block=1e-9),
    "C_SHUNT_RL":  dict(desc="collector: shunt R + L to ground (via C_block), "
                             "loads mainly low frequencies",
                        r_min=10, r_max=10e3, L=22e-9, C_block=1e-9),
    "C_SERIES_R":  dict(desc="collector: series R",
                        r_min=1, r_max=220),
    "FB_RC":       dict(desc="feedback collector-base: R + C_block",
                        r_min=100, r_max=47e3, C_block=1e-9),
    "FB_RLC":      dict(desc="feedback collector-base: R + L + C_block "
                             "(less feedback at high frequencies)",
                        r_min=100, r_max=47e3, L=10e-9, C_block=1e-9),
    "B_SERIES_R":  dict(desc="base: series R (last resort - adds noise directly)",
                        r_min=1, r_max=100),
}
# Combined stabilization (searched on a grid, usually needed for wide-band
# stability of high-gain SiGe devices): feedback R (+C_block) collector-base,
# then series R in the collector, then shunt R (+L) (+C_block) to ground.
# 0 / None = element not used.
STAB_COMBO = dict(
    enabled=True,
    feedback_R=[None, 1000, 2200, 4700, 10000],
    series_R=[0, 4.7, 10, 22, 47],
    shunt_R=[None, 47, 100, 220, 470, 1000],
    shunt_L=[0, 22e-9],
    C_block=1e-9,
)
# Ranking of stabilization options: system noise figure of this stage
# followed by a stage with this NF (Friis: F = F1 + (F2-1)/G_A1). This takes
# both the noise added by the stabilization and the lost gain into account.
NEXT_STAGE_NF_DB = 3.0

# --- simple matching (only to show its effect) --------------------------------
MATCH_DNF_DB = 0.1        # input matched to the compromise point with this
                          # NF penalty (0 = pure noise match)
E_SERIES = "E24"          # "E6", "E12", "E24" or "E96"
Q_INDUCTOR = 40.0         # constant Q of chip inductors (e.g. 0402 wirewound)
Q_CAPACITOR = 300.0       # constant Q of C0G capacitors
MICROSTRIP = dict(
    enabled=True,
    name="Rogers RO4003C, h = 0.508 mm, 35 um Cu",
    er=3.55,              # design dielectric constant
    h_mm=0.508,           # substrate thickness
    t_um=35.0,            # copper thickness (used for information only)
    tand=0.0027,          # loss tangent
    sigma=5.8e7,          # copper conductivity [S/m]
    stub="open",          # "open" or "short" stub
)

# --- plots ----------------------------------------------------------------------
FONT = "DejaVu Sans"      # any installed font; falls back to DejaVu Sans
PNG_DPI = 300             # separate PNG files
HTML_DPI = 110            # images embedded in the HTML
SMITH_ADMITTANCE_GRID = False

# =============================================================================
# 2. IMPORTS, CONSTANTS, LOGGING
# =============================================================================
import base64
import csv
import datetime as dt
import html
import io
import math
import os
import re
import traceback
import warnings

import numpy as np

try:
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter, LogLocator
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
except ImportError as _e:   # pragma: no cover
    raise SystemExit(f"matplotlib is required: {_e}")

try:
    import skrf
except ImportError as _e:   # pragma: no cover
    raise SystemExit("scikit-rf is required (pip install scikit-rf): " + str(_e))

VERSION = "2.0"
K_BOLTZ = 1.380649e-23
T0 = 290.0
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#6a4ce2", "#ec4647"]       # fixed categorical order
C_BAD = "#d93a3a"                     # instability (status colour)
C_TEXT = "#191919"
C_TEXT2 = "#666666"
C_GRID = "#d0d0d0"


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


class Issues:
    """Collects warnings/errors so that the report can always be finished."""

    def __init__(self):
        self.items = []

    def add(self, level, where, msg):
        self.items.append((level, where, msg))
        print(f"   {level.upper()} [{where}]: {msg}", flush=True)

    def warn(self, where, msg):
        self.add("warning", where, msg)

    def info(self, where, msg):
        self.add("note", where, msg)

    def error(self, where, msg):
        self.add("error", where, msg)


# =============================================================================
# 3. RF MATHEMATICS (numpy only, broadcasting over frequency / grids)
# =============================================================================
def _c(x):
    return np.asarray(x, dtype=complex)


def db10(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(np.asarray(x, dtype=float))


def db20(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 20 * np.log10(np.abs(x))


def g2z(g, z0=Z0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return z0 * (1 + g) / (1 - g)


def z2g(z, z0=Z0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (z - z0) / (z + z0)


def y2g(y, z0=Z0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1 - z0 * y) / (1 + z0 * y)


def g2y(g, z0=Z0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1 - g) / (z0 * (1 + g))


def s_parts(S):
    S = _c(S)
    return S[..., 0, 0], S[..., 0, 1], S[..., 1, 0], S[..., 1, 1]


def m22(a, b, c, d):
    out = np.empty(np.broadcast(a, b, c, d).shape + (2, 2), dtype=complex)
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1] = a, b, c, d
    return out


def s2abcd(S, z0=Z0):
    s11, s12, s21, s22 = s_parts(S)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 2 * s21
        A = ((1 + s11) * (1 - s22) + s12 * s21) / d
        B = z0 * ((1 + s11) * (1 + s22) - s12 * s21) / d
        C = ((1 - s11) * (1 - s22) - s12 * s21) / (d * z0)
        D = ((1 - s11) * (1 + s22) + s12 * s21) / d
    return m22(A, B, C, D)


def abcd2s(T, z0=Z0):
    A, B, C, D = s_parts(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        den = A + B / z0 + C * z0 + D
        s11 = (A + B / z0 - C * z0 - D) / den
        s12 = 2 * (A * D - B * C) / den
        s21 = 2 / den
        s22 = (-A + B / z0 - C * z0 + D) / den
    return m22(s11, s12, s21, s22)


def abcd2y(T):
    A, B, C, D = s_parts(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        return m22(D / B, -(A * D - B * C) / B, -1 / B, A / B)


def y2abcd(Y):
    y11, y12, y21, y22 = s_parts(Y)
    with np.errstate(divide="ignore", invalid="ignore"):
        det = y11 * y22 - y12 * y21
        return m22(-y22 / y21, -1 / y21, -det / y21, -y11 / y21)


def herm(M):
    return np.conj(np.swapaxes(M, -1, -2))


# --- noise correlation matrices, normalised to 2kT0 ----------------------------
#   CA = [[Rn, (Fmin-1)/2 - Rn*Yopt*], [(Fmin-1)/2 - Rn*Yopt, Rn*|Yopt|^2]]
def ca_from_params(fmin, yopt, rn):
    fmin, yopt, rn = np.asarray(fmin, float), _c(yopt), np.asarray(rn, float)
    c12 = (fmin - 1) / 2 - rn * np.conj(yopt)
    return m22(rn, c12, np.conj(c12), rn * np.abs(yopt) ** 2)


def params_from_ca(CA):
    """Returns Fmin (linear), Yopt [S], Rn [ohm] (NaN where undefined)."""
    c11, c12, _c21, c22 = s_parts(CA)
    rn = np.real(c11)
    with np.errstate(divide="ignore", invalid="ignore"):
        bopt = np.imag(c12) / rn
        gsq = np.real(c22) / rn - bopt ** 2
        gopt = np.sqrt(np.where(gsq > 0, gsq, np.nan))
        fmin = 1 + 2 * (np.real(c12) + rn * gopt)
    bad = ~(rn > 0)
    fmin = np.where(bad, np.nan, fmin)
    return fmin, gopt + 1j * bopt, np.where(bad, np.nan, rn)


def ca_to_cy(CA, T):
    """T = ABCD matrix of the same two-port."""
    Y = abcd2y(T)
    M = m22(-Y[..., 0, 0], np.ones_like(Y[..., 0, 0]), -Y[..., 1, 0],
            np.zeros_like(Y[..., 0, 0]))
    return M @ CA @ herm(M)


def cy_to_ca(CY, T):
    A, B, C, D = s_parts(T)
    M = m22(np.zeros_like(A), B, np.ones_like(A), D)
    return M @ CY @ herm(M)


def nf_factor(fmin, yopt, rn, ys):
    """Noise factor (linear) for source admittance ys."""
    with np.errstate(divide="ignore", invalid="ignore"):
        gs = np.real(ys)
        f = fmin + rn / gs * np.abs(ys - yopt) ** 2
    return np.where(gs > 0, f, np.nan)


def nf_factor_gamma(fmin, gopt, rn, gs, z0=Z0):
    """Noise factor for source reflection gs (Gamma_opt form)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        f = fmin + 4 * rn / z0 * np.abs(gs - gopt) ** 2 / (
            (1 - np.abs(gs) ** 2) * np.abs(1 + gopt) ** 2)
    return np.where(np.abs(gs) < 1, f, np.nan)


# --- gains, stability ----------------------------------------------------------------
def stability(S):
    s11, s12, s21, s22 = s_parts(S)
    delta = s11 * s22 - s12 * s21
    p = np.abs(s12 * s21)
    with np.errstate(divide="ignore", invalid="ignore"):
        K = (1 - np.abs(s11) ** 2 - np.abs(s22) ** 2 + np.abs(delta) ** 2) / (2 * p)
        mu = (1 - np.abs(s11) ** 2) / (np.abs(s22 - delta * np.conj(s11)) + p)
        mu2 = (1 - np.abs(s22) ** 2) / (np.abs(s11 - delta * np.conj(s22)) + p)
    B1 = 1 + np.abs(s11) ** 2 - np.abs(s22) ** 2 - np.abs(delta) ** 2
    return dict(K=K, delta=np.abs(delta), mu=mu, mu2=mu2, B1=B1)


def max_gains(S):
    """MSG, MAG (NaN where K<=1), Gmax (=MAG if K>1 else MSG), U - linear."""
    s11, s12, s21, s22 = s_parts(S)
    st = stability(S)
    K = st["K"]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        msg = np.abs(s21) / np.abs(s12)
        ok = (K > 1) & (st["B1"] > 0) & (st["delta"] < 1)
        mag = np.where(ok, msg * (K - np.sqrt(np.where(K > 1, K ** 2 - 1, 0))),
                       np.nan)
        gmax = np.where(ok, mag, msg)
        r = s21 / s12
        den = 2 * K * np.abs(r) - 2 * np.real(r)
        U = np.abs(r - 1) ** 2 / den
        U = np.where(den > 0, U, np.nan)
    return dict(msg=msg, mag=mag, gmax=gmax, U=U)


def gamma_in(S, gl):
    s11, s12, s21, s22 = s_parts(S)
    with np.errstate(divide="ignore", invalid="ignore"):
        return s11 + s12 * s21 * gl / (1 - s22 * gl)


def gamma_out(S, gs):
    s11, s12, s21, s22 = s_parts(S)
    with np.errstate(divide="ignore", invalid="ignore"):
        return s22 + s12 * s21 * gs / (1 - s11 * gs)


def gain_available(S, gs):
    s11, s12, s21, s22 = s_parts(S)
    go = gamma_out(S, gs)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.abs(s21) ** 2 * (1 - np.abs(gs) ** 2) / (
            np.abs(1 - s11 * gs) ** 2 * (1 - np.abs(go) ** 2))
    return np.where((np.abs(go) < 1) & (np.abs(gs) < 1), g, np.nan)


def gain_power(S, gl):
    s11, s12, s21, s22 = s_parts(S)
    gi = gamma_in(S, gl)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.abs(s21) ** 2 * (1 - np.abs(gl) ** 2) / (
            np.abs(1 - s22 * gl) ** 2 * (1 - np.abs(gi) ** 2))
    return np.where((np.abs(gi) < 1) & (np.abs(gl) < 1), g, np.nan)


def gain_transducer(S, gs, gl):
    s11, s12, s21, s22 = s_parts(S)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.abs(s21) ** 2 * (1 - np.abs(gs) ** 2) * (1 - np.abs(gl) ** 2)
                / np.abs((1 - s11 * gs) * (1 - s22 * gl) - s12 * s21 * gs * gl) ** 2)


def conj_match(S):
    """Simultaneous conjugate match Gamma_ms, Gamma_mL (NaN if not possible)."""
    s11, s12, s21, s22 = s_parts(S)
    delta = s11 * s22 - s12 * s21
    st = stability(S)
    B1 = st["B1"]
    B2 = 1 + np.abs(s22) ** 2 - np.abs(s11) ** 2 - np.abs(delta) ** 2
    C1 = s11 - delta * np.conj(s22)
    C2 = s22 - delta * np.conj(s11)
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = np.sqrt(_c(B1 ** 2 - 4 * np.abs(C1) ** 2))
        r2 = np.sqrt(_c(B2 ** 2 - 4 * np.abs(C2) ** 2))
        gms = (B1 - np.sign(B1) * r1) / (2 * C1)
        gml = (B2 - np.sign(B2) * r2) / (2 * C2)
    ok = (st["K"] > 1) & (st["delta"] < 1)
    return np.where(ok, gms, np.nan), np.where(ok, gml, np.nan)


def noise_circle(fmin, gopt, rn, f_target, z0=Z0):
    """Centre and radius of the constant-noise circle (Gamma plane)."""
    N = (f_target - fmin) * np.abs(1 + gopt) ** 2 / (4 * rn / z0)
    c = gopt / (1 + N)
    r = np.sqrt(np.maximum(N * (N + 1 - np.abs(gopt) ** 2), 0)) / (1 + N)
    return c, r


def stability_circles(S):
    """(C_S, r_S), (C_L, r_L) - source and load stability circles."""
    s11, s12, s21, s22 = s_parts(S)
    delta = s11 * s22 - s12 * s21
    with np.errstate(divide="ignore", invalid="ignore"):
        cs = np.conj(s11 - delta * np.conj(s22)) / (np.abs(s11) ** 2 - np.abs(delta) ** 2)
        rs = np.abs(s12 * s21 / (np.abs(s11) ** 2 - np.abs(delta) ** 2))
        cl = np.conj(s22 - delta * np.conj(s11)) / (np.abs(s22) ** 2 - np.abs(delta) ** 2)
        rl = np.abs(s12 * s21 / (np.abs(s22) ** 2 - np.abs(delta) ** 2))
    return (cs, rs), (cl, rl)


def ga_circle(S, ga):
    """Constant available-gain circle (source plane) for linear gain ga."""
    s11, s12, s21, s22 = s_parts(S)
    delta = s11 * s22 - s12 * s21
    K = stability(S)["K"]
    g = ga / np.abs(s21) ** 2
    C1 = s11 - delta * np.conj(s22)
    den = 1 + g * (np.abs(s11) ** 2 - np.abs(delta) ** 2)
    rad = 1 - 2 * K * np.abs(s12 * s21) * g + np.abs(s12 * s21) ** 2 * g ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return g * np.conj(C1) / den, np.sqrt(np.where(rad >= 0, rad, np.nan)) / np.abs(den)


# =============================================================================
# 4. TWO-PORTS WITH NOISE (ABCD + chain correlation matrix)
# =============================================================================
class Net:
    """Two-port on a frequency grid: ABCD matrix T and noise matrix CA
    (normalised to 2kT0; NaN where the noise is unknown)."""

    def __init__(self, f, T, CA):
        self.f = np.asarray(f, float)
        self.T = _c(T)
        self.CA = _c(CA)

    @classmethod
    def from_s(cls, f, S, fmin=None, yopt=None, rn=None, z0=Z0):
        T = s2abcd(S, z0)
        if fmin is None:
            CA = np.full(T.shape, np.nan, dtype=complex)
        else:
            CA = ca_from_params(fmin, yopt, rn)
        return cls(f, T, CA)

    @property
    def S(self):
        return abcd2s(self.T)

    def __pow__(self, other):                     # cascade
        T = self.T @ other.T
        CA = self.CA + self.T @ other.CA @ herm(self.T)
        return Net(self.f, T, CA)

    def parallel(self, other):                    # parallel-parallel (Y add)
        Y = abcd2y(self.T) + abcd2y(other.T)
        CY = ca_to_cy(self.CA, self.T) + ca_to_cy(other.CA, other.T)
        T = y2abcd(Y)
        return Net(self.f, T, cy_to_ca(CY, T))

    def noise_params(self):
        """Fmin (lin), Gamma_opt, Rn [ohm], Yopt."""
        fmin, yopt, rn = params_from_ca(self.CA)
        return fmin, y2g(yopt), rn, yopt

    def nf_db(self, gs=0.0):
        fmin, gopt, rn, _ = self.noise_params()
        return db10(nf_factor_gamma(fmin, gopt, rn, gs))


# --- passive elements -----------------------------------------------------------------
def z_res(f, R):
    return np.full(np.shape(f), R, dtype=complex)


def z_ind(f, L, Q=None):
    w = 2 * np.pi * np.asarray(f, float)
    return 1j * w * L + (w * L / Q if Q else 0)


def z_cap(f, C, Q=None):
    w = 2 * np.pi * np.asarray(f, float)
    with np.errstate(divide="ignore"):
        return 1 / (1j * w * C) + (1 / (w * C * Q) if Q else 0)


def series_z(f, Z):
    Z = _c(Z) * np.ones(np.shape(f))
    one, zero = np.ones_like(Z), np.zeros_like(Z)
    return Net(f, m22(one, Z, zero, one), m22(np.real(Z) + 0j, zero, zero, zero))


def shunt_y(f, Y):
    Y = _c(Y) * np.ones(np.shape(f))
    one, zero = np.ones_like(Y), np.zeros_like(Y)
    return Net(f, m22(one, zero, Y, one), m22(zero, zero, zero, np.real(Y) + 0j))


def feedback_z(f, Z):
    """Element Z between port 1 and port 2 (for parallel connection)."""
    Z = _c(Z) * np.ones(np.shape(f))
    y = 1 / Z
    Y = m22(y, -y, -y, y)
    CY = (Y + herm(Y)) / 2
    T = y2abcd(Y)          # singular (B = Z, det = 1) but finite
    T = m22(np.ones_like(Z), Z, np.zeros_like(Z), np.ones_like(Z))
    return Net(f, T, cy_to_ca(CY, T))


def tline(f, z0l, gamma_len):
    """Transmission line, characteristic impedance z0l, gamma*length (complex)."""
    gl = _c(gamma_len) * np.ones(np.shape(f))
    ch, sh = np.cosh(gl), np.sinh(gl)
    T = m22(ch, z0l * sh, sh / z0l, ch)
    Y = abcd2y(T)
    CY = (Y + herm(Y)) / 2
    return Net(f, T, cy_to_ca(CY, T))


def identity_net(f):
    one = np.ones(np.shape(f), dtype=complex)
    zero = 0 * one
    return Net(f, m22(one, zero, zero, one), m22(zero, zero, zero, zero))


# =============================================================================
# 5. MODEL LOADING AND CHECKS
# =============================================================================
class Device:
    pass


def interp_complex(f_src, z_src, f_new):
    f_src = np.asarray(f_src, float)
    f_new = np.asarray(f_new, float)
    mag = np.interp(f_new, f_src, np.abs(z_src), left=np.nan, right=np.nan)
    ph = np.interp(f_new, f_src, np.unwrap(np.angle(z_src)), left=np.nan, right=np.nan)
    return mag * np.exp(1j * ph)


def parse_comments(path):
    """Free-text information from '!' comment lines (bias etc.)."""
    lines, var = [], {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if s.startswith("!"):
                    txt = s.lstrip("!").strip()
                    if txt:
                        lines.append(txt)
                    m = re.match(r"VAR\s+([A-Za-z_0-9]+)\s*=\s*([-+0-9.eE]+)", txt)
                    if m:
                        try:
                            var[m.group(1)] = float(m.group(2))
                        except ValueError:
                            pass
    except OSError:
        pass
    return lines, var


class LoadError(Exception):
    """Expected problem with a model file (message is shown without traceback)."""


def parse_touchstone(path):
    """Minimal Touchstone v1/v2 reader for 2-ports (fallback if scikit-rf fails).
    Returns f [Hz], S (n,2,2) referred to R, R, noise tuple or None."""
    unit, fmt, R = 1e9, "MA", 50.0
    R_opt = 50.0                 # option-line R (noise data always refer to it)
    order21 = True
    sdata, ndata = [], []
    section = "network"
    v2 = False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.split("!", 1)[0].strip()
            if not line:
                continue
            if line.startswith("["):
                key = line[1:line.index("]")].strip().lower() if "]" in line else line.lower()
                rest = line[line.index("]") + 1:].strip() if "]" in line else ""
                v2 = True
                if key == "number of ports" and rest and int(float(rest)) != 2:
                    raise LoadError(f"the file has {rest} ports - a 2-port is required")
                elif key == "two-port data order":
                    order21 = rest.replace(" ", "").startswith("21")
                elif key == "network data":
                    section = "network"
                elif key == "noise data":
                    section = "noise"
                elif key == "end":
                    break
                elif key == "reference" and rest:
                    R = float(rest.split()[0])
                continue
            if line.startswith("#"):
                tok = line[1:].upper().split()
                for i, t in enumerate(tok):
                    if t in ("HZ", "KHZ", "MHZ", "GHZ"):
                        unit = {"HZ": 1, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}[t]
                    elif t in ("MA", "DB", "RI"):
                        fmt = t
                    elif t in ("Y", "Z", "H", "G"):
                        raise LoadError(f"{t}-parameter files are not supported (S-parameters required)")
                    elif t == "R" and i + 1 < len(tok):
                        R = R_opt = float(tok[i + 1])
                continue
            try:
                nums = [float(x) for x in line.replace(",", " ").split()]
            except ValueError:
                raise LoadError(f"unreadable data line: '{line[:60]}'")
            if len(nums) == 9 and section == "network":
                if sdata and not v2 and nums[0] <= sdata[-1][0]:
                    section = "noise"
                    raise LoadError("frequency decreases inside the S-parameter block "
                                    "(in Touchstone v1 this would start the noise block)")
                sdata.append(nums)
            elif len(nums) == 5:
                ndata.append(nums)
                section = "noise"
            else:
                raise LoadError(f"unexpected number of values ({len(nums)}) in line '{line[:60]}'")
    if len(sdata) < 3:
        raise LoadError("fewer than 3 S-parameter points found")
    a = np.array(sdata)
    f = a[:, 0] * unit

    def cplx(x, y):
        if fmt == "RI":
            return x + 1j * y
        m = 10 ** (x / 20) if fmt == "DB" else x
        return m * np.exp(1j * np.radians(y))
    p = [cplx(a[:, 1 + 2 * k], a[:, 2 + 2 * k]) for k in range(4)]
    if v2 and not order21:
        s11, s12, s21, s22 = p
    else:
        s11, s21, s12, s22 = p
    S = m22(s11, s12, s21, s22)
    noise = None
    if ndata:
        n = np.array(ndata)
        g = n[:, 2] * np.exp(1j * np.radians(n[:, 3]))
        # Touchstone: Gamma_opt refers to the option-line R; Rn is normalised
        # to it in v1 and given in ohms (not normalised) in v2.
        noise = (n[:, 0] * unit, 10 ** (n[:, 1] / 10), g, n[:, 4] * (1.0 if v2 else R_opt), R_opt)
    return f, S, R, noise


def load_device(path, label, issues):
    where = os.path.basename(path)
    if not os.path.isfile(path):
        raise LoadError(f"file not found: {path}")
    ntw = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ntw = skrf.Network(path)
        except Exception as e:
            skrf_err = f"{type(e).__name__}: {str(e)[:120]}"
    if ntw is None:
        try:
            pf, pS, pR, pnoise = parse_touchstone(path)
        except LoadError as e:
            raise LoadError(f"cannot read the file ({e}); scikit-rf: {skrf_err}")
        except Exception as e:
            raise LoadError(f"cannot read the file ({type(e).__name__}: {e}); scikit-rf: {skrf_err}")
        issues.info(where, "scikit-rf could not read the file - the built-in Touchstone parser was used "
                    f"(scikit-rf: {skrf_err})")
        ntw = skrf.Network(frequency=skrf.Frequency.from_f(pf, unit="hz"), s=pS, z0=pR)
        if pnoise is not None:
            ntw._lna_noise = pnoise
    if ntw.nports != 2:
        raise LoadError(f"the file has {ntw.nports} ports - a 2-port is required")
    d = Device()
    d.path, d.label = path, label or os.path.splitext(os.path.basename(path))[0]
    d.name = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(path))[0])
    z0f = np.asarray(ntw.z0)
    d.file_z0 = complex(np.ravel(z0f)[0])
    if not np.allclose(z0f, Z0):
        issues.info(where, f"file reference impedance {d.file_z0.real:g} ohm - "
                    f"renormalised to {Z0:g} ohm")
    f = np.asarray(ntw.f, float)
    S = np.asarray(ntw.s, complex)
    # sort, remove duplicates and invalid points
    order = np.argsort(f, kind="stable")
    if np.any(np.diff(f) <= 0):
        issues.warn(where, "frequencies not strictly increasing - sorted, duplicates removed")
    f, S = f[order], S[order]
    keep = np.concatenate([[True], np.diff(f) > 0]) & np.isfinite(f) & (f > 0)
    keep &= np.all(np.isfinite(S.reshape(len(f), -1)), axis=1)
    if np.sum(~keep):
        issues.warn(where, f"{int(np.sum(~keep))} invalid/duplicate S-parameter points removed")
    f, S = f[keep], S[keep]
    if len(f) < 3:
        raise LoadError("fewer than 3 valid frequency points")
    if not np.allclose(z0f, Z0):
        try:
            nt2 = skrf.Network(frequency=skrf.Frequency.from_f(f, unit="hz"), s=S,
                               z0=np.asarray(ntw.z0)[order][keep])
            nt2.renormalize(Z0)
            S = np.asarray(nt2.s, complex)
        except Exception as e:
            raise LoadError(f"renormalisation to {Z0} ohm failed: {e}")
    d.f, d.S = f, S
    # ---- noise --------------------------------------------------------------
    d.has_noise = False
    d.fn = np.array([])
    try:
        noisy = bool(getattr(ntw, "noisy", False))
    except Exception:
        noisy = False
    pn = getattr(ntw, "_lna_noise", None)
    if pn is not None:
        fn_p, fmin_p, g_p, rn_p, Rref = pn
        sel = (fn_p >= f[0]) & (fn_p <= f[-1]) & np.isfinite(fmin_p) & np.isfinite(rn_p)
        order = np.argsort(fn_p[sel])
        fn_s = fn_p[sel][order]
        keep = np.concatenate([[True], np.diff(fn_s) > 0]) if len(fn_s) else np.array([], bool)
        d.fn = fn_s[keep]
        d.fmin = fmin_p[sel][order][keep]
        d.yopt = g2y(g_p[sel][order][keep], Rref)
        d.rn = rn_p[sel][order][keep]
        d.has_noise = len(d.fn) >= 2
        noisy = False
    if noisy:
        try:
            fn_all = np.asarray(ntw.noise_freq.f, float)
            fn = np.unique(fn_all[(fn_all >= f[0]) & (fn_all <= f[-1])])
            if len(fn_all) and len(fn) < len(np.unique(fn_all)):
                issues.warn(where, "part of the noise data lies outside the S-parameter "
                            "range and is ignored")
            if len(fn) >= 2:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sub = ntw.interpolate(skrf.Frequency.from_f(fn, unit="hz"))
                    fmin = np.real(np.asarray(sub.nfmin, complex)).astype(float)
                    yopt = np.asarray(sub.y_opt, complex)
                    rn = np.real(np.asarray(sub.rn, complex)).astype(float)
                ok = np.isfinite(fmin) & np.isfinite(yopt) & np.isfinite(rn)
                d.fn, d.fmin, d.yopt, d.rn = fn[ok], fmin[ok], yopt[ok], rn[ok]
                d.has_noise = len(d.fn) >= 2
            else:
                issues.warn(where, "fewer than 2 noise points inside the S-parameter range "
                            "- noise analysis skipped")
        except Exception as e:
            issues.warn(where, f"noise data could not be read ({type(e).__name__}: {e}) - "
                        "noise analysis skipped")
    if not d.has_noise:
        issues.info(where, "no usable noise data - noise sections are omitted")
    d.comments, d.var = parse_comments(path)
    check_model(d, issues)
    return d


def check_model(d, issues):
    where = d.name
    s11, s12, s21, s22 = s_parts(d.S)
    if np.any(np.abs(s11) > 1):
        fx = d.f[np.abs(s11) > 1]
        issues.info(where, f"|S11| > 1 at {len(fx)} point(s) ({fx[0]/1e9:.3g}-{fx[-1]/1e9:.3g} GHz)"
                    " - negative input resistance (oscillation risk)")
    if np.any(np.abs(s22) > 1):
        fx = d.f[np.abs(s22) > 1]
        issues.info(where, f"|S22| > 1 at {len(fx)} point(s) ({fx[0]/1e9:.3g}-{fx[-1]/1e9:.3g} GHz)")
    # spikes in the data (outliers vs neighbours)
    if len(d.f) >= 5:
        for name, x in (("S11", s11), ("S21", s21), ("S22", s22)):
            m = np.abs(x)
            mid = (m[:-2] + m[2:]) / 2
            dev = np.abs(m[1:-1] - mid) / np.maximum(np.abs(mid), 1e-3)
            n = int(np.sum(dev > 0.15))
            if n:
                issues.info(where, f"{n} point(s) of |{name}| deviate >15 % from their "
                            "neighbours (measurement noise or resonance)")
    if d.has_noise:
        g = y2g(d.yopt)
        bad = []
        if np.any(d.fmin < 1):
            bad.append("NFmin < 0 dB")
        if np.any(d.rn <= 0):
            bad.append("Rn <= 0")
        if np.any(np.abs(g) >= 1):
            bad.append("|Gamma_opt| >= 1")
        lange = 4 * d.rn * np.real(d.yopt) / np.maximum(d.fmin - 1, 1e-12)
        if np.any(lange < 0.999):
            bad.append(f"4*Rn*Gopt/(Fmin-1) < 1 at {int(np.sum(lange < 0.999))} point(s) "
                       "(physically impossible noise parameters)")
        if bad:
            issues.warn(where, "noise data check: " + "; ".join(bad))


def device_net(d, f):
    """Net of the transistor on grid f (S interpolated, noise NaN outside)."""
    f = np.atleast_1d(np.asarray(f, float))
    S = np.empty((len(f), 2, 2), complex)
    for i in range(2):
        for j in range(2):
            S[:, i, j] = interp_complex(d.f, d.S[:, i, j], f)
    if d.has_noise:
        fmin = np.interp(f, d.fn, d.fmin, left=np.nan, right=np.nan)
        rn = np.interp(f, d.fn, d.rn, left=np.nan, right=np.nan)
        gopt = interp_complex(d.fn, y2g(d.yopt), f)
        return Net.from_s(f, S, fmin, g2y(gopt), rn)
    return Net.from_s(f, S)


def bias_info(d):
    """Human readable bias information (as found in the file - unverified)."""
    out = []
    v = d.var
    keys = {k.lower(): k for k in v}
    vo = v.get(keys.get("v_out", ""), None)
    io_ = v.get(keys.get("i_out", ""), None)
    vi = v.get(keys.get("v_in", ""), None)
    ii = v.get(keys.get("i_in", ""), None)
    if vo is not None:
        out.append(f"V_out (V_CE) = {vo:g}")
    if io_ is not None:
        out.append(f"I_out (I_C) = {io_:g}")
    if vi is not None:
        out.append(f"V_in (V_BE) = {vi:g}")
    if ii is not None:
        out.append(f"I_in (I_B) = {ii:g}")
    if io_ and ii:
        out.append(f"I_out/I_in = {io_/ii:.0f} (beta, if units are equal)")
    if vo is not None and io_ is not None:
        out.append(f"V_out*I_out = {vo*io_:.3g} (mW if I in mA)")
    m = re.search(r"(\d+(?:[.,p]\d+)?)\s*V[_ -]+(\d+(?:[.,p]\d+)?)\s*mA", os.path.basename(d.path), re.I)
    if m:
        out.append(f"file name suggests {m.group(1).replace('p','.')} V / {m.group(2).replace('p','.')} mA")
    return out


# =============================================================================
# 6. ANALYSES
# =============================================================================
def e_series_values(name):
    base = {
        "E6": [1.0, 1.5, 2.2, 3.3, 4.7, 6.8],
        "E12": [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2],
        "E24": [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6,
                3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1],
    }
    if name.upper() == "E96":
        return [round(10 ** (i / 96), 2) for i in range(96)]
    return base.get(name.upper(), base["E24"])


def e_round(x, series=None):
    if not np.isfinite(x) or x <= 0:
        return np.nan
    vals = np.array(e_series_values(series or E_SERIES))
    e = math.floor(math.log10(x))
    cand = np.concatenate([vals * 10 ** (e - 1), vals * 10 ** e, vals * 10 ** (e + 1)])
    return float(cand[np.argmin(np.abs(np.log(cand / x)))])


def e12_range(rmin, rmax):
    vals = []
    for e in range(-1, 7):
        for v in e_series_values("E12"):
            r = v * 10 ** e
            if rmin * 0.999 <= r <= rmax * 1.001:
                vals.append(round(r, 6))
    return sorted(set(vals))


def band_data(d, net_full, net_noise):
    """Frequency-dependent quantities (dict of arrays)."""
    out = {"f": net_full.f}
    S = net_full.S
    out["S"] = S
    out.update(stability(S))
    out.update(max_gains(S))
    s11, s12, s21, s22 = s_parts(S)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["h21"] = np.abs(-2 * s21 / ((1 - s11) * (1 + s22) + s12 * s21))
    if net_noise is not None:
        fmin, gopt, rn, _ = net_noise.noise_params()
        Sn = net_noise.S
        out["fn"] = net_noise.f
        out["fmin"], out["gopt"], out["rn"] = fmin, gopt, rn
        out["nf50"] = nf_factor_gamma(fmin, gopt, rn, 0.0)
        out["gass"] = gain_available(Sn, gopt)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["M"] = (fmin - 1) / (1 - 1 / out["gass"])
        out["tmin"] = T0 * (fmin - 1)
        out["Sn"] = Sn
    return out


def estimate_ft_fmax(f, h21, U):
    def est(y_lin_mag):
        y = np.asarray(y_lin_mag, float)
        ok = np.isfinite(y) & (y > 1.5)
        if np.sum(ok) < 4:
            return np.nan, 0
        lf, ly = np.log10(f), 20 * np.log10(np.where(y > 0, y, np.nan))
        slope = np.gradient(ly, lf)
        sel = ok & (slope < -16) & (slope > -24)
        if np.sum(sel) < 3:
            return np.nan, int(np.sum(sel))
        return float(np.median(f[sel] * y[sel])), int(np.sum(sel))
    ft, n1 = est(h21)
    with np.errstate(invalid="ignore"):
        fmax, n2 = est(np.sqrt(U))
    return ft, fmax, n1, n2


def design_point(S, fmin, gopt, rn, dnf_db, margin=GAMMA_MARGIN, npts=1440):
    """Max-GA source point on the NF = NFmin + dnf circle with stability margin.
    Returns dict (values NaN if infeasible)."""
    res = dict(dnf=dnf_db, gs=np.nan + 0j, gl=np.nan + 0j, nf=np.nan, ga=np.nan,
               gt=np.nan, s11=np.nan, gin=np.nan + 0j, gout=np.nan + 0j,
               status="no noise data")
    if not (np.isfinite(fmin) and np.isfinite(rn) and np.isfinite(gopt)):
        return res
    if dnf_db <= 1e-9:
        pts = np.array([gopt])
    else:
        c, r = noise_circle(fmin, gopt, rn, fmin * 10 ** (dnf_db / 10))
        th = np.linspace(0, 2 * np.pi, npts, endpoint=False)
        pts = c + r * np.exp(1j * th)
    pts = pts[np.abs(pts) <= 0.99]
    if pts.size == 0:
        res["status"] = "NF circle outside the Smith chart"
        return res
    go = gamma_out(S, pts)
    gl = np.conj(go)
    gi = gamma_in(S, gl)
    ga = gain_available(S, pts)
    feas = (np.abs(go) <= margin) & (np.abs(gi) <= margin) & np.isfinite(ga)
    if not np.any(feas):
        res["status"] = ("unstable / outside margin" if dnf_db <= 1e-9
                         else "no point within the stability margin")
        # still report the raw values for the noise-optimum point
        if dnf_db <= 1e-9:
            res.update(gs=pts[0], nf=10 * np.log10(fmin))
        return res
    idx = np.flatnonzero(feas)
    k = idx[np.argmax(ga[idx])]
    gs = pts[k]
    res.update(gs=gs, gl=gl[k], gout=go[k], gin=gi[k], ga=float(ga[k]),
               nf=float(db10(nf_factor_gamma(fmin, gopt, rn, gs))),
               gt=float(gain_transducer(S, gs, gl[k])))
    with np.errstate(divide="ignore", invalid="ignore"):
        res["s11"] = float(np.abs((gi[k] - np.conj(gs)) / (1 - gi[k] * gs)))
    lim = max(abs(go[k]), abs(gi[k])) > margin - 0.01
    res["status"] = "limited by stability margin" if lim else "ok"
    return res


def variants_at(S, fmin, gopt, rn):
    """Design variants side by side at one frequency (S: 2x2)."""
    rows = []
    s11, s12, s21, s22 = s_parts(S)
    hasn = np.isfinite(fmin) and np.isfinite(rn) and np.isfinite(gopt)
    # 1) 50 ohm
    rows.append(dict(name="50 ohm source and load", gs=0j, gl=0j,
                     nf=float(db10(fmin + 4 * rn / Z0 * abs(gopt) ** 2 / abs(1 + gopt) ** 2)) if hasn else np.nan,
                     gt=float(np.abs(s21) ** 2), s11=float(abs(s11)), s22=float(abs(s22)),
                     note="no matching"))
    # 2) noise match + compromise
    if hasn:
        for dnf, nm in ((0.0, "Noise match (Gamma_s = Gamma_opt)"),
                        (0.1, "Compromise NFmin + 0.1 dB"),
                        (0.2, "Compromise NFmin + 0.2 dB")):
            r = design_point(S, fmin, gopt, rn, dnf)
            rows.append(dict(name=nm, gs=r["gs"], gl=r["gl"], nf=r["nf"], gt=r["gt"],
                             s11=r["s11"], s22=0.0 if np.isfinite(r["gt"]) else np.nan,
                             note=r["status"]))
    # 3) simultaneous conjugate match
    gms, gml = conj_match(S)
    gms, gml = complex(gms), complex(gml)
    if np.isfinite(gms):
        nf = float(db10(nf_factor_gamma(fmin, gopt, rn, gms))) if hasn else np.nan
        rows.append(dict(name="Max gain (simultaneous conjugate match)", gs=gms, gl=gml,
                         nf=nf, gt=float(gain_transducer(S, gms, gml)), s11=0.0, s22=0.0,
                         note="K > 1"))
    else:
        rows.append(dict(name="Max gain (simultaneous conjugate match)", gs=np.nan + 0j,
                         gl=np.nan + 0j, nf=np.nan, gt=np.nan, s11=np.nan, s22=np.nan,
                         note="not possible: K <= 1 (potentially unstable)"))
    return rows


def pareto(S, fmin, gopt, rn, dmax=1.0, step=0.02):
    x = np.arange(0, dmax + 1e-9, step)
    ga = np.array([design_point(S, fmin, gopt, rn, v, npts=720)["ga"] for v in x])
    return x, ga


# --- stabilization -----------------------------------------------------------------------
def stabilized(dev_net, topo, R, p):
    f = dev_net.f
    if topo == "NONE":
        return dev_net
    if topo == "C_SHUNT_R":
        return dev_net ** shunt_y(f, 1 / (z_res(f, R) + z_cap(f, p["C_block"])))
    if topo == "C_SHUNT_RL":
        return dev_net ** shunt_y(f, 1 / (z_res(f, R) + z_ind(f, p["L"]) + z_cap(f, p["C_block"])))
    if topo == "C_SERIES_R":
        return dev_net ** series_z(f, z_res(f, R))
    if topo == "FB_RC":
        return dev_net.parallel(feedback_z(f, z_res(f, R) + z_cap(f, p["C_block"])))
    if topo == "FB_RLC":
        return dev_net.parallel(feedback_z(f, z_res(f, R) + z_ind(f, p["L"]) + z_cap(f, p["C_block"])))
    if topo == "B_SERIES_R":
        return series_z(f, z_res(f, R)) ** dev_net
    if topo == "COMBO":
        n = dev_net
        if p.get("feedback_R"):
            n = n.parallel(feedback_z(f, z_res(f, p["feedback_R"]) + z_cap(f, p["C_block"])))
        if p.get("series_R"):
            n = n ** series_z(f, z_res(f, p["series_R"]))
        if p.get("shunt_R"):
            z = z_res(f, p["shunt_R"]) + z_cap(f, p["C_block"])
            if p.get("shunt_L"):
                z = z + z_ind(f, p["shunt_L"])
            n = n ** shunt_y(f, 1 / z)
        return n
    raise ValueError(f"unknown stabilization topology {topo}")


def combo_desc(p):
    parts = []
    if p.get("feedback_R"):
        parts.append(f"feedback {fmt_r(p['feedback_R'])}")
    if p.get("series_R"):
        parts.append(f"collector series {fmt_r(p['series_R'])}")
    if p.get("shunt_R"):
        parts.append(f"collector shunt {fmt_r(p['shunt_R'])}"
                     + (f" + {p['shunt_L']*1e9:g} nH" if p.get("shunt_L") else ""))
    return " + ".join(parts) if parts else "none"


def stab_name(topo, R, p):
    if topo == "COMBO":
        return combo_desc(p)
    return f"{topo} {fmt_r(R)}"


def stab_eval(dev_s, dev_d, topo, R, p, has_noise):
    """min mu over the stability grid; NFmin, G_A(Gamma_opt), system NF and
    Gmax at the design frequencies."""
    ns = stabilized(dev_s, topo, R, p)
    nd = stabilized(dev_d, topo, R, p)
    mu = stability(ns.S)["mu"]
    gmax = db10(max_gains(nd.S)["gmax"])
    out = dict(R=R, p=p, mu_min=float(np.nanmin(mu)) if np.any(np.isfinite(mu)) else np.nan,
               gmax=gmax, fmin_db=np.full(len(nd.f), np.nan), ga_db=np.full(len(nd.f), np.nan),
               fsys_db=np.full(len(nd.f), np.nan))
    if has_noise:
        fmin, gopt, rn, _ = nd.noise_params()
        ga = gain_available(nd.S, gopt)
        g_use = np.where(np.isfinite(ga) & (ga > 0), ga, max_gains(nd.S)["gmax"])
        f2 = 10 ** (NEXT_STAGE_NF_DB / 10)
        with np.errstate(all="ignore"):
            out["fmin_db"] = db10(fmin)
            out["ga_db"] = db10(ga)
            out["fsys_db"] = db10(fmin + (f2 - 1) / g_use)
    return out


def stab_score(r, has_noise):
    if has_noise and np.any(np.isfinite(r["fsys_db"])):
        return float(np.nanmean(r["fsys_db"]))
    return -float(np.nanmean(r["gmax"]))


def stab_study(d, fs, fdes, issues):
    """Sweep all single topologies and the combined grid."""
    dev_s = device_net(d, fs)
    dev_d = device_net(d, fdes)
    base = stab_eval(dev_s, dev_d, "NONE", 0, {}, d.has_noise)
    res = {}
    for topo, p in STAB_TOPOLOGIES.items():
        try:
            res[topo] = [stab_eval(dev_s, dev_d, topo, R, p, d.has_noise)
                         for R in e12_range(p["r_min"], p["r_max"])]
        except Exception as e:
            issues.warn("stabilization", f"{topo}: {type(e).__name__}: {e}")
    combos = []
    if STAB_COMBO.get("enabled"):
        try:
            for rfb in STAB_COMBO["feedback_R"]:
                for rs in STAB_COMBO["series_R"]:
                    for rsh in STAB_COMBO["shunt_R"]:
                        for lsh in (STAB_COMBO["shunt_L"] if rsh else [0]):
                            p = dict(feedback_R=rfb, series_R=rs, shunt_R=rsh, shunt_L=lsh,
                                     C_block=STAB_COMBO["C_block"])
                            if not (rfb or rs or rsh):
                                continue
                            combos.append(stab_eval(dev_s, dev_d, "COMBO", 0, p, d.has_noise))
        except Exception as e:
            issues.warn("stabilization", f"combined search: {type(e).__name__}: {e}")
    for r in [base] + [x for v in res.values() for x in v] + combos:
        r["score"] = stab_score(r, d.has_noise)
    return dict(mu0=base["mu_min"], base=base, sweep=res, combos=combos)


def choose_stab(study, has_noise):
    """Best option (lowest system NF / highest gain) that reaches MU_TARGET.
    Returns ((topo, record), reached)."""
    cands, allr = [], []
    for topo, rows in study["sweep"].items():
        for r in rows:
            allr.append((topo, r))
    for r in study["combos"]:
        allr.append(("COMBO", r))
    for topo, r in allr:
        if np.isfinite(r["mu_min"]) and r["mu_min"] >= MU_TARGET and np.isfinite(r["score"]):
            cands.append((topo, r))
    prim = [c for c in cands if c[0] != "B_SERIES_R"]
    pool = prim if (prim and not ALLOW_BASE_RESISTOR) else cands
    if pool:
        return min(pool, key=lambda c: c[1]["score"]), True
    ok = [c for c in allr if np.isfinite(c[1]["mu_min"])]
    if not ok:
        return None, False
    return max(ok, key=lambda c: c[1]["mu_min"]), False


# --- matching -----------------------------------------------------------------------------
def lsection(zl, z0=Z0):
    """All L-section solutions matching load zl to z0. Each: (kind, X, B);
    kind 'A' = series X at the source side, shunt B across the load;
    kind 'B' = shunt B at the source side, series X next to the load."""
    sols = []
    RL, XL = zl.real, zl.imag
    if not (np.isfinite(RL) and np.isfinite(XL)) or RL <= 0:
        return sols
    den = RL ** 2 + XL ** 2
    rad = RL ** 2 + XL ** 2 - z0 * RL
    if rad >= 0:
        for sg in (1, -1):
            B = (XL + sg * math.sqrt(RL / z0) * math.sqrt(rad)) / den
            if abs(B) < 1e-15:
                continue
            X = 1 / B + XL * z0 / RL - z0 / (B * RL)
            sols.append(("A", X, B))
    if RL < z0:
        for sg in (1, -1):
            X = sg * math.sqrt(RL * (z0 - RL)) - XL
            B = sg * math.sqrt((z0 - RL) / RL) / z0
            sols.append(("B", X, B))
    good = []
    for kind, X, B in sols:
        with np.errstate(all="ignore"):
            if kind == "A":
                zin = 1j * X + 1 / (1j * B + 1 / zl)
            else:
                zin = 1 / (1j * B + 1 / (1j * X + zl))
        if np.isfinite(zin) and abs(zin - z0) < 1e-6 * z0:
            good.append((kind, X, B))
    uniq = []
    for s in good:
        if not any(abs(s[1] - u[1]) < 1e-9 and abs(s[2] - u[2]) < 1e-12 for u in uniq):
            uniq.append(s)
    return uniq


def elem_from_reactance(X, f0, kind):
    """kind 'series' (X in ohm) or 'shunt' (B in S) -> (type, value)."""
    w = 2 * np.pi * f0
    if kind == "series":
        return ("L", X / w) if X > 0 else ("C", -1 / (w * X))
    return ("C", X / w) if X > 0 else ("L", -1 / (w * X))


def input_network_elems(gs_target, f0):
    """Lumped networks: port1 = 50 ohm source, port2 = transistor, S22 = gs."""
    zl = np.conj(g2z(gs_target))
    out = []
    for kind, X, B in lsection(zl):
        ser = ("series",) + elem_from_reactance(X, f0, "series")
        sh = ("shunt",) + elem_from_reactance(B, f0, "shunt")
        out.append([ser, sh] if kind == "A" else [sh, ser])
    return out


def build_lumped(f, elems, ideal=True, eround=False):
    net = identity_net(f)
    for pos, typ, val in elems:
        v = e_round(val) if eround else val
        if typ == "L":
            z = z_ind(f, v, None if ideal else Q_INDUCTOR)
        else:
            z = z_cap(f, v, None if ideal else Q_CAPACITOR)
        net = net ** (series_z(f, z) if pos == "series" else shunt_y(f, 1 / z))
    return net


def elems_text(elems, eround=False):
    parts = []
    for pos, typ, val in elems:
        v = e_round(val) if eround else val
        s = f"{v*1e9:.3g} nH" if typ == "L" else f"{v*1e12:.3g} pF"
        parts.append(f"{pos} {typ} {s}")
    return " → ".join(parts)


def microstrip_line(ms, z0l):
    er, h = ms["er"], ms["h_mm"] * 1e-3
    A = z0l / 60 * math.sqrt((er + 1) / 2) + (er - 1) / (er + 1) * (0.23 + 0.11 / er)
    B = 377 * math.pi / (2 * z0l * math.sqrt(er))
    wh = 8 * math.exp(A) / (math.exp(2 * A) - 2)
    if wh > 2:
        wh = 2 / math.pi * (B - 1 - math.log(2 * B - 1) + (er - 1) / (2 * er) *
                            (math.log(B - 1) + 0.39 - 0.61 / er))
    W = wh * h
    eeff = (er + 1) / 2 + (er - 1) / 2 / math.sqrt(1 + 12 / wh)
    return dict(W=W, eeff=eeff, z0=z0l)


def ms_gamma(ms, line, f):
    f = np.asarray(f, float)
    c0 = 299792458.0
    k0 = 2 * np.pi * f / c0
    er, ee = ms["er"], line["eeff"]
    beta = k0 * np.sqrt(ee)
    ad = k0 * er * (ee - 1) * ms["tand"] / (2 * np.sqrt(ee) * (er - 1))
    Rs = np.sqrt(2 * np.pi * f * 4e-7 * np.pi / (2 * ms["sigma"]))
    ac = Rs / (line["z0"] * line["W"])
    return ad + ac + 1j * beta


def stub_solutions(gs_target, f0, stub="open"):
    """Single shunt stub (at the 50-ohm side) + series line d to the device.
    Returns list of (theta_line, theta_stub) electrical lengths [rad] at f0."""
    sols = []
    th = np.linspace(0, np.pi, 4001)
    gnode = gs_target * np.exp(2j * th)              # Gamma at the stub node
    with np.errstate(all="ignore"):
        y = (1 - gnode) / (1 + gnode)
    g = np.real(y) - 1
    for i in np.flatnonzero(np.sign(g[:-1]) * np.sign(g[1:]) < 0):
        a, b = th[i], th[i + 1]
        for _ in range(60):
            m = (a + b) / 2
            ym = (1 - gs_target * np.exp(2j * m)) / (1 + gs_target * np.exp(2j * m))
            ya = (1 - gs_target * np.exp(2j * a)) / (1 + gs_target * np.exp(2j * a))
            if np.sign(np.real(ya) - 1) * np.sign(np.real(ym) - 1) <= 0:
                b = m
            else:
                a = m
        d = (a + b) / 2
        yn = (1 - gs_target * np.exp(2j * d)) / (1 + gs_target * np.exp(2j * d))
        bneed = np.imag(yn)        # 50 ohm || stub must look like y = 1 + j*b
        if stub == "open":
            ls = math.atan(bneed) % math.pi
        else:
            ls = math.atan(-1 / bneed) % math.pi if bneed != 0 else math.pi / 2
        sols.append((float(d), float(ls)))
    return sols


def build_stub(f, f0, ms, line, d_rad, s_rad, stub="open", reverse=False):
    gam = ms_gamma(ms, line, f)
    beta0 = np.imag(ms_gamma(ms, line, f0))
    ld, ls = d_rad / beta0, s_rad / beta0
    zl = line["z0"]
    with np.errstate(all="ignore"):
        if stub == "open":
            ys = np.tanh(gam * ls) / zl
        else:
            ys = 1 / (zl * np.tanh(gam * ls))
    n_stub = shunt_y(f, ys)
    n_line = tline(f, zl, gam * ld)
    net = (n_line ** n_stub) if reverse else (n_stub ** n_line)
    return net, float(ld), float(ls)


# =============================================================================
# 7. PLOTTING
# =============================================================================
def font_family():
    try:
        font_manager.findfont(FONT, fallback_to_default=False)
        return [FONT, "DejaVu Sans"]
    except Exception:
        return ["DejaVu Sans"]


RC = {}


def setup_style():
    RC.clear()
    RC.update({
        "font.family": font_family(),
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.edgecolor": "#888888",
        "axes.linewidth": 0.7,
        "axes.labelcolor": C_TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": C_TEXT2,
        "ytick.color": C_TEXT2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "grid.color": "#e3e3e3",
        "grid.linewidth": 0.6,
    })


def new_fig(w, h):
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(w, h), dpi=100)
        FigureCanvasAgg(fig)
    return fig


class FigStore:
    def __init__(self, outdir, prefix):
        self.dir = os.path.join(outdir, "png")
        os.makedirs(self.dir, exist_ok=True)
        self.prefix = prefix
        self.n = 0

    def save(self, fig, name):
        self.n += 1
        fn = f"{self.prefix}_{self.n:02d}_{name}.png"
        path = os.path.join(self.dir, fn)
        with matplotlib.rc_context(RC):
            fig.savefig(path, dpi=PNG_DPI, facecolor="white", bbox_inches="tight")
            buf = io.BytesIO()
            fig.savefig(buf, dpi=HTML_DPI, facecolor="white", bbox_inches="tight", format="png")
        return dict(file=os.path.join("png", fn), b64=base64.b64encode(buf.getvalue()).decode())


def ghz_axis(ax, f):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{x/1e9:g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    narrow = np.log10(max(f[-1], 1) / max(f[0], 1)) < 1.3
    subs = (2, 3, 4, 5, 6, 7, 8, 9) if narrow else (2, 5)
    ax.xaxis.set_minor_formatter(FuncFormatter(
        lambda x, p: f"{x/1e9:g}" if round(x / 10 ** math.floor(math.log10(x))) in subs else ""))
    ax.set_xlim(f[0], f[-1])
    ax.set_xlabel("Frequency (GHz)")
    ax.grid(True, which="major")
    ax.grid(True, which="minor", alpha=0.4)


def mark_design(ax, fdes):
    for fd in fdes:
        ax.axvline(fd, color="#9a9a9a", lw=0.8, ls=(0, (4, 3)), zorder=0)


def shade_unstable(ax, f, mu):
    bad = ~(np.asarray(mu) > 1)
    if not np.any(bad):
        return
    edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(f[a], f[min(b, len(f) - 1)], color=C_BAD, alpha=0.08, lw=0)


def _z_to_g(z):
    with np.errstate(all="ignore"):
        return (z - 1) / (z + 1)


def smith_grid(ax, admittance=False, labels=True):
    ax.set_aspect("equal")
    ax.set_xlim(-1.16, 1.16)
    ax.set_ylim(-1.16, 1.16)
    ax.axis("off")
    t = np.tan(np.linspace(-np.pi / 2 + 1e-4, np.pi / 2 - 1e-4, 1200))
    tp = np.tan(np.linspace(0, np.pi / 2 - 1e-4, 900))
    major_r = [0.2, 0.5, 1.0, 2.0, 5.0]
    major_x = [0.2, 0.5, 1.0, 2.0, 5.0]
    minor_r = [0.1, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.5, 3.0, 4.0, 10.0]
    minor_x = [0.1, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.5, 3.0, 4.0, 10.0]
    sgn = -1 if admittance else 1
    for rr, col, lw in [(r, "#ececec", 0.45) for r in minor_r] + [(r, C_GRID, 0.7) for r in major_r]:
        g = sgn * _z_to_g(rr + 1j * t)
        ax.plot(g.real, g.imag, color=col, lw=lw, zorder=1)
    for xx, col, lw in [(x, "#ececec", 0.45) for x in minor_x] + [(x, C_GRID, 0.7) for x in major_x]:
        for s in (1, -1):
            g = sgn * _z_to_g(tp + 1j * s * xx)
            ax.plot(g.real, g.imag, color=col, lw=lw, zorder=1)
    ax.plot([-1, 1], [0, 0], color=C_GRID, lw=0.7, zorder=1)
    th = np.linspace(0, 2 * np.pi, 720)
    ax.plot(np.cos(th), np.sin(th), color="#7a7a7a", lw=1.1, zorder=2)
    if labels and not admittance:
        for rr in major_r:
            g = _z_to_g(rr)
            ax.text(g.real, 0.012, f"{rr:g}", fontsize=6.5, color=C_TEXT2, rotation=90,
                    ha="right", va="bottom", zorder=3)
        for xx in major_x:
            for s in (1, -1):
                g = _z_to_g(1j * s * xx)
                ax.text(1.075 * g.real, 1.075 * g.imag, f"{'+' if s > 0 else '−'}j{xx:g}",
                        fontsize=6.5, color=C_TEXT2, ha="center", va="center", zorder=3)
        ax.text(-1.075, 0, "0", fontsize=6.5, color=C_TEXT2, ha="center", va="center")
        ax.text(1.075, 0, "∞", fontsize=7.5, color=C_TEXT2, ha="center", va="center")


def gamma_grid(n=401):
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    G = X + 1j * Y
    inside = np.abs(G) < 0.999
    return X, Y, G, inside


def smith_plane(ax, S, plane, fmin, gopt, rn, rows, title, gain_ref_db):
    """plane = 'source' or 'load'. rows = compromise table rows for markers."""
    smith_grid(ax, admittance=SMITH_ADMITTANCE_GRID)
    X, Y, G, inside = gamma_grid()
    handles = []
    with np.errstate(all="ignore"):
        other = gamma_out(S, G) if plane == "source" else gamma_in(S, G)
    unst = inside & ~(np.abs(other) < 1)
    if np.any(unst):
        ax.contourf(X, Y, np.where(inside, unst.astype(float), np.nan), levels=[0.5, 1.5],
                    colors=[C_BAD], alpha=0.13, zorder=2)
        ax.contour(X, Y, np.where(inside, np.abs(other), np.nan), levels=[1.0],
                   colors=[C_BAD], linewidths=1.2, zorder=3)
        handles.append(Patch(facecolor=C_BAD, alpha=0.25, edgecolor=C_BAD,
                             label="unstable region (|Γ_out|≥1)" if plane == "source"
                             else "unstable region (|Γ_in|≥1)"))
    # gain contours
    with np.errstate(all="ignore"):
        gmap = gain_available(S, G) if plane == "source" else gain_power(S, G)
    gdb = np.where(inside & ~unst, db10(gmap), np.nan)
    if np.isfinite(gain_ref_db) and np.any(np.isfinite(gdb)):
        levels = sorted(set(round(gain_ref_db + o, 1) for o in GAIN_CONTOUR_OFFSETS_DB))
        levels = [L for L in levels if np.nanmin(gdb) < L < np.nanmax(gdb)]
        if levels:
            cs = ax.contour(X, Y, gdb, levels=levels, colors=[COLORS[1] if plane == "source" else COLORS[2]],
                            linewidths=0.9, zorder=4)
            ax.clabel(cs, fmt=lambda v: f"{v:.1f} dB", fontsize=6.5, inline=True)
            handles.append(Line2D([], [], color=COLORS[1] if plane == "source" else COLORS[2], lw=1,
                                  label=("constant G_A (dB)" if plane == "source"
                                         else "constant G_P (dB)")))
    # noise contours
    if plane == "source" and np.isfinite(fmin) and np.isfinite(rn):
        nf = np.where(inside, db10(nf_factor_gamma(fmin, gopt, rn, G)), np.nan)
        nfmin_db = 10 * np.log10(fmin)
        lv = [round(nfmin_db + v, 3) for v in NF_CIRCLES_DB]
        cs = ax.contour(X, Y, nf, levels=lv, colors=[COLORS[0]], linewidths=1.0, zorder=5)
        ax.clabel(cs, fmt=lambda v: f"{v:.2f}", fontsize=6.5, inline=True)
        handles.append(Line2D([], [], color=COLORS[0], lw=1,
                              label="constant NF (dB): NFmin + " +
                                    ", ".join(f"{v:g}" for v in NF_CIRCLES_DB)))
    # markers
    s11, s12, s21, s22 = s_parts(S)

    def mk(g, m, col, lab, ms=7, z=8):
        if np.isfinite(g) and abs(g) <= 1.0:
            ax.plot(g.real, g.imag, m, color=col, mec="white", mew=0.8, ms=ms, zorder=z)
            handles.append(Line2D([], [], marker=m, color=col, ls="", mec="white", ms=ms, label=lab))

    if plane == "source":
        if np.isfinite(gopt):
            mk(gopt, "*", COLORS[0], "Γ_opt (NFmin)", ms=12, z=9)
        mk(np.conj(s11), "D", "#555555", "S11*")
        gms, _ = conj_match(S)
        mk(complex(gms), "s", COLORS[6], "Γ_ms (max gain)")
    else:
        mk(np.conj(s22), "D", "#555555", "S22*")
        _, gml = conj_match(S)
        mk(complex(gml), "s", COLORS[6], "Γ_mL (max gain)")
    first = True
    placed = []
    for r in rows:
        if r["dnf"] <= 0:
            continue
        g = r["gs"] if plane == "source" else r["gl"]
        if np.isfinite(g):
            ax.plot(g.real, g.imag, "o", color=COLORS[3], mec=C_TEXT, mew=0.6, ms=5.5, zorder=8)
            if any(abs(g - q) < 0.035 for q in placed):
                continue
            placed.append(g)
            ax.annotate(f"+{r['dnf']:g}", (g.real, g.imag), xytext=(4, 3), textcoords="offset points",
                        fontsize=6.5, color=C_TEXT, zorder=9)
            if first:
                handles.append(Line2D([], [], marker="o", color=COLORS[3], mec=C_TEXT, ls="", ms=5.5,
                                      label="NF/G_A compromise (+ΔNF dB)" if plane == "source"
                                      else "Γ_L = Γ_out* of the compromise"))
                first = False
    r0 = next((r for r in rows if r["dnf"] <= 0), None)
    if plane == "load" and np.isfinite(gopt):
        if r0 is not None and np.isfinite(r0["gl"]):
            mk(r0["gl"], "*", COLORS[0], "Γ_L = Γ_out* for Γ_s = Γ_opt", ms=11)
        else:
            g = complex(np.conj(gamma_out(S, gopt)))
            if np.isfinite(g) and abs(g) <= 1:
                ax.plot(g.real, g.imag, "*", ms=11, mfc="none", mec=COLORS[0], mew=1.2, zorder=8)
                handles.append(Line2D([], [], marker="*", ls="", ms=11, mfc="none", mec=COLORS[0],
                                      label="Γ_out* for Γ_s = Γ_opt (outside margin)"))
            elif np.isfinite(g):
                handles.append(Line2D([], [], ls="", label=f"Γ_out* for Γ_opt: |Γ| = {abs(g):.2f} > 1"))
    if plane == "source" and rows and not any(np.isfinite(r["gs"]) and r["dnf"] > 0 for r in rows):
        handles.append(Line2D([], [], ls="", label=f"no compromise point within |Γ| ≤ {GAMMA_MARGIN:g}"))
    ax.plot(0, 0, "+", color=C_TEXT2, ms=7, zorder=7)
    ax.set_title(title, pad=4)
    return handles


def fig_smith_pair(store, S, fmin, gopt, rn, rows, f0, tag, label, name):
    fig = new_fig(12.4, 7.2)
    with matplotlib.rc_context(RC):
        a1 = fig.add_axes([0.02, 0.17, 0.46, 0.74])
        a2 = fig.add_axes([0.52, 0.17, 0.46, 0.74])
        r0 = next((r for r in rows if r["dnf"] <= 0), None)
        gref = db10(r0["ga"]) if r0 is not None and np.isfinite(r0["ga"]) else np.nan
        if not np.isfinite(gref):
            mg = max_gains(S)
            gref = float(db10(mg["gmax"])) - 3
        h1 = smith_plane(a1, S, "source", fmin, gopt, rn, rows, "Source plane  (Γ_s)", gref)
        h2 = smith_plane(a2, S, "load", fmin, gopt, rn, rows, "Load plane  (Γ_L)", gref)
        a1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=7.5)
        a2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=7.5)
        fig.suptitle(f"{label}  ·  {f0/1e9:.4g} GHz  ·  {tag}", fontsize=11, fontweight="bold",
                     color=C_TEXT, y=0.985)
    return store.save(fig, name)


def no_data(ax, txt="no data"):
    ax.text(0.5, 0.5, txt, transform=ax.transAxes, ha="center", va="center", color=C_TEXT2)


def fig_gains(store, B, fdes, label, ft, fmax):
    f = B["f"]
    fig = new_fig(10, 5.2)
    with matplotlib.rc_context(RC):
        ax = fig.add_subplot(111)
        s21 = s_parts(B["S"])[2]
        ax.plot(f, db20(s21), color=COLORS[0], label="|S21|² (50 Ω)")
        msg = db10(B["msg"])
        mag = db10(B["mag"])
        ax.plot(f, np.where(np.isfinite(mag), np.nan, msg), color=COLORS[1], ls=(0, (5, 2)),
                label="MSG (K ≤ 1)")
        ax.plot(f, mag, color=COLORS[1], label="MAG (K > 1)")
        ax.plot(f, db10(B["U"]), color=COLORS[6], lw=1.3, label="Mason's U")
        if "gass" in B:
            ax.plot(B["fn"], db10(B["gass"]), color=COLORS[2], label="G_ass (G_A at Γ_opt)")
        shade_unstable(ax, f, B["mu"])
        mark_design(ax, fdes)
        ghz_axis(ax, f)
        ax.set_ylabel("Gain (dB)")
        ttl = f"{label}: gains"
        extra = []
        if np.isfinite(ft):
            extra.append(f"f_T ≈ {ft/1e9:.3g} GHz")
        if np.isfinite(fmax):
            extra.append(f"f_max ≈ {fmax/1e9:.3g} GHz")
        if extra:
            ttl += "   (" + ", ".join(extra) + ", extrapolated)"
        ax.set_title(ttl, loc="left")
        ax.legend(loc="upper right", ncol=2)
        vals = np.concatenate([db20(s21), msg])
        vals = vals[np.isfinite(vals)]
        if vals.size:
            yl = np.percentile(vals, [1, 99])
            ax.set_ylim(min(-5, yl[0] - 3), yl[1] + 6)
        ax.text(0.005, 0.01, "light red = potentially unstable (μ < 1); dashed lines = design frequencies",
                transform=ax.transAxes, fontsize=7, color=C_TEXT2)
    return store.save(fig, "gains")


def fig_stability(store, B, fdes, label, stab_B=None, stab_name=None):
    f = B["f"]
    fig = new_fig(10, 6.4)
    with matplotlib.rc_context(RC):
        ax = fig.add_subplot(211)
        ax.plot(f, B["mu"], color=COLORS[0], label="μ (source side)")
        ax.plot(f, B["mu2"], color=COLORS[2], ls=(0, (5, 2)), label="μ' (load side)")
        if stab_B is not None:
            ax.plot(stab_B["f"], stab_B["mu"], color=COLORS[1], label=f"μ with {stab_name}")
        ax.axhline(1, color=C_BAD, lw=0.9)
        ax.axhline(MU_TARGET, color=C_BAD, lw=0.7, ls=":")
        shade_unstable(ax, f, B["mu"])
        mark_design(ax, fdes)
        ghz_axis(ax, f)
        ax.set_xlabel("")
        ax.set_ylabel("μ, μ'")
        top = np.nanmax(np.concatenate([B["mu"], B["mu2"]] + ([stab_B["mu"]] if stab_B else [])))
        ax.set_ylim(0, max(1.6, min(top * 1.05, 4)))
        ax.set_title(f"{label}: stability  (μ > 1 = unconditionally stable)", loc="left")
        ax.legend(loc="upper left", ncol=3)
        ax2 = fig.add_subplot(212)
        ax2.plot(f, B["K"], color=COLORS[0], label="K (Rollett)")
        ax2.plot(f, B["delta"], color=COLORS[6], label="|Δ|")
        if stab_B is not None:
            ax2.plot(stab_B["f"], stab_B["K"], color=COLORS[1], label=f"K with {stab_name}")
        ax2.axhline(1, color=C_BAD, lw=0.9)
        shade_unstable(ax2, f, B["mu"])
        mark_design(ax2, fdes)
        ghz_axis(ax2, f)
        kk = np.concatenate([B["K"]] + ([stab_B["K"]] if stab_B else []))
        ax2.set_ylim(max(np.nanmin(kk) - 0.1, -1.0), min(max(np.nanmax(kk) * 1.05, 1.6), 4.0))
        ax2.set_ylabel("K, |Δ|")
        ax2.legend(loc="upper left", ncol=3)
        fig.tight_layout()
    return store.save(fig, "stability")


def _break_wrap(deg):
    deg = np.array(deg, float)
    jump = np.concatenate([[False], np.abs(np.diff(deg)) > 180])
    deg[jump] = np.nan
    return deg


def fig_noise(store, B, fdes, label, stab_B=None, stab_name=None):
    fn = B["fn"]
    fig = new_fig(11, 9.6)
    with matplotlib.rc_context(RC):
        axs = [fig.add_subplot(3, 2, i + 1) for i in range(6)]
        a, b, c, e, g, h = axs
        a.plot(fn, db10(B["fmin"]), color=COLORS[0], label="NFmin")
        a.plot(fn, db10(B["nf50"]), color=COLORS[1], label="NF @ 50 Ω source")
        if stab_B is not None and "fmin" in stab_B:
            a.plot(stab_B["fn"], db10(stab_B["fmin"]), color=COLORS[2], ls=(0, (5, 2)),
                   label="NFmin, stabilized device")
        a.set_ylabel("dB")
        a.set_title("Noise figure", loc="left")
        a.legend(loc="upper left")
        b.plot(fn, B["rn"], color=COLORS[0], label="R_n")
        if stab_B is not None and "rn" in stab_B:
            b.plot(stab_B["fn"], stab_B["rn"], color=COLORS[2], ls=(0, (5, 2)), label="R_n, stabilized")
            b.legend(loc="upper left")
        b.set_ylabel("Ω")
        b.set_ylim(bottom=0)
        b.set_title("Equivalent noise resistance R_n", loc="left")
        c.plot(fn, np.abs(B["gopt"]), color=COLORS[0])
        c.set_ylabel("|Γ_opt|")
        c.set_title("|Γ_opt|", loc="left")
        e.plot(fn, _break_wrap(np.degrees(np.angle(B["gopt"]))), color=COLORS[0])
        e.set_ylabel("degrees")
        e.set_title("∠Γ_opt", loc="left")
        zo = g2z(B["gopt"])
        g.plot(fn, zo.real, color=COLORS[0], label="R_opt")
        g.plot(fn, zo.imag, color=COLORS[1], label="X_opt")
        g.axhline(0, color="#999999", lw=0.6)
        g.set_ylabel("Ω")
        g.set_title("Z_opt = R_opt + jX_opt", loc="left")
        g.legend(loc="best")
        h.plot(fn, db10(B["gass"]), color=COLORS[2], label="G_ass (G_A at Γ_opt)")
        h.plot(fn, db10(1 + B["M"]), color=COLORS[6], label="noise measure 10·log(1+M)")
        h.set_ylabel("dB")
        h.set_title("Associated gain and noise measure", loc="left")
        h.legend(loc="center right")
        for x in axs:
            mark_design(x, fdes)
            ghz_axis(x, fn)
        for x in axs[:4]:
            x.set_xlabel("")
        fig.suptitle(f"{label}: noise parameters ({fn[0]/1e9:.3g}–{fn[-1]/1e9:.3g} GHz)",
                     fontsize=10, fontweight="bold", x=0.01, ha="left")
        fig.tight_layout()
    return store.save(fig, "noise")


def fig_sparams(store, B, fdes, label):
    f, S = B["f"], B["S"]
    s11, s12, s21, s22 = s_parts(S)
    fig = new_fig(12, 5.6)
    with matplotlib.rc_context(RC):
        a = fig.add_axes([0.01, 0.1, 0.40, 0.8])
        smith_grid(a)
        a.plot(s11.real, s11.imag, color=COLORS[0], label="S11")
        a.plot(s22.real, s22.imag, color=COLORS[1], label="S22")
        for x, col in ((s11, COLORS[0]), (s22, COLORS[1])):
            a.plot(x[0].real, x[0].imag, "o", color=col, ms=5, mec="white")
            a.plot(x[-1].real, x[-1].imag, "s", color=col, ms=5, mec="white")
        a.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2,
                 title=f"● {f[0]/1e9:.3g} GHz   ■ {f[-1]/1e9:.3g} GHz", title_fontsize=7.5)
        a.set_title("S11, S22", pad=4)
        b = fig.add_axes([0.50, 0.12, 0.47, 0.78])
        b.plot(f, db20(s21), color=COLORS[0], label="|S21|")
        b.plot(f, db20(s12), color=COLORS[1], label="|S12|")
        b.plot(f, db20(s11), color=COLORS[2], label="|S11|")
        b.plot(f, db20(s22), color=COLORS[6], label="|S22|")
        mark_design(b, fdes)
        ghz_axis(b, f)
        b.set_ylabel("dB")
        b.legend(loc="lower left", ncol=4)
        b.set_title("Magnitudes", loc="left")
        fig.suptitle(f"{label}: S-parameters (Z0 = {Z0:g} Ω)", fontsize=10, fontweight="bold",
                     x=0.01, ha="left")
    return store.save(fig, "sparams")


def fig_trajectory(store, B, fdes, label):
    fn = B["fn"]
    Sn = B["Sn"]
    s11, s12, s21, s22 = s_parts(Sn)
    fig = new_fig(7.4, 7.6)
    with matplotlib.rc_context(RC):
        a = fig.add_axes([0.03, 0.12, 0.94, 0.82])
        smith_grid(a)
        a.plot(B["gopt"].real, B["gopt"].imag, color=COLORS[0], lw=2, label="Γ_opt")
        a.plot(np.conj(s11).real, np.conj(s11).imag, color=COLORS[1], label="S11* (conj. input match)")
        a.plot(np.conj(s22).real, np.conj(s22).imag, color=COLORS[2], label="S22*")
        for fd in fdes:
            if fn[0] <= fd <= fn[-1]:
                g = interp_complex(fn, B["gopt"], [fd])[0]
                a.plot(g.real, g.imag, "o", color=COLORS[0], mec="white", ms=6, zorder=6)
                a.annotate(f"{fd/1e9:.3g} GHz", (g.real, g.imag), xytext=(5, 4),
                           textcoords="offset points", fontsize=7, color=C_TEXT)
                g2 = interp_complex(fn, np.conj(s11), [fd])[0]
                a.plot(g2.real, g2.imag, "o", color=COLORS[1], mec="white", ms=5, zorder=6)
        a.plot(B["gopt"][0].real, B["gopt"][0].imag, ">", color=COLORS[0], ms=6)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
        a.set_title(f"{label}: Γ_opt vs S11* ({fn[0]/1e9:.3g}–{fn[-1]/1e9:.3g} GHz)\n"
                    "distance between the curves = input mismatch of a noise-matched stage",
                    fontsize=9)
    return store.save(fig, "trajectory")


def fig_pareto(store, curves, label, tag):
    fig = new_fig(8.6, 4.8)
    with matplotlib.rc_context(RC):
        ax = fig.add_subplot(111)
        for i, (f0, x, ga, nfmin_db) in enumerate(curves):
            col = COLORS[i % len(COLORS)]
            lab = f"{f0/1e9:.4g} GHz" + ("" if np.any(np.isfinite(ga)) else " (no point within the margin)")
            ax.plot(nfmin_db + x, db10(ga), color=col, label=lab)
            if np.isfinite(ga[0]):
                ax.plot(nfmin_db, db10(ga[0]), "*", color=col, ms=10, mec="white")
        ax.set_xlabel("Noise figure NF (dB)")
        ax.set_ylabel("Max. available gain G_A on the NF circle (dB)")
        ax.grid(True)
        ax.legend(title="design frequency", loc="lower right")
        ax.set_title(f"{label}: NF / G_A trade-off ({tag}), ★ = Γ_opt;  "
                     f"stability margin |Γ| ≤ {GAMMA_MARGIN:g}", loc="left", fontsize=9.5)
    return store.save(fig, f"pareto_{tag.split()[0]}")


def fig_stab_sweep(store, study, label, chosen, has_noise):
    sw = study["sweep"]
    fig = new_fig(11.5, 8.2)
    ylab = (f"system NF (dB), mean over design f\n(next stage NF = {NEXT_STAGE_NF_DB:g} dB)"
            if has_noise else "−Gmax (dB), mean over design f")
    with matplotlib.rc_context(RC):
        a = fig.add_subplot(221)
        b = fig.add_subplot(223, sharex=a)
        c = fig.add_subplot(122)
        for i, (topo, rows) in enumerate(sw.items()):
            R = np.array([r["R"] for r in rows])
            mu = np.array([r["mu_min"] for r in rows])
            sc = np.array([r["score"] for r in rows])
            col = COLORS[i % len(COLORS)]
            ls = (0, (2, 2)) if topo == "B_SERIES_R" else "-"
            a.plot(R, mu, color=col, ls=ls, marker="o", ms=3, label=topo)
            b.plot(R, sc, color=col, ls=ls, marker="o", ms=3, label=topo)
        for ax in (a,):
            ax.axhline(1, color=C_BAD, lw=0.9)
            ax.axhline(MU_TARGET, color=C_BAD, lw=0.7, ls=":")
            ax.axhline(study["mu0"], color="#888888", lw=0.8, ls=(0, (6, 3)))
            ax.text(0.99, study["mu0"], "no stabilization", transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=7, color=C_TEXT2)
        b.axhline(study["base"]["score"], color="#888888", lw=0.8, ls=(0, (6, 3)))
        a.set_xscale("log")
        a.set_ylabel("min μ over the stability range")
        a.set_ylim(min(0, np.nanmin([r["mu_min"] for v in sw.values() for r in v] + [0])), 2.2)
        a.grid(True, which="both", alpha=0.6)
        a.legend(ncol=2, loc="upper left", fontsize=7)
        a.set_title("Single elements", loc="left")
        b.set_xscale("log")
        b.set_xlabel("Resistor value (Ω)")
        b.set_ylabel(ylab)
        b.grid(True, which="both", alpha=0.6)
        allsc = [r["score"] for v in sw.values() for r in v] + [r["score"] for r in study["combos"]]
        allsc = np.array([x for x in allsc if np.isfinite(x)])
        if allsc.size:
            b.set_ylim(np.nanmin(allsc) - 0.1, min(np.nanpercentile(allsc, 95) + 0.3, np.nanmin(allsc) + 4))
        # combos scatter
        cm = np.array([r["mu_min"] for r in study["combos"]])
        cs = np.array([r["score"] for r in study["combos"]])
        if cm.size:
            okm = cm >= MU_TARGET
            c.scatter(cm[~okm], cs[~okm], s=14, color="#b9b9b9", label="combination (μ below target)")
            c.scatter(cm[okm], cs[okm], s=16, color=COLORS[0], label="combination (μ ≥ target)")
        for i, (topo, rows) in enumerate(sw.items()):
            c.scatter([r["mu_min"] for r in rows], [r["score"] for r in rows], s=12, marker="^",
                      color=COLORS[i % len(COLORS)], alpha=0.8)
        c.scatter([study["base"]["mu_min"]], [study["base"]["score"]], marker="x", s=50, color=C_TEXT,
                  label="no stabilization")
        if chosen:
            c.scatter([chosen["mu_min"]], [chosen["score"]], s=160, facecolors="none", edgecolors=C_TEXT,
                      linewidths=1.6, label="selected")
            for ax, x in ((a, chosen.get("R")), (b, chosen.get("R"))):
                pass
        c.axvline(1, color=C_BAD, lw=0.9)
        c.axvline(MU_TARGET, color=C_BAD, lw=0.7, ls=":")
        c.set_xlabel("min μ over the stability range")
        c.set_ylabel(ylab)
        c.grid(True, alpha=0.6)
        if allsc.size:
            c.set_ylim(np.nanmin(allsc) - 0.1, min(np.nanpercentile(allsc, 95) + 0.3, np.nanmin(allsc) + 4))
        c.set_xlim(left=max(-0.5, np.nanmin(np.concatenate([cm, [study["mu0"]]])) - 0.1) if cm.size else None)
        c.legend(loc="upper right", fontsize=7)
        c.set_title("All options (▲ single elements, ● combinations)", loc="left")
        fig.suptitle(f"{label}: stabilization study – lower-right is better", fontsize=10,
                     fontweight="bold", x=0.01, ha="left")
        fig.tight_layout()
    return store.save(fig, "stab_sweep")


def fig_amp_response(store, curves, f0, label, fdes):
    """curves: list of (name, net_zoom (with noise), net_full)."""
    fig = new_fig(11, 7.2)
    with matplotlib.rc_context(RC):
        axs = [fig.add_subplot(2, 2, i + 1) for i in range(4)]
        for i, (nm, nz, nfull) in enumerate(curves):
            col = COLORS[i % len(COLORS)]
            s11, s12, s21, s22 = s_parts(nz.S)
            axs[0].plot(nz.f, db20(s21), color=col, label=nm)
            axs[1].plot(nz.f, db20(s11), color=col, label=nm)
            axs[1].plot(nz.f, db20(s22), color=col, ls=(0, (4, 2)), lw=1.2)
            axs[2].plot(nz.f, nz.nf_db(0.0), color=col, label=nm)
            axs[3].plot(nfull.f, stability(nfull.S)["mu"], color=col, label=nm)
        axs[0].set_ylabel("|S21| (dB)")
        axs[0].set_title("Gain", loc="left")
        axs[1].set_ylabel("dB")
        axs[1].set_title("|S11| (solid), |S22| (dashed)", loc="left")
        axs[2].set_ylabel("NF (dB)")
        axs[2].set_title("Noise figure (50 Ω source)", loc="left")
        axs[3].set_ylabel("μ")
        axs[3].axhline(1, color=C_BAD, lw=0.9)
        axs[3].set_title("Stability of the whole amplifier (full model range)", loc="left")
        top = max([np.nanmax(stability(c[2].S)["mu"]) for c in curves] + [1.5])
        bot = min([np.nanmin(stability(c[2].S)["mu"]) for c in curves] + [0])
        axs[3].set_ylim(max(bot - 0.1, -1), min(top * 1.05, 4))
        fz = curves[0][1].f
        for k, ax in enumerate(axs):
            ghz_axis(ax, curves[0][2].f if k == 3 else fz)
            ax.axvline(f0, color="#9a9a9a", lw=0.8, ls=(0, (4, 3)))
        v = np.concatenate([db20(s_parts(c[1].S)[2]) for c in curves])
        if np.any(np.isfinite(v)):
            axs[0].set_ylim(np.nanmax(v) - 25, np.nanmax(v) + 3)
        axs[1].set_ylim(-35, 3)
        vv = np.concatenate([c[1].nf_db(0.0) for c in curves])
        if np.any(np.isfinite(vv)):
            vmin = np.nanmin(vv)
            axs[2].set_ylim(max(0, vmin - 0.2), vmin + 3)
        else:
            no_data(axs[2], "no noise data in this range")
        axs[0].legend(loc="lower center", fontsize=7)
        fig.suptitle(f"{label}: amplifier with simple matching for {f0/1e9:.4g} GHz "
                     "(bias network not included)", fontsize=10, fontweight="bold", x=0.01, ha="left")
        fig.tight_layout()
    return store.save(fig, f"amp_{f0/1e6:.0f}MHz")


def fig_compare(store, devs, fdes):
    fig = new_fig(11, 7.4)
    with matplotlib.rc_context(RC):
        axs = [fig.add_subplot(2, 2, i + 1) for i in range(4)]
        fall = []
        for i, (lab, B) in enumerate(devs):
            col = COLORS[i % len(COLORS)]
            fall.append(B["f"])
            if "fn" in B:
                axs[0].plot(B["fn"], db10(B["fmin"]), color=col, label=lab)
                axs[1].plot(B["fn"], db10(B["gass"]), color=col, label=lab)
            axs[2].plot(B["f"], db10(B["gmax"]), color=col, label=lab)
            axs[3].plot(B["f"], B["mu"], color=col, label=lab)
        f = np.concatenate(fall)
        rng = np.array([np.nanmin(f), np.nanmax(f)])
        for ax, t, y in zip(axs, ["NFmin", "Associated gain G_ass", "MAG / MSG", "Stability μ"],
                            ["dB", "dB", "dB", "μ"]):
            ghz_axis(ax, rng)
            mark_design(ax, fdes)
            ax.set_title(t, loc="left")
            ax.set_ylabel(y)
        axs[3].axhline(1, color=C_BAD, lw=0.9)
        mus = np.concatenate([B["mu"] for _, B in devs])
        axs[3].set_ylim(min(0, np.nanmin(mus) - 0.1), min(max(2.0, np.nanmax(mus) * 1.05), 5.0))
        axs[0].legend(loc="upper left", fontsize=7)
        fig.tight_layout()
    return store.save(fig, "comparison")


# =============================================================================
# 8. HTML
# =============================================================================
CSS = """
body{font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#191919;margin:0;background:#f6f6f4}
main{max-width:1180px;margin:0 auto;padding:24px 28px 60px;background:#fff}
h1{font-size:24px;margin:8px 0 4px} h2{font-size:19px;margin:34px 0 8px;border-bottom:2px solid #e2e2e2;padding-bottom:4px}
h3{font-size:15px;margin:22px 0 6px} p,li{font-size:14px;line-height:1.5}
.sub{color:#666;font-size:13px} .note{color:#555;font-size:13px}
table{border-collapse:collapse;margin:8px 0 14px;font-size:12.5px}
th,td{border:1px solid #ddd;padding:4px 7px;text-align:right;white-space:nowrap}
th{background:#f1f3f5;text-align:center} td.l,th.l{text-align:left}
tr.hl td{background:#fff8e1}
.cards{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}
.card{border:1px solid #e1e1e1;border-radius:8px;padding:10px 14px;min-width:150px;background:#fcfcfc}
.card .v{font-size:20px;font-weight:600} .card .k{font-size:12px;color:#666}
figure{margin:12px 0 18px} figure img{max-width:100%;border:1px solid #eee}
figcaption{font-size:12.5px;color:#555;margin-top:4px}
.box{border-left:4px solid #257de0;background:#f3f8fe;padding:8px 12px;margin:10px 0;font-size:13.5px}
.warn{border-left-color:#f2a600;background:#fff8e6} .err{border-left-color:#d93a3a;background:#fdeeee}
.ok{color:#008a17;font-weight:600} .bad{color:#c62828;font-weight:600}
nav ol{columns:2;font-size:13.5px} code{background:#f2f2f2;padding:0 3px;border-radius:3px}
.scroll{overflow-x:auto}
"""


def esc(s):
    return html.escape(str(s))


def fmt(x, nd=2, unit=""):
    try:
        if x is None or not np.isfinite(x):
            return "n/a"
    except TypeError:
        return esc(x)
    return f"{x:.{nd}f}{unit}"


def fmt_g(g):
    if g is None or not np.isfinite(g):
        return "n/a"
    return f"{abs(g):.3f} ∠ {math.degrees(np.angle(g)):.1f}°"


def fmt_z(g):
    if g is None or not np.isfinite(g):
        return "n/a"
    z = complex(g2z(g))
    if not np.isfinite(z):
        return "∞"
    return f"{z.real:.1f} {'+' if z.imag >= 0 else '−'} j{abs(z.imag):.1f}"


def _is_num(c):
    t = re.sub(r"<[^>]+>", "", str(c)).strip()
    return bool(re.match(r"^([-+−<>≈]?\s*[0-9.]|n/a$|–$|−∞$|∞$|#)", t))


def table(head, rows, cls_first_left=True, hl=None):
    h = "<div class='scroll'><table><tr>" + "".join(
        f"<th class='{'l' if (i == 0 and cls_first_left) else ''}'>{c}</th>" for i, c in enumerate(head)) + "</tr>"
    for k, r in enumerate(rows):
        h += f"<tr class='{'hl' if hl and hl(k, r) else ''}'>" + "".join(
            f"<td class='{'l' if ((i == 0 and cls_first_left) or not _is_num(c)) else ''}'>{c}</td>"
            for i, c in enumerate(r)) + "</tr>"
    return h + "</table></div>"


def fmt_rl(x_lin):
    """Reflection magnitude in dB, very small values as '< −60'."""
    try:
        x = float(x_lin)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(x):
        return "n/a"
    if x <= 1e-3:
        return "< −60"
    return f"{20*np.log10(x):.1f}"


def fig_html(img, caption):
    if not img:
        return ""
    return (f"<figure><a href='{esc(img['file'])}' target='_blank' title='open the 300-dpi PNG'>"
            f"<img src='data:image/png;base64,{img['b64']}' alt='{esc(caption[:60])}'></a>"
            f"<figcaption>{caption} <span class='sub'>[PNG: <code>{esc(img['file'])}</code>]</span>"
            f"</figcaption></figure>")


class Report:
    def __init__(self, title, issues):
        self.title, self.issues = title, issues
        self.sections = []           # (id, title, html)

    def add(self, sid, title, body):
        self.sections.append((sid, title, body))

    def run(self, sid, title, fn, *a, **k):
        try:
            body = fn(*a, **k)
            if body is not None:
                self.add(sid, title, body)
            return True
        except Exception as e:
            tb = traceback.format_exc(limit=4)
            self.issues.error(title, f"{type(e).__name__}: {e}")
            self.add(sid, title, f"<div class='box err'>This section could not be generated: "
                                 f"<b>{esc(type(e).__name__)}: {esc(e)}</b><pre class='note'>{esc(tb)}</pre></div>")
            return False

    def html(self, header_html):
        nav = "<nav><b>Contents</b><ol>" + "".join(
            f"<li><a href='#{sid}'>{esc(t)}</a></li>" for sid, t, _ in self.sections) + "</ol></nav>"
        body = "".join(f"<section id='{sid}'><h2>{esc(t)}</h2>{h}</section>" for sid, t, h in self.sections)
        return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
                f"<title>{esc(self.title)}</title><style>{CSS}</style></head><body><main>"
                f"{header_html}{nav}{body}</main></body></html>")


def issues_html(issues):
    if not issues.items:
        return "<p class='ok'>No warnings.</p>"
    rows = []
    for lvl, where, msg in issues.items:
        col = {"error": "bad", "warning": ""}.get(lvl, "note")
        rows.append([f"<span class='{col}'>{esc(lvl)}</span>", esc(where), f"<span style='white-space:normal'>{esc(msg)}</span>"])
    return table(["Level", "Where", "Message"], rows)


# =============================================================================
# 9. REPORT FOR ONE MODEL
# =============================================================================
def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(head)
        for r in rows:
            w.writerow(r)


def write_s2p_noise(path, net, comment):
    """Touchstone v1 (MA, Hz) with noise block (Rn normalised to Z0)."""
    S = net.S
    fmin, gopt, rn, _ = net.noise_params()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"! {comment}\n! written by lna_report.py v{VERSION} {dt.datetime.now():%Y-%m-%d %H:%M}\n")
        fh.write(f"# HZ S MA R {Z0:g}\n")
        for i, f in enumerate(net.f):
            s = S[i]
            if not np.all(np.isfinite(s)):
                continue
            vals = []
            for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
                vals += [abs(s[a, b]), math.degrees(np.angle(s[a, b]))]
            fh.write(f"{f:.6e} " + " ".join(f"{v:.6g}" for v in vals) + "\n")
        ok = np.isfinite(fmin) & np.isfinite(gopt) & np.isfinite(rn)
        if np.any(ok):
            fh.write("! noise: f  NFmin(dB)  |Gopt|  ang(Gopt)  Rn/Z0\n")
            for i in np.flatnonzero(ok):
                fh.write(f"{net.f[i]:.6e} {10*np.log10(fmin[i]):.4f} {abs(gopt[i]):.4f} "
                         f"{math.degrees(np.angle(gopt[i])):.2f} {rn[i]/Z0:.5f}\n")


def pick_smith_freqs(fdes):
    if SMITH_FREQS_HZ:
        return list(SMITH_FREQS_HZ)
    if len(fdes) <= MAX_SMITH_FREQS:
        return list(fdes)
    idx = np.unique(np.round(np.linspace(0, len(fdes) - 1, MAX_SMITH_FREQS)).astype(int))
    return [fdes[i] for i in idx]


def analyse_model(mcfg, base_dir, out_root):
    issues = Issues()
    path = mcfg["file"]
    if not os.path.isabs(path):
        path = os.path.join(base_dir, path)
    log(f"Model: {path}")
    d = load_device(path, mcfg.get("label"), issues)
    outdir = os.path.join(out_root, d.name)
    os.makedirs(os.path.join(outdir, "csv"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "s2p"), exist_ok=True)
    store = FigStore(outdir, d.name)
    rep = Report(f"LNA transistor report – {d.label}", issues)
    ctx = dict(d=d, issues=issues, store=store, outdir=outdir)

    # ---- design frequencies ----------------------------------------------------
    fdes_req = [float(x) for x in (mcfg.get("design_freqs_hz") or DESIGN_FREQS_HZ)]
    fdes = []
    for fd in sorted(set(fdes_req)):
        if d.f[0] <= fd <= d.f[-1]:
            fdes.append(fd)
        else:
            issues.warn("design frequencies", f"{fd/1e9:.4g} GHz is outside the S-parameter range "
                        f"({d.f[0]/1e9:.4g}–{d.f[-1]/1e9:.4g} GHz) – skipped")
    if d.has_noise:
        for fd in fdes:
            if not (d.fn[0] <= fd <= d.fn[-1]):
                issues.warn("design frequencies", f"{fd/1e9:.4g} GHz is outside the noise-data range "
                            f"({d.fn[0]/1e9:.4g}–{d.fn[-1]/1e9:.4g} GHz) – gain/stability only")
    fdes = np.array(fdes)
    ctx["fdes"] = fdes

    # ---- frequency grids ------------------------------------------------------------
    fs = d.f
    if STAB_F_RANGE_HZ:
        sel = (fs >= STAB_F_RANGE_HZ[0]) & (fs <= STAB_F_RANGE_HZ[1])
        if np.sum(sel) >= 3:
            fs_stab = fs[sel]
        else:
            fs_stab = fs
            issues.warn("settings", "STAB_F_RANGE_HZ does not overlap the model – full range used")
    else:
        fs_stab = fs
    raw_full = device_net(d, fs)
    raw_noise = device_net(d, d.fn) if d.has_noise else None
    B = band_data(d, raw_full, raw_noise)
    ctx["B"] = B
    ft, fmax, _, _ = estimate_ft_fmax(fs, B["h21"], B["U"])
    ctx["ft"], ctx["fmax"] = ft, fmax

    # ---- stabilization ------------------------------------------------------------------
    ctx["stab"] = None
    ctx["study"] = None
    fd_eval = fdes if len(fdes) else fs[[len(fs) // 2]]
    if STABILIZATION is None:
        issues.info("stabilization", "STABILIZATION = None – the raw device is used everywhere")
    else:
        try:
            log("   stabilization study ...")
            study = stab_study(d, fs_stab, fd_eval, issues)
            ctx["study"] = study
            if isinstance(STABILIZATION, dict):
                topo = STABILIZATION["topology"]
                if topo == "COMBO":
                    p = dict(C_block=STAB_COMBO["C_block"])
                    p.update({k: v for k, v in STABILIZATION.items() if k != "topology"})
                    R = 0.0
                else:
                    p = dict(STAB_TOPOLOGIES[topo])
                    p.update({k: v for k, v in STABILIZATION.items() if k not in ("topology", "R")})
                    R = float(STABILIZATION["R"])
                r = stab_eval(device_net(d, fs_stab), device_net(d, fd_eval), topo, R, p, d.has_noise)
                ctx["stab"] = dict(topo=topo, R=R, p=p, rec=r, mu_min=r["mu_min"], auto=False, reached=None)
            elif study["mu0"] >= MU_TARGET:
                issues.info("stabilization", f"the device already has μ ≥ {MU_TARGET} over the "
                            "stability range – no stabilization applied")
            else:
                best, reached = choose_stab(study, d.has_noise)
                if best is not None:
                    topo, r = best
                    p = r["p"] if topo == "COMBO" else STAB_TOPOLOGIES[topo]
                    ctx["stab"] = dict(topo=topo, R=r["R"], p=p, rec=r, mu_min=r["mu_min"],
                                       auto=True, reached=reached)
                    if not reached:
                        issues.warn("stabilization", f"no studied option reaches μ ≥ {MU_TARGET}; the most "
                                    f"stable one is used (min μ = {r['mu_min']:.3f})")
                    if topo == "B_SERIES_R":
                        issues.warn("stabilization", "a base series resistor was selected – it adds noise "
                                    "directly at the input")
        except Exception as e:
            issues.error("stabilization", f"{type(e).__name__}: {e}")
            ctx["stab"] = None
    st = ctx["stab"]
    if st:
        st["name"] = stab_name(st["topo"], st["R"], st["p"])
        log(f"   stabilization: {st['name']} (min mu = {st['mu_min']:.3f})")
        stab_full = stabilized(raw_full, st["topo"], st["R"], st["p"])
        stab_noise = stabilized(raw_noise, st["topo"], st["R"], st["p"]) if raw_noise else None
        ctx["Bs"] = band_data(d, stab_full, stab_noise)
        ctx["stab_full"], ctx["stab_noise"] = stab_full, stab_noise
    else:
        ctx["Bs"] = None
        ctx["stab_full"], ctx["stab_noise"] = raw_full, raw_noise

    # ---- per-frequency design data ------------------------------------------------
    ctx["design"] = {}
    for tag, getnet in (("raw", lambda f: device_net(d, f)),
                        ("stab", (lambda f: stabilized(device_net(d, f), st["topo"], st["R"], st["p"])) if st else None)):
        if getnet is None:
            continue
        out = []
        for fd in fdes:
            n = getnet(np.array([fd]))
            S = n.S[0]
            fmin, gopt, rn, _ = n.noise_params()
            fmin, gopt, rn = float(fmin[0]), complex(gopt[0]), float(rn[0])
            rows = [design_point(S, fmin, gopt, rn, v) for v in DNF_TABLE_DB] if np.isfinite(fmin) else []
            out.append(dict(f=fd, S=S, fmin=fmin, gopt=gopt, rn=rn, rows=rows,
                            variants=variants_at(S, fmin, gopt, rn)))
        ctx["design"][tag] = out

    # ---- report sections --------------------------------------------------------------
    rep.run("summary", "Summary", sec_summary, ctx)
    rep.run("model", "Model file and data checks", sec_model, ctx)
    rep.run("sparams", "S-parameters", sec_sparams, ctx)
    rep.run("gains", "Gains and transistor speed", sec_gains, ctx)
    rep.run("stability", "Stability", sec_stability, ctx)
    if d.has_noise:
        rep.run("noise", "Noise parameters", sec_noise, ctx)
    rep.run("smith_raw", "Smith charts at the design frequencies – device as measured", sec_smith, ctx, "raw")
    rep.run("stabilization", "Stabilization study", sec_stabilization, ctx)
    if st:
        rep.run("smith_stab", "Smith charts – stabilized device", sec_smith, ctx, "stab")
    if d.has_noise:
        rep.run("table", "Optimum source / load impedances (NF / G_A compromise)", sec_table, ctx)
    rep.run("variants", "Design variants side by side", sec_variants, ctx)
    if d.has_noise:
        rep.run("matching", "Effect of simple matching", sec_matching, ctx)
    rep.run("export", "Exported files", sec_export, ctx)
    rep.run("methods", "Methods and how to read this report", sec_methods, ctx)
    rep.add("issues", "Warnings and notes", issues_html(issues))
    rep.add("settings", "Settings used", sec_settings(ctx))

    head = (f"<h1>LNA transistor report – {esc(d.label)}</h1>"
            f"<p class='sub'>File <code>{esc(os.path.basename(d.path))}</code> · generated "
            f"{dt.datetime.now():%Y-%m-%d %H:%M} · lna_report.py v{VERSION} · scikit-rf {esc(skrf.__version__)}"
            f" · Z0 = {Z0:g} Ω</p>")
    hp = os.path.join(outdir, f"report_{d.name}.html")
    with open(hp, "w", encoding="utf-8") as fh:
        fh.write(rep.html(head))
    log(f"   report: {hp}")
    return dict(label=d.label, B=B, report=hp, ctx=ctx, issues=issues)


def fmt_r(R):
    return f"{R/1e3:g} kΩ" if R >= 1e3 else f"{R:g} Ω"


# ---- sections ---------------------------------------------------------------------------
def sec_summary(c):
    d, B, fdes = c["d"], c["B"], c["fdes"]
    mu_min = np.nanmin(B["mu"])
    cards = [("Frequency range (S)", f"{d.f[0]/1e9:.3g}–{d.f[-1]/1e9:.3g} GHz"),
             ("Noise data", f"{d.fn[0]/1e9:.3g}–{d.fn[-1]/1e9:.3g} GHz" if d.has_noise else "none"),
             ("f_T (estimate)", fmt(c["ft"] / 1e9, 1, " GHz")),
             ("f_max (estimate)", fmt(c["fmax"] / 1e9, 1, " GHz")),
             ("min μ (raw device)", f"{mu_min:.3f}")]
    if c["stab"]:
        cards.append(("Stabilization", c["stab"]["name"]))
    h = "<div class='cards'>" + "".join(
        f"<div class='card'><div class='k'>{esc(k)}</div><div class='v'>{esc(v)}</div></div>" for k, v in cards) + "</div>"
    rows = []
    for tag in ("raw", "stab"):
        for e in c["design"].get(tag, []):
            mg = max_gains(e["S"][None])
            st = stability(e["S"][None])
            r0 = e["rows"][0] if e["rows"] else None
            rows.append([("device" if tag == "raw" else "stabilized") + f" @ {e['f']/1e9:.4g} GHz",
                         fmt(db10(e["fmin"]), 3), fmt_z(e["gopt"]) if np.isfinite(e["gopt"]) else "n/a",
                         fmt(db10(r0["ga"]) if r0 else np.nan, 1), fmt(float(db10(mg["gmax"])[0]), 1),
                         "MAG" if np.isfinite(mg["mag"][0]) else "MSG",
                         fmt(float(st["K"][0]), 3), fmt(float(st["mu"][0]), 3),
                         fmt(db20(e["S"][1, 0]), 1)])
    h += table(["", "NFmin (dB)", "Z_opt (Ω)", "G_A at Γ_opt (dB)", "MAG/MSG (dB)", "", "K", "μ",
                "|S21| (dB)"], rows)
    h += ("<p class='note'>G_A at Γ_opt is shown only if the noise-match point keeps the stability "
          f"margin |Γ_in|, |Γ_out| ≤ {GAMMA_MARGIN:g}; otherwise “n/a” – then see the stabilized device.</p>")
    if fdes.size == 0:
        h += "<div class='box warn'>No design frequency inside the model range.</div>"
    n_err = sum(1 for i in c["issues"].items if i[0] == "error")
    n_w = sum(1 for i in c["issues"].items if i[0] == "warning")
    if n_err or n_w:
        h += f"<div class='box warn'>{n_err} error(s), {n_w} warning(s) – see <a href='#issues'>Warnings and notes</a>.</div>"
    return h


def sec_model(c):
    d = c["d"]
    rows = [["File", esc(d.path)], ["Reference impedance in the file", f"{d.file_z0.real:g} Ω"],
            ["S-parameter points", f"{len(d.f)} ({d.f[0]/1e9:.4g}–{d.f[-1]/1e9:.4g} GHz)"],
            ["Noise points used", f"{len(d.fn)} ({d.fn[0]/1e9:.4g}–{d.fn[-1]/1e9:.4g} GHz)" if d.has_noise else "none"]]
    for b in bias_info(d):
        rows.append(["Bias (from the file, unverified)", esc(b)])
    h = table(["Item", "Value"], [[a, f"<span style='white-space:normal'>{b}</span>"] for a, b in rows])
    if d.comments:
        h += ("<details><summary class='note'>Comment lines of the file</summary><pre class='note'>"
              + esc("\n".join(d.comments[:60])) + "</pre></details>")
    h += "<h3>Data checks</h3>" + issues_html(c["issues"])
    return h


def sec_sparams(c):
    img = fig_sparams(c["store"], c["B"], c["fdes"], c["d"].label)
    return fig_html(img, "S-parameters of the device as given in the model (renormalised to "
                         f"{Z0:g} Ω). Markers: ● first, ■ last frequency.")


def sec_gains(c):
    B = c["B"]
    img = fig_gains(c["store"], B, c["fdes"], c["d"].label, c["ft"], c["fmax"])
    h = fig_html(img, "|S21|² = transducer gain between 50 Ω terminations. MSG = |S21/S12| (limit for a "
                      "potentially unstable device, reachable only after stabilization). MAG = maximum available "
                      "gain with simultaneous conjugate match (only where K > 1). U = Mason's unilateral gain "
                      "(invariant; U = 1 at f_max). G_ass = available gain with the source at Γ_opt.")
    h += ("<p class='note'>f_T is estimated from |h21|·f and f_max from √U·f in the region with "
          "−20 dB/decade slope; it is an extrapolation of the model data, accuracy ±20 %.</p>")
    return h


def sec_stability(c):
    B = c["B"]
    Bs = c["Bs"]
    img = fig_stability(c["store"], B, c["fdes"], c["d"].label, Bs,
                        c["stab"]["name"] if c["stab"] else None)
    bad = ~(B["mu"] > 1)
    txt = ""
    if np.any(bad):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
        bands = [f"{B['f'][a]/1e9:.3g}–{B['f'][min(b, len(B['f'])-1)]/1e9:.3g} GHz"
                 for a, b in zip(edges[::2], edges[1::2])]
        txt = ("<div class='box warn'>The raw device is <b>potentially unstable</b> (μ < 1) in: "
               + ", ".join(bands) + ". Some passive source/load impedances can make it oscillate – "
               "including impedances far away from the design frequency.</div>")
    else:
        txt = "<div class='box'>The raw device is unconditionally stable (μ > 1) over the model range.</div>"
    return txt + fig_html(img, "μ (Edwards–Sinsky) is the distance from the centre of the Smith chart to the "
                               "nearest unstable source/load point: μ > 1 ⇔ unconditionally stable "
                               f"(single test). Dotted line = target μ = {MU_TARGET:g}. K > 1 together with "
                               "|Δ| < 1 is the equivalent classical test. Note: the model gives no information "
                               f"below {B['f'][0]/1e9:.3g} GHz – check low-frequency stability in the real circuit.")


def sec_noise(c):
    B = c["B"]
    Bs = c["Bs"]
    img = fig_noise(c["store"], B, c["fdes"], c["d"].label, Bs, c["stab"]["name"] if c["stab"] else None)
    h = fig_html(img, "NFmin is reached only with Γ_s = Γ_opt. NF @ 50 Ω = noise figure without input "
                      "matching. R_n tells how fast NF rises when Γ_s departs from Γ_opt (small R_n = "
                      "broadband, tolerant noise match). The noise measure M = (F−1)/(1−1/G_A) is the "
                      "figure of merit of a stage in a cascade (lower is better).")
    img2 = fig_trajectory(c["store"], B, c["fdes"], c["d"].label)
    h += fig_html(img2, "When Γ_opt and S11* are close, a noise-matched input is also well matched for power. "
                        "The usual SiGe case: Γ_opt lies well inside the chart, S11* close to the edge "
                        "– noise match gives poor input return loss.")
    rows = []
    for fd in c["fdes"]:
        if B["fn"][0] <= fd <= B["fn"][-1]:
            k = lambda x: np.interp(fd, B["fn"], x)
            g = interp_complex(B["fn"], B["gopt"], [fd])[0]
            rows.append([f"{fd/1e9:.4g}", fmt(db10(k(B["fmin"])), 3), fmt(db10(k(B["nf50"])), 3),
                         fmt_g(g), fmt_z(g), fmt(k(B["rn"]), 2), fmt(k(B["tmin"]), 1),
                         fmt(db10(k(B["gass"])), 2)])
    if rows:
        h += "<h3>At the design frequencies (device as measured)</h3>"
        h += table(["f (GHz)", "NFmin (dB)", "NF @ 50 Ω (dB)", "Γ_opt", "Z_opt (Ω)", "R_n (Ω)",
                    "T_min (K)", "G_ass (dB)"], rows)
    return h


def sec_smith(c, tag):
    d = c["d"]
    st = c["stab"]
    h = ""
    if tag == "stab":
        h += (f"<div class='box'>Device with stabilization <b>{esc(st['name'])}</b>. The stabilizing network is part of the “transistor” here – Γ_opt, "
              "circles and gains refer to the combined two-port.</div>")
    fsm = pick_smith_freqs(list(c["fdes"]))
    for e in c["design"].get(tag, []):
        if not any(abs(e["f"] - x) < 1 for x in fsm):
            continue
        img = fig_smith_pair(c["store"], e["S"], e["fmin"], e["gopt"], e["rn"], e["rows"], e["f"],
                             "device as measured" if tag == "raw" else f"stabilized ({st['name']})",
                             d.label, f"smith_{tag}_{e['f']/1e6:.0f}MHz")
        h += fig_html(img, "Left: source plane – red = source impedances that make the output unstable, blue = "
                           "constant NF, orange = constant available gain G_A (labels in dB), ★ = Γ_opt, yellow "
                           "dots = best G_A for NFmin + ΔNF. Right: load plane – red = loads that make the input "
                           "unstable, aqua = constant power gain G_P, yellow dots = Γ_L = Γ_out* belonging to "
                           "the compromise source points.")
    if not h:
        h = "<p>No design frequency available.</p>"
    return h


def sec_stabilization(c):
    study, st, d = c["study"], c["stab"], c["d"]
    if study is None:
        return "<p>Stabilization study switched off (STABILIZATION = None).</p>"
    fl = ", ".join(f"{x/1e9:.4g}" for x in c["fdes"]) or "n/a"
    rng = ("the full model range" if not STAB_F_RANGE_HZ else
           f"{STAB_F_RANGE_HZ[0]/1e9:g}–{STAB_F_RANGE_HZ[1]/1e9:g} GHz")
    crit = (f"the system noise figure of this stage followed by a stage with NF = {NEXT_STAGE_NF_DB:g} dB "
            "(Friis: F = F_min + (F₂−1)/G_A, source at Γ_opt) – it includes both the noise added by the "
            "resistors and the gain they remove" if d.has_noise else "the maximum gain (no noise data)")
    h = (f"<p>Stability criterion: minimum of μ over {rng}, target μ ≥ {MU_TARGET:g} (soft). Ranking: {crit}. "
         "Studied: single elements (E12 values) and combinations of a feedback resistor, a collector series "
         "resistor and a collector shunt resistor (optionally with an inductor). A base series resistor is "
         f"shown for reference {'and allowed' if ALLOW_BASE_RESISTOR else 'but used only if nothing else works'}.</p>")

    def rowfor(name, desc, r):
        return [name, f"<span style='white-space:normal'>{esc(desc)}</span>", fmt(r["mu_min"], 3),
                ", ".join(fmt(x, 3) for x in np.atleast_1d(r["fmin_db"])),
                ", ".join(fmt(x, 1) for x in np.atleast_1d(r["ga_db"])),
                ", ".join(fmt(x, 2) for x in np.atleast_1d(r["fsys_db"])),
                ", ".join(fmt(x, 1) for x in np.atleast_1d(r["gmax"]))]
    head = ["Option", "Elements", "min μ", f"NFmin (dB) @ {fl} GHz", "G_A at Γ_opt (dB)",
            "system NF (dB)", "MAG/MSG (dB)"]
    rows = [rowfor("none", "device as measured", study["base"])]
    for topo, p in STAB_TOPOLOGIES.items():
        sw = study["sweep"].get(topo, [])
        ok = [r for r in sw if np.isfinite(r["mu_min"]) and r["mu_min"] >= MU_TARGET and np.isfinite(r["score"])]
        if ok:
            r = min(ok, key=lambda x: x["score"])
            rows.append(rowfor(esc(topo), f"{p['desc']}: R = {fmt_r(r['R'])}", r))
        elif sw:
            r = max(sw, key=lambda x: x["mu_min"] if np.isfinite(x["mu_min"]) else -9)
            rows.append(rowfor(esc(topo), f"{p['desc']}: target not reached, most stable R = {fmt_r(r['R'])}", r))
    h += "<h3>Single elements (best value of each topology)</h3>"
    h += table(head, rows)
    combos = [r for r in study["combos"] if np.isfinite(r["mu_min"]) and r["mu_min"] >= MU_TARGET
              and np.isfinite(r["score"])]
    combos.sort(key=lambda r: r["score"])
    if study["combos"]:
        h += f"<h3>Combinations reaching μ ≥ {MU_TARGET:g} – best 10 of {len(study['combos'])} studied</h3>"
        if combos:
            h += table(head, [rowfor(f"#{i+1}", combo_desc(r["p"]), r) for i, r in enumerate(combos[:10])],
                       hl=lambda k, rr: st is not None and st["topo"] == "COMBO" and
                       rr[1].find(esc(combo_desc(st["p"]))) >= 0)
        else:
            h += "<p>No combination reaches the target.</p>"
    if st:
        how = "selected automatically" if st["auto"] else "set by the user (STABILIZATION)"
        p = st["p"]
        if st["topo"] == "COMBO":
            code = ("{\"topology\": \"COMBO\", " + ", ".join(
                f"\"{k}\": {p.get(k)!r}" for k in ("feedback_R", "series_R", "shunt_R", "shunt_L")) + "}")
        else:
            code = f"{{\"topology\": \"{st['topo']}\", \"R\": {st['R']:g}}}"
        h += (f"<div class='box'>Used in the rest of the report: <b>{esc(st['name'])}</b> – {how}; "
              f"min μ = {st['mu_min']:.3f}. Setting for this option: <code>STABILIZATION = {esc(code)}</code>. "
              "Any other option from the tables can be forced the same way.</div>")
    else:
        h += "<div class='box'>No stabilization applied.</div>"
    img = fig_stab_sweep(c["store"], study, d.label, st["rec"] if st else None, d.has_noise)
    h += fig_html(img, "Left: single elements versus resistor value – minimum μ (top) and ranking criterion "
                       "(bottom). Right: every studied option; the best ones lie at the lower right (stable "
                       "and low system noise). Elements are ideal (no parasitics); the DC-blocking capacitors "
                       "and inductors have the values given in the settings.")
    return h


def sec_table(c):
    h = (f"<p>For every design frequency and every allowed NF penalty ΔNF, the source reflection Γ_s on the "
         f"circle NF = NFmin + ΔNF giving the <b>highest available gain G_A</b> was searched; the load is the "
         f"conjugate output match Γ_L = Γ_out*. Points closer than |Γ_in| or |Γ_out| = {GAMMA_MARGIN:g} to the "
         "stability boundary are excluded. <b>|S11| amp</b> = input reflection of the complete amplifier "
         "with lossless matching networks (output is conjugate-matched, so |S22| amp = 0). "
         "Use Z_s and Z_L as targets in AWR / ADS.</p>")
    for tag, title in (("raw", "Device as measured"), ("stab", "Stabilized device")):
        if tag not in c["design"]:
            continue
        if tag == "stab":
            title += f" ({c['stab']['name']})"
        rows = []
        csvrows = []
        for e in c["design"][tag]:
            for r in e["rows"]:
                rows.append([f"{e['f']/1e9:.4g}", f"+{r['dnf']:g}", fmt(r["nf"], 3), fmt_g(r["gs"]),
                             fmt_z(r["gs"]), fmt(db10(r["ga"]), 2), fmt_g(r["gl"]), fmt_z(r["gl"]),
                             fmt(db10(r["gt"]), 2), fmt_rl(r["s11"]),
                             f"<span class='{'ok' if r['status']=='ok' else 'note'}'>{esc(r['status'])}</span>"])
                zs, zl = complex(g2z(r["gs"])), complex(g2z(r["gl"]))
                csvrows.append([e["f"], r["dnf"], r["nf"], abs(r["gs"]), math.degrees(np.angle(r["gs"])) if np.isfinite(r["gs"]) else "",
                                zs.real, zs.imag, db10(r["ga"]), abs(r["gl"]),
                                math.degrees(np.angle(r["gl"])) if np.isfinite(r["gl"]) else "",
                                zl.real, zl.imag, db10(r["gt"]), r["s11"], r["status"]])
        h += f"<h3>{esc(title)}</h3>"
        h += table(["f (GHz)", "ΔNF (dB)", "NF (dB)", "Γ_s", "Z_s (Ω)", "G_A (dB)", "Γ_L", "Z_L (Ω)",
                    "G_T (dB)", "|S11| amp (dB)", "status"], rows,
                   hl=lambda k, r: r[1] == f"+{MATCH_DNF_DB:g}")
        write_csv(os.path.join(c["outdir"], "csv", f"compromise_{tag}.csv"),
                  ["f_Hz", "dNF_dB", "NF_dB", "Gs_mag", "Gs_deg", "Rs_ohm", "Xs_ohm", "GA_dB", "GL_mag",
                   "GL_deg", "RL_ohm", "XL_ohm", "GT_dB", "S11amp_lin", "status"], csvrows)
        curves = []
        for e in c["design"][tag]:
            if np.isfinite(e["fmin"]):
                x, ga = pareto(e["S"], e["fmin"], e["gopt"], e["rn"])
                curves.append((e["f"], x, ga, 10 * np.log10(e["fmin"])))
        if curves:
            img = fig_pareto(c["store"], curves, c["d"].label, "raw device" if tag == "raw" else "stabilized")
            h += fig_html(img, "Each curve: the best available gain obtainable for a given noise figure. A steep "
                               "start means that a small NF sacrifice buys a lot of gain; a flat curve means "
                               "the noise match costs little gain. Curves end where the stability margin "
                               "limits the source choice.")
    return h


def sec_variants(c):
    h = ("<p>Typical design choices at each frequency. Values with ideal lossless matching. "
         "“Max gain” exists only for an unconditionally stable two-port (K > 1).</p>")
    for tag, title in (("raw", "Device as measured"), ("stab", "Stabilized device")):
        if tag not in c["design"]:
            continue
        if tag == "stab":
            title += f" ({c['stab']['name']})"
        h += f"<h3>{esc(title)}</h3>"
        rows = []
        for e in c["design"][tag]:
            for v in e["variants"]:
                rows.append([f"{e['f']/1e9:.4g}", esc(v["name"]), fmt_z(v["gs"]), fmt_z(v["gl"]),
                             fmt(v["nf"], 3), fmt(db10(v["gt"]), 2),
                             fmt_rl(v["s11"]), fmt_rl(v["s22"]),
                             f"<span class='note'>{esc(v['note'])}</span>"])
        h += table(["f (GHz)", "Variant", "Z_s (Ω)", "Z_L (Ω)", "NF (dB)", "G_T (dB)", "|S11| (dB)",
                    "|S22| (dB)", "note"], rows)
    return h


def sec_matching(c):
    d, st = c["d"], c["stab"]
    tag = "stab" if st else "raw"
    h = (f"<p>Simple narrow-band matching of the {'stabilized' if st else 'raw'} device, only to show how "
         f"matching changes the amplifier. Input: Γ_s from the compromise table (ΔNF = {MATCH_DNF_DB:g} dB; "
         f"Γ_opt if that point is not available). Output: Γ_L = Γ_out*. Lumped: four L-section solutions are "
         f"possible per port; the input network with the lowest NF and the output network with the highest gain "
         f"(both with {E_SERIES} values and Q_L = {Q_INDUCTOR:g}, Q_C = {Q_CAPACITOR:g}) are shown. "
         "Bias feeds and DC blocks are not included.</p>")
    ms = MICROSTRIP if MICROSTRIP.get("enabled") else None
    line = None
    if ms:
        line = microstrip_line(ms, Z0)
        h += (f"<p class='note'>Microstrip: {esc(ms['name'])} – ε_r = {ms['er']:g}, h = {ms['h_mm']:g} mm, "
              f"tanδ = {ms['tand']:g}; 50-Ω line width W = {line['W']*1e3:.3f} mm, ε_eff = {line['eeff']:.3f} "
              "(quasi-static Hammerstad model, no dispersion, no T-junction/open-end corrections).</p>")
    fs = d.f
    allrows = []
    for e in c["design"][tag]:
        f0 = e["f"]
        if not np.isfinite(e["fmin"]):
            continue
        r = next((x for x in e["rows"] if abs(x["dnf"] - MATCH_DNF_DB) < 1e-9 and np.isfinite(x["gs"])), None)
        if r is None:
            r = next((x for x in e["rows"] if np.isfinite(x["gs"])), None)
        if r is None:
            h += f"<div class='box warn'>{f0/1e9:.4g} GHz: no usable source point – matching skipped.</div>"
            continue
        gs, gl = r["gs"], r["gl"]
        devf = c["stab_full"]
        f1 = np.array([f0])
        dev1 = stabilized(device_net(d, f1), st["topo"], st["R"], st["p"]) if st else device_net(d, f1)
        ins = input_network_elems(gs, f0)
        outs = [list(reversed(x)) for x in input_network_elems(gl, f0)]
        if not ins or not outs:
            h += f"<div class='box warn'>{f0/1e9:.4g} GHz: no L-section solution.</div>"
            continue
        rows = []
        best_in, best_out = None, None
        for k, el in enumerate(ins):
            nf_i = float((build_lumped(f1, el) ** dev1).nf_db(0.0)[0])
            nf_q = float((build_lumped(f1, el, ideal=False, eround=True) ** dev1).nf_db(0.0)[0])
            rows.append([f"{f0/1e9:.4g}", "input", f"#{k+1}", esc(elems_text(el)), esc(elems_text(el, True)),
                         fmt(nf_i, 3), fmt(nf_q, 3), "–"])
            if best_in is None or nf_q < best_in[1]:
                best_in = (el, nf_q)
        nin = build_lumped(f1, best_in[0], ideal=False, eround=True)
        for k, el in enumerate(outs):
            g_i = float(db20((nin ** dev1 ** build_lumped(f1, el)).S[0, 1, 0]))
            g_q = float(db20((nin ** dev1 ** build_lumped(f1, el, ideal=False, eround=True)).S[0, 1, 0]))
            rows.append([f"{f0/1e9:.4g}", "output", f"#{k+1}", esc(elems_text(el)), esc(elems_text(el, True)),
                         "–", "–", f"{g_i:.2f} / {g_q:.2f}"])
            if best_out is None or g_q > best_out[1]:
                best_out = (el, g_q)
        h += f"<h3>{f0/1e9:.4g} GHz – Γ_s = {fmt_g(gs)} (Z_s = {fmt_z(gs)} Ω), Γ_L = {fmt_g(gl)} (Z_L = {fmt_z(gl)} Ω)</h3>"
        h += table(["f (GHz)", "port", "#", "ideal elements (from the 50 Ω side / device side)",
                    f"{E_SERIES} elements", "NF ideal (dB)", f"NF {E_SERIES}+Q (dB)",
                    f"|S21| ideal / {E_SERIES}+Q (dB)"], rows,
                   hl=lambda k, rr: (rr[1] == "input" and rr[3] == esc(elems_text(best_in[0])))
                   or (rr[1] == "output" and rr[3] == esc(elems_text(best_out[0]))))
        allrows += [[x.replace("–", "") for x in rr] for rr in rows]
        fz = np.geomspace(max(f0 / 2, fs[0]), min(f0 * 2, fs[-1]), 241)
        devz = stabilized(device_net(d, fz), st["topo"], st["R"], st["p"]) if st else device_net(d, fz)
        curves = []
        for nm, ideal, er in (("lumped ideal", True, False), (f"lumped {E_SERIES} + Q", False, True)):
            a_full = build_lumped(fs, best_in[0], ideal, er) ** devf ** build_lumped(fs, best_out[0], ideal, er)
            a_zoom = build_lumped(fz, best_in[0], ideal, er) ** devz ** build_lumped(fz, best_out[0], ideal, er)
            curves.append((nm, a_zoom, a_full))
        if ms:
            si = stub_solutions(gs, f0, ms["stub"])
            so = stub_solutions(gl, f0, ms["stub"])
            if si and so:
                best = None
                for a in si:
                    for b in so:
                        ni, ld1, ls1 = build_stub(f1, f0, ms, line, a[0], a[1], ms["stub"])
                        no, ld2, ls2 = build_stub(f1, f0, ms, line, b[0], b[1], ms["stub"], reverse=True)
                        amp = ni ** dev1 ** no
                        score = float(amp.nf_db(0.0)[0]) - 0.02 * float(db20(amp.S[0, 1, 0]))
                        if best is None or score < best[0]:
                            best = (score, a, b, ld1, ls1, ld2, ls2)
                _, a, b, ld1, ls1, ld2, ls2 = best
                a_full = (build_stub(fs, f0, ms, line, a[0], a[1], ms["stub"])[0] ** devf **
                          build_stub(fs, f0, ms, line, b[0], b[1], ms["stub"], reverse=True)[0])
                a_zoom = (build_stub(fz, f0, ms, line, a[0], a[1], ms["stub"])[0] ** devz **
                          build_stub(fz, f0, ms, line, b[0], b[1], ms["stub"], reverse=True)[0])
                curves.append((f"microstrip ({ms['stub']} stub)", a_zoom, a_full))
                h += (f"<p class='note'>Microstrip at {f0/1e9:.4g} GHz – input: {ms['stub']} stub "
                      f"{ls1*1e3:.2f} mm ({math.degrees(a[1]):.1f}°) at the 50-Ω side, series line "
                      f"{ld1*1e3:.2f} mm ({math.degrees(a[0]):.1f}°) to the base; output: series line "
                      f"{ld2*1e3:.2f} mm ({math.degrees(b[0]):.1f}°) from the collector, {ms['stub']} stub "
                      f"{ls2*1e3:.2f} mm ({math.degrees(b[1]):.1f}°). Line width {line['W']*1e3:.3f} mm.</p>")
        img = fig_amp_response(c["store"], curves, f0, d.label, c["fdes"])
        rr = []
        for nm, az, af in curves:
            i0 = np.argmin(np.abs(az.f - f0))
            S0 = az.S[i0]
            nf0 = float(az.nf_db(0.0)[i0])
            rr.append([esc(nm), fmt(nf0, 3), fmt(float(db20(S0[1, 0])), 2), fmt_rl(abs(S0[0, 0])),
                       fmt_rl(abs(S0[1, 1])), fmt(float(np.nanmin(stability(af.S)["mu"])), 3)])
        h += table(["Realisation", "NF @ f0 (dB)", "|S21| @ f0 (dB)", "|S11| @ f0 (dB)", "|S22| @ f0 (dB)",
                    "min μ (whole range)"], rr)
        h += fig_html(img, "Response of the complete amplifier (source and load 50 Ω). Compare the ideal "
                           "matching with real components: the loss of the input network adds directly to "
                           "the noise figure. μ of the complete amplifier must stay above 1 over the whole "
                           "model range.")
    if allrows:
        write_csv(os.path.join(c["outdir"], "csv", "matching_networks.csv"),
                  ["f_GHz", "port", "solution", "ideal", E_SERIES, "NF_ideal_dB", "NF_EQ_dB", "S21_dB"], allrows)
    return h


def sec_export(c):
    d, B, outdir = c["d"], c["B"], c["outdir"]
    files = []
    rows = []
    S = B["S"]
    s11, s12, s21, s22 = s_parts(S)
    for i, f in enumerate(B["f"]):
        row = [f, db20(s11[i]), np.degrees(np.angle(s11[i])), db20(s21[i]), np.degrees(np.angle(s21[i])),
               db20(s12[i]), np.degrees(np.angle(s12[i])), db20(s22[i]), np.degrees(np.angle(s22[i])),
               B["K"][i], B["mu"][i], B["mu2"][i], B["delta"][i], db10(B["msg"][i]), db10(B["mag"][i]),
               db10(B["U"][i])]
        rows.append(row)
    write_csv(os.path.join(outdir, "csv", "band_sparams_stability.csv"),
              ["f_Hz", "S11_dB", "S11_deg", "S21_dB", "S21_deg", "S12_dB", "S12_deg", "S22_dB", "S22_deg",
               "K", "mu", "mu2", "absDelta", "MSG_dB", "MAG_dB", "U_dB"], rows)
    files.append("csv/band_sparams_stability.csv")
    if d.has_noise:
        rows = []
        for i, f in enumerate(B["fn"]):
            z = complex(g2z(B["gopt"][i]))
            rows.append([f, db10(B["fmin"][i]), db10(B["nf50"][i]), abs(B["gopt"][i]),
                         np.degrees(np.angle(B["gopt"][i])), z.real, z.imag, B["rn"][i], B["tmin"][i],
                         db10(B["gass"][i])])
        write_csv(os.path.join(outdir, "csv", "band_noise.csv"),
                  ["f_Hz", "NFmin_dB", "NF50_dB", "Gopt_mag", "Gopt_deg", "Ropt_ohm", "Xopt_ohm", "Rn_ohm",
                   "Tmin_K", "Gass_dB"], rows)
        files.append("csv/band_noise.csv")
    if c["study"]:
        rows = []
        allr = [(t, r) for t, v in c["study"]["sweep"].items() for r in v] + \
               [("COMBO", r) for r in c["study"]["combos"]]
        for topo, r in allr:
            rows.append([topo, combo_desc(r["p"]) if topo == "COMBO" else r["R"], r["mu_min"], r["score"]]
                        + list(np.atleast_1d(r["fmin_db"])) + list(np.atleast_1d(r["ga_db"]))
                        + list(np.atleast_1d(r["gmax"])))
        fl = [f"{x/1e6:.0f}MHz" for x in c["fdes"]]
        write_csv(os.path.join(outdir, "csv", "stabilization_study.csv"),
                  ["topology", "R_ohm_or_elements", "mu_min", "score_systemNF_dB"] + [f"NFmin_dB_{x}" for x in fl]
                  + [f"GA_dB_{x}" for x in fl] + [f"Gmax_dB_{x}" for x in fl], rows)
        files.append("csv/stabilization_study.csv")
    if c["stab"]:
        fgrid = np.union1d(d.f, d.fn) if d.has_noise else d.f
        n = stabilized(device_net(d, fgrid), c["stab"]["topo"], c["stab"]["R"], c["stab"]["p"])
        fn_s = f"s2p/{d.name}_stabilized.s2p"
        write_s2p_noise(os.path.join(outdir, fn_s), n,
                        f"{d.label} with stabilization: {c['stab']['name']} (ideal elements)")
        files.append(fn_s)
    for t in ("compromise_raw.csv", "compromise_stab.csv", "matching_networks.csv"):
        if os.path.isfile(os.path.join(outdir, "csv", t)):
            files.append("csv/" + t)
    h = "<ul>" + "".join(f"<li><a href='{esc(f)}'><code>{esc(f)}</code></a></li>" for f in files) + "</ul>"
    h += ("<p class='note'>CSV files use “;” as separator and “.” as decimal point. All figures are in "
          "<code>png/</code> at 300 dpi – click a figure in this report to open its PNG.</p>")
    return h


def sec_methods(c):
    return """
<h3>Definitions</h3>
<ul>
<li><b>Γ_in = S11 + S12·S21·Γ_L/(1−S22·Γ_L)</b>, <b>Γ_out = S22 + S12·S21·Γ_s/(1−S11·Γ_s)</b>.</li>
<li><b>G_A</b> (available gain) depends on Γ_s only: |S21|²(1−|Γ_s|²) / (|1−S11Γ_s|²(1−|Γ_out|²)).
 It is the gain obtained when the output is conjugate-matched (Γ_L = Γ_out*).</li>
<li><b>G_P</b> (power gain) depends on Γ_L only; <b>G_T</b> (transducer gain) on both.</li>
<li><b>NF(Γ_s) = NFmin + 4·(R_n/Z0)·|Γ_s−Γ_opt|² / ((1−|Γ_s|²)·|1+Γ_opt|²)</b> (linear factors).</li>
<li><b>μ</b> = (1−|S11|²)/(|S22−Δ·S11*| + |S12·S21|); μ > 1 ⇔ unconditionally stable.</li>
<li><b>MSG</b> = |S21|/|S12|, <b>MAG</b> = MSG·(K − √(K²−1)) for K > 1.</li>
<li><b>Noise measure</b> M = (F−1)/(1−1/G_A); <b>T_min</b> = 290 K·(F_min−1).</li>
</ul>
<h3>How the figures are made</h3>
<ul>
<li>Stability regions and all contours on the Smith charts are evaluated point by point on a fine Γ grid
 (no circle formulas), so they are correct even for unusual devices (|S11| > 1, circles of infinite radius).</li>
<li>The NF/G_A compromise: for each ΔNF the constant-NF circle is sampled and the point with the highest G_A
 that keeps |Γ_in| and |Γ_out| below the stability margin is taken.</li>
<li>Stabilizing elements, matching networks and microstrip lines are included with their thermal noise
 (T = 290 K) using noise-correlation matrices (Hillbrand & Russer); the transistor noise is taken from the model.</li>
<li>Interpolation between model points: linear in magnitude and unwrapped phase; no extrapolation outside the
 model data – values outside are shown as “n/a”.</li>
</ul>
<h3>Limitations</h3>
<ul>
<li>The model is valid only for its bias point and frequency range. Low-frequency stability (below the first
 model point) and bias-network effects must be checked in the real circuit.</li>
<li>Passive elements are ideal except for a constant Q; no parasitic resonances, pads, vias or emitter
 inductance of the layout are included. Use the impedance targets as a starting point for AWR / ADS.</li>
</ul>
"""


def sec_settings(c):
    keys = ["Z0", "NF_CIRCLES_DB", "GAIN_CONTOUR_OFFSETS_DB", "DNF_TABLE_DB", "GAMMA_MARGIN", "MU_TARGET",
            "STAB_F_RANGE_HZ", "STABILIZATION", "ALLOW_BASE_RESISTOR", "STAB_COMBO", "NEXT_STAGE_NF_DB", "MATCH_DNF_DB", "E_SERIES",
            "Q_INDUCTOR", "Q_CAPACITOR", "MICROSTRIP"]
    g = globals()
    rows = [[k, f"<span style='white-space:normal'><code>{esc(repr(g[k]))}</code></span>"] for k in keys]
    rows.append(["design frequencies used", esc(", ".join(f"{x/1e9:.4g} GHz" for x in c["fdes"]))])
    return table(["Setting", "Value"], rows)


# =============================================================================
# 10. COMPARISON AND MAIN
# =============================================================================
def comparison_report(results, out_root):
    issues = Issues()
    store = FigStore(out_root, "comparison")
    rep = Report("LNA transistor comparison", issues)
    fall = sorted(set(float(x) for r in results for x in r["ctx"]["fdes"]))

    def body():
        rows = []
        for r in results:
            for e in r["ctx"]["design"].get("raw", []):
                mg = max_gains(e["S"][None])
                rr = e["rows"][0] if e["rows"] else None
                rows.append([f"<a href='{esc(os.path.relpath(r['report'], out_root))}'>{esc(r['label'])}</a>",
                             f"{e['f']/1e9:.4g}", fmt(db10(e["fmin"]), 3), fmt_z(e["gopt"]) if np.isfinite(e["gopt"]) else "n/a",
                             fmt(e["rn"], 1), fmt(db10(rr["ga"]) if rr else np.nan, 2),
                             fmt(float(db10(mg["gmax"])[0]), 1), fmt(float(stability(e["S"][None])["mu"][0]), 3)])
        h = table(["Model", "f (GHz)", "NFmin (dB)", "Z_opt (Ω)", "R_n (Ω)", "G_A at Γ_opt (dB)",
                   "MAG/MSG (dB)", "μ"], rows)
        img = fig_compare(store, [(r["label"], r["B"]) for r in results], np.array(fall))
        h += fig_html(img, "Comparison of the raw devices.")
        return h
    rep.run("cmp", "Comparison of models", body)
    rep.add("issues", "Warnings", issues_html(issues))
    hp = os.path.join(out_root, "comparison.html")
    with open(hp, "w", encoding="utf-8") as fh:
        fh.write(rep.html("<h1>LNA transistor comparison</h1>"
                          f"<p class='sub'>{dt.datetime.now():%Y-%m-%d %H:%M} · lna_report.py v{VERSION}</p>"))
    return hp


def check_settings():
    errs = []
    if not isinstance(MODELS, (list, tuple)) or not MODELS:
        errs.append("MODELS must be a non-empty list")
    else:
        for i, m in enumerate(MODELS):
            if not isinstance(m, dict) or "file" not in m:
                errs.append(f"MODELS[{i}] must be a dict with a 'file' key")
    for name in ("DESIGN_FREQS_HZ", "NF_CIRCLES_DB", "DNF_TABLE_DB", "GAIN_CONTOUR_OFFSETS_DB"):
        v = globals()[name]
        try:
            arr = np.asarray(v, float)
            if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
                raise ValueError
        except (TypeError, ValueError):
            errs.append(f"{name} must be a non-empty list of numbers")
    if np.any(np.asarray(DESIGN_FREQS_HZ, float) <= 0):
        errs.append("DESIGN_FREQS_HZ must be > 0 (in Hz, e.g. 0.9e9)")
    if np.any(np.asarray(DNF_TABLE_DB, float) < 0) or np.any(np.asarray(NF_CIRCLES_DB, float) <= 0):
        errs.append("DNF_TABLE_DB must be >= 0 and NF_CIRCLES_DB > 0")
    if not (0.3 < GAMMA_MARGIN <= 1.0):
        errs.append("GAMMA_MARGIN must be between 0.3 and 1.0")
    if not (Z0 > 0):
        errs.append("Z0 must be > 0")
    if not (MU_TARGET > 0):
        errs.append("MU_TARGET must be > 0")
    if STABILIZATION not in (None, "AUTO") and not (
            isinstance(STABILIZATION, dict) and (
                (STABILIZATION.get("topology") in STAB_TOPOLOGIES and float(STABILIZATION.get("R", 0)) > 0)
                or STABILIZATION.get("topology") == "COMBO")):
        errs.append("STABILIZATION must be 'AUTO', None, {'topology': <one of STAB_TOPOLOGIES>, 'R': value} "
                    "or {'topology': 'COMBO', 'feedback_R': .., 'series_R': .., 'shunt_R': .., 'shunt_L': ..}")
    for k, p in STAB_TOPOLOGIES.items():
        if not (0 < p.get("r_min", 0) < p.get("r_max", 0)):
            errs.append(f"STAB_TOPOLOGIES['{k}']: need 0 < r_min < r_max")
    if E_SERIES.upper() not in ("E6", "E12", "E24", "E96"):
        errs.append("E_SERIES must be E6, E12, E24 or E96")
    if not (Q_INDUCTOR > 0 and Q_CAPACITOR > 0):
        errs.append("Q_INDUCTOR and Q_CAPACITOR must be > 0")
    if MICROSTRIP.get("enabled"):
        for k in ("er", "h_mm", "tand", "sigma"):
            if not (isinstance(MICROSTRIP.get(k), (int, float)) and MICROSTRIP[k] >= 0):
                errs.append(f"MICROSTRIP['{k}'] must be a number >= 0")
        if MICROSTRIP.get("er", 0) <= 1 or MICROSTRIP.get("h_mm", 0) <= 0:
            errs.append("MICROSTRIP: er must be > 1 and h_mm > 0")
        if MICROSTRIP.get("stub") not in ("open", "short"):
            errs.append("MICROSTRIP['stub'] must be 'open' or 'short'")
    return errs


def main():
    print("=" * 78)
    print(f" LNA transistor report  v{VERSION}   (scikit-rf {skrf.__version__}, numpy {np.__version__})")
    print("=" * 78)
    errs = check_settings()
    if errs:
        print("\nSETTINGS ERROR(S):")
        for e in errs:
            print("  -", e)
        return None
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        base_dir = os.getcwd()
    out_root = OUTPUT_DIR if os.path.isabs(OUTPUT_DIR) else os.path.join(base_dir, OUTPUT_DIR)
    os.makedirs(out_root, exist_ok=True)
    setup_style()
    results = []
    for m in MODELS:
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                results.append(analyse_model(m, base_dir, out_root))
        except LoadError as e:
            print(f"\n!! Model {m.get('file')} skipped: {e}")
        except Exception as e:
            print(f"\n!! Model {m.get('file')} could not be analysed: {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
    if len(results) > 1:
        try:
            hp = comparison_report(results, out_root)
            log(f"Comparison report: {hp}")
        except Exception as e:
            print(f"!! comparison report failed: {type(e).__name__}: {e}")
    print("\nDone." if results else "\nNo report generated.")
    for r in results:
        print("  ", r["report"])
    return results


if __name__ == "__main__":
    main()
