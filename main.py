import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.image as mpimg
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fsrs import Card, Rating, Scheduler
from pydantic import BaseModel
from pypdf import PdfReader

app = FastAPI(title="Life OS Cloud Brain", version="1.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SECRET = os.environ.get("LIFE_OS_BRAIN_SECRET", "1234").strip()
TEMP_FSRS_PATH = Path("/tmp/lifeos_fsrs_cache.json")

# Pre-bundled Engineering, Complex Analysis, Control & Thermo toolkit (auto-imported as `lm`)
LIFEOS_MATH_SOURCE = r"""
import numpy as np
import sympy as sp
from scipy import signal, linalg
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb


def _style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor("#0b0f19")
    if title:
        ax.set_title(title, color="#f8fafc", fontsize=11, pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=9.5)
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax.grid(True, alpha=0.2, color="#64748b")
    for spine in ax.spines.values():
        spine.set_color("#334155")


def domain_color(
    func,
    xlim=(-3.0, 3.0),
    ylim=(-3.0, 3.0),
    res=520,
    title="Complex Domain Coloring",
    poles=None,
    zeros=None,
    contour=None,
    show_grid=True,
):
    x = np.linspace(xlim[0], xlim[1], res)
    y = np.linspace(ylim[0], ylim[1], res)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y

    with np.errstate(all="ignore"):
        W = np.asarray(func(Z), dtype=np.complex128)
        mag = np.abs(W)
        arg = np.angle(W)

    bad = ~np.isfinite(mag)
    mag_safe = np.where(bad, 1e6, np.clip(mag, 0.0, 1e6))
    arg_safe = np.where(np.isfinite(arg), arg, 0.0)

    H = np.clip((arg_safe + np.pi) / (2.0 * np.pi), 0.0, 1.0)
    L = (2.0 / np.pi) * np.arctan(mag_safe)
    log_m = np.log2(np.clip(mag_safe, 1e-12, 1e12))
    mod_rings = 0.86 + 0.14 * np.cos(2.0 * np.pi * log_m)

    V = np.where(L <= 0.5, 2.0 * L, 1.0) * mod_rings
    S = np.where(L <= 0.5, 0.96, 2.0 * (1.0 - L) * 0.96)
    S = np.where(bad, 0.12, S)
    V = np.where(bad, 0.94, V)

    hsv = np.stack([H, np.clip(S, 0.0, 1.0), np.clip(V, 0.0, 1.0)], axis=-1)
    rgb = hsv_to_rgb(hsv)

    fig, ax = plt.subplots(figsize=(6.8, 5.6), facecolor="#0b0f19")
    ax.set_facecolor("#0b0f19")
    ax.imshow(rgb, origin="lower", extent=[xlim[0], xlim[1], ylim[0], ylim[1]], aspect="equal", interpolation="bilinear")
    ax.axhline(0, color="#ffffff", alpha=0.35, linewidth=0.9, linestyle="--")
    ax.axvline(0, color="#ffffff", alpha=0.35, linewidth=0.9, linestyle="--")
    if show_grid:
        ax.grid(True, color="#ffffff", alpha=0.14, linewidth=0.5)

    if contour is not None:
        c = np.asarray(contour, dtype=np.complex128)
        ax.plot(c.real, c.imag, color="#ffffff", linewidth=2.2, label="Contour C")
    if poles:
        ax.scatter([complex(p).real for p in poles], [complex(p).imag for p in poles], marker="x", s=95, linewidths=2.4, color="#ff4d6d", zorder=6, label="Poles / Singularities")
    if zeros:
        ax.scatter([complex(z0).real for z0 in zeros], [complex(z0).imag for z0 in zeros], marker="o", s=70, facecolors="none", edgecolors="#38bdf8", linewidths=2.0, zorder=6, label="Zeros")

    sm = plt.cm.ScalarMappable(cmap="hsv", norm=plt.Normalize(vmin=-np.pi, vmax=np.pi))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    cbar.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=9)
    cbar.set_label("Phase arg(f(z))", color="#cbd5e1", fontsize=9)

    ax.set_title(title, color="#f8fafc", fontsize=12, pad=10)
    ax.set_xlabel("Re(z)", color="#cbd5e1")
    ax.set_ylabel("Im(z)", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    if poles or zeros or contour is not None:
        ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    plt.tight_layout()
    return fig, ax


def residue_report(expr_str, var="z"):
    z = sp.Symbol(var)
    w = sp.Symbol("w")
    expr = sp.sympify(expr_str, locals={var: z, "sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log, "pi": sp.pi, "I": sp.I})
    g = expr.subs(z, 1 / w)
    res_inf = sp.simplify(sp.residue(-g / (w ** 2), w, 0))
    c_minus_1 = sp.simplify(-res_inf)
    try:
        laurent_inf = sp.series(g, w, 0, 6).removeO().subs(w, 1 / z)
    except Exception:
        laurent_inf = "Unavailable"

    print("=== SYMPY VERIFIED RESIDUE REPORT ===")
    print(f"f({var}) = {expr}")
    print(f"Laurent near infinity: {laurent_inf}")
    print(f"c_(-1) = {c_minus_1}")
    print(f"Res(f, infinity) = -c_(-1) = {res_inf}")
    finite_residues = {}
    try:
        denom = sp.fraction(sp.together(expr))[1]
        for p in list(sp.solve(denom, z))[:8]:
            try:
                r = sp.simplify(sp.residue(expr, z, p))
                finite_residues[str(p)] = str(r)
                print(f"Res(f, {var}={p}) = {r}")
            except Exception as e:
                print(f"Res(f, {var}={p}) = [essential/non-elementary: {e}]")
    except Exception:
        pass
    return {"expr": str(expr), "laurent_inf": str(laurent_inf), "c_minus_1": str(c_minus_1), "res_infinity": str(res_inf), "finite_residues": finite_residues}


def fourier_series_plot(expr_str, L=np.pi, terms_list=(1, 3, 10), title="Fourier Series Approximation"):
    x = sp.Symbol("x", real=True)
    L_sp = sp.nsimplify(L)
    expr = sp.sympify(expr_str, locals={"x": x, "pi": sp.pi, "Abs": sp.Abs})
    fs = sp.fourier_series(expr, (x, -L_sp, L_sp))
    xs = np.linspace(-float(L), float(L), 600)
    f_num = sp.lambdify(x, expr, "numpy")
    y_true = np.broadcast_to(np.asarray(f_num(xs), dtype=float), xs.shape)

    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor="#0b0f19")
    _style_ax(ax, title=title, xlabel="x", ylabel="f(x)")
    ax.plot(xs, y_true, color="#f8fafc", linewidth=2.2, linestyle="--", label="Original f(x)")
    colors = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24"]
    for idx, n in enumerate(terms_list):
        t_num = sp.lambdify(x, fs.truncate(n), "numpy")
        yt = np.broadcast_to(np.asarray(t_num(xs), dtype=float), xs.shape)
        ax.plot(xs, yt, color=colors[idx % len(colors)], linewidth=1.8, label=f"N = {n}")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    plt.tight_layout()
    print("a0 =", sp.simplify(fs.a0))
    print("First 4 terms =", fs.truncate(4))
    return fig, ax, fs


# 1. Mechanics of Materials: Beam Shear Force (SFD) & Bending Moment (BMD)
def beam_sfd_bmd(L, loads, beam_type="simply_supported", supports=None, unit_f="kN", unit_l="m", title="Beam SFD & BMD"):
    L = float(L)
    x = np.linspace(0.0, L, 1200)
    V = np.zeros_like(x)
    M = np.zeros_like(x)

    sum_P = 0.0
    if beam_type == "cantilever":
        M_wall = 0.0
        for ld in loads:
            t = ld.get("type", "point")
            if t == "point":
                P, a = float(ld["P"]), float(ld["x"])
                sum_P += P
                M_wall += P * a
            elif t == "udl":
                w, x1, x2 = float(ld["w"]), float(ld["x1"]), float(ld["x2"])
                W = w * (x2 - x1)
                sum_P += W
                M_wall += W * 0.5 * (x1 + x2)
            elif t == "moment":
                M_wall -= float(ld["M"])  # CCW external moment
        R_wall = sum_P
        V += R_wall
        M += R_wall * x - M_wall
        print(f"=== CANTILEVER BEAM (L = {L} {unit_l}) ===")
        print(f"Wall Shear Reaction R_A = {R_wall:.3f} {unit_f} (upward)")
        print(f"Wall Moment Reaction M_A = {M_wall:.3f} {unit_f}.{unit_l} (CCW)")
        reactions = {"R_wall": round(R_wall, 4), "M_wall": round(M_wall, 4)}
    else:
        a_sup, b_sup = (0.0, L) if supports is None else (float(supports[0]), float(supports[1]))
        mom_about_a = 0.0
        for ld in loads:
            t = ld.get("type", "point")
            if t == "point":
                P, xp = float(ld["P"]), float(ld["x"])
                sum_P += P
                mom_about_a += P * (xp - a_sup)
            elif t == "udl":
                w, x1, x2 = float(ld["w"]), float(ld["x1"]), float(ld["x2"])
                W = w * (x2 - x1)
                sum_P += W
                mom_about_a += W * (0.5 * (x1 + x2) - a_sup)
            elif t == "moment":
                mom_about_a -= float(ld["M"])  # CCW external moment
        R_b = mom_about_a / (b_sup - a_sup)
        R_a = sum_P - R_b
        V += np.where(x >= a_sup, R_a, 0.0) + np.where(x >= b_sup, R_b, 0.0)
        M += R_a * np.maximum(0.0, x - a_sup) + R_b * np.maximum(0.0, x - b_sup)
        print(f"=== SIMPLY SUPPORTED BEAM (L = {L} {unit_l}, supports at x={a_sup}, {b_sup}) ===")
        print(f"R_A = {R_a:.3f} {unit_f},  R_B = {R_b:.3f} {unit_f}")
        reactions = {"R_A": round(R_a, 4), "R_B": round(R_b, 4)}

    for ld in loads:
        t = ld.get("type", "point")
        if t == "point":
            P, xp = float(ld["P"]), float(ld["x"])
            V -= np.where(x >= xp, P, 0.0)
            M -= P * np.maximum(0.0, x - xp)
        elif t == "udl":
            w, x1, x2 = float(ld["w"]), float(ld["x1"]), float(ld["x2"])
            d = np.clip(x - x1, 0.0, x2 - x1)
            V -= w * d
            M -= w * d * (x - x1 - 0.5 * d)
        elif t == "moment":
            Mc, xm = float(ld["M"]), float(ld["x"])
            M -= np.where(x >= xm, Mc, 0.0)

    v_max_idx = int(np.argmax(np.abs(V)))
    m_max_idx = int(np.argmax(np.abs(M)))
    print(f"|V|_max = {V[v_max_idx]:.3f} {unit_f} at x = {x[v_max_idx]:.3f} {unit_l}")
    print(f"|M|_max = {M[m_max_idx]:.3f} {unit_f}.{unit_l} at x = {x[m_max_idx]:.3f} {unit_l}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True, facecolor="#0b0f19")
    _style_ax(ax1, title=f"{title} — Shear Force V(x)", ylabel=f"V(x) [{unit_f}]")
    ax1.plot(x, V, color="#38bdf8", linewidth=2.1)
    ax1.fill_between(x, V, 0, color="#38bdf8", alpha=0.18)
    ax1.axhline(0, color="#94a3b8", linewidth=0.9)
    ax1.scatter([x[v_max_idx]], [V[v_max_idx]], color="#fbbf24", zorder=5)
    ax1.annotate(f"Vmax={V[v_max_idx]:.2f}", (x[v_max_idx], V[v_max_idx]), xytext=(6, 6), textcoords="offset points", color="#fbbf24", fontsize=8.5)

    _style_ax(ax2, title="Bending Moment M(x)", xlabel=f"x [{unit_l}]", ylabel=f"M(x) [{unit_f}.{unit_l}]")
    ax2.plot(x, M, color="#a78bfa", linewidth=2.1)
    ax2.fill_between(x, M, 0, color="#a78bfa", alpha=0.2)
    ax2.axhline(0, color="#94a3b8", linewidth=0.9)
    ax2.scatter([x[m_max_idx]], [M[m_max_idx]], color="#34d399", zorder=5)
    ax2.annotate(f"Mmax={M[m_max_idx]:.2f} @ x={x[m_max_idx]:.2f}", (x[m_max_idx], M[m_max_idx]), xytext=(6, 6), textcoords="offset points", color="#34d399", fontsize=8.5)

    plt.tight_layout()
    return {"reactions": reactions, "V_max": round(float(V[v_max_idx]), 4), "M_max": round(float(M[m_max_idx]), 4), "x_M_max": round(float(x[m_max_idx]), 4)}


# 2. Control & Vibrations: Bode + Step Response
def control_bode_step(num, den, title="Transfer Function Analysis (Bode & Step)"):
    sys = signal.TransferFunction(num, den)
    poles = sys.poles
    zeros = sys.zeros
    dc_gain = float(num[-1]) / float(den[-1]) if float(den[-1]) != 0 else np.inf

    w_grid = np.logspace(-2, 3, 1800)
    w, mag, phase = signal.bode(sys, w=w_grid)

    # Estimate Gain & Phase Margins
    gm_db, pm_deg = None, None
    gc_idx = np.where(np.diff(np.signbit(mag)))[0]
    if len(gc_idx):
        pm_deg = float(180.0 + phase[gc_idx[0]])
    pc_idx = np.where(np.diff(np.signbit(phase + 180.0)))[0]
    if len(pc_idx):
        gm_db = float(-mag[pc_idx[0]])

    try:
        t_step, y_step = signal.step(sys, N=600)
    except Exception:
        t_step = np.linspace(0, 10, 400)
        t_step, y_step = signal.step(sys, T=t_step)

    y_final = float(y_step[-1])
    y_peak = float(np.max(y_step))
    overshoot = ((y_peak - y_final) / abs(y_final) * 100.0) if abs(y_final) > 1e-9 else 0.0

    print("=== CONTROL TRANSFER FUNCTION REPORT ===")
    print("Poles:", np.round(poles, 4))
    print("Zeros:", np.round(zeros, 4))
    print(f"DC Gain = {dc_gain:.4f} | Step Peak = {y_peak:.4f} | Overshoot = {max(0.0, overshoot):.2f}%")
    print(f"Gain Margin = {f'{gm_db:.2f} dB' if gm_db is not None else 'Inf'} | Phase Margin = {f'{pm_deg:.2f} deg' if pm_deg is not None else 'N/A'}")

    fig = plt.figure(figsize=(7.6, 5.8), facecolor="#0b0f19")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax_m = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[1, 0], sharex=ax_m)
    ax_s = fig.add_subplot(gs[:, 1])

    _style_ax(ax_m, title="Bode Magnitude", ylabel="Mag [dB]")
    ax_m.semilogx(w, mag, color="#38bdf8", linewidth=2)
    ax_m.axhline(0, color="#fbbf24", linestyle="--", linewidth=0.9, alpha=0.7)

    _style_ax(ax_p, title="Bode Phase", xlabel="Frequency [rad/s]", ylabel="Phase [deg]")
    ax_p.semilogx(w, phase, color="#a78bfa", linewidth=2)
    ax_p.axhline(-180, color="#ff4d6d", linestyle="--", linewidth=0.9, alpha=0.7)

    _style_ax(ax_s, title="Unit Step Response", xlabel="Time [s]", ylabel="Amplitude")
    ax_s.plot(t_step, y_step, color="#34d399", linewidth=2.2)
    if np.isfinite(dc_gain):
        ax_s.axhline(dc_gain, color="#94a3b8", linestyle="--", linewidth=0.9, label=f"Steady = {dc_gain:.2f}")
        ax_s.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)

    fig.suptitle(title, color="#f8fafc", fontsize=12, y=0.98)
    plt.tight_layout()
    return {"poles": [str(p) for p in np.round(poles, 4)], "dc_gain": dc_gain, "overshoot_pct": round(max(0.0, overshoot), 2)}


# 3. Mechanical Vibrations: Multi-DOF Natural Frequencies & Mode Shapes
def vibration_modal(M, K, title="Multi-DOF Modal Analysis"):
    M = np.asarray(M, dtype=float)
    K = np.asarray(K, dtype=float)
    evals, evecs = linalg.eigh(K, M)
    wn = np.sqrt(np.maximum(0.0, evals))
    fn = wn / (2.0 * np.pi)
    modes = np.zeros_like(evecs)
    for i in range(evecs.shape[1]):
        v = evecs[:, i]
        mx = np.max(np.abs(v))
        modes[:, i] = v / mx if mx > 0 else v

    print("=== MULTI-DOF MODAL ANALYSIS ===")
    for i in range(len(wn)):
        print(f"Mode {i+1}: wn = {wn[i]:.4f} rad/s (fn = {fn[i]:.4f} Hz) | shape = {np.round(modes[:, i], 4)}")

    n_dof = len(wn)
    dofs = np.arange(1, n_dof + 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor="#0b0f19")
    _style_ax(ax, title=title, xlabel="DOF Index", ylabel="Normalized Mode Amplitude")
    colors = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#ff4d6d"]
    for i in range(min(n_dof, 5)):
        ax.plot(dofs, modes[:, i], marker="o", linewidth=2.2, color=colors[i % len(colors)], label=f"Mode {i+1}: wn={wn[i]:.2f} rad/s")
    ax.axhline(0, color="#94a3b8", linestyle="--", linewidth=0.9)
    ax.set_xticks(dofs)
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    plt.tight_layout()
    return {"wn_rad_s": np.round(wn, 4).tolist(), "fn_hz": np.round(fn, 4).tolist(), "modes": np.round(modes, 4).tolist()}


# 4. Symbolic ODE Solver + Time-Domain Plot
def ode_solve(ode_lhs_str, ics=None, t_max=10.0, title="Symbolic ODE Solution"):
    t = sp.Symbol("t", real=True)
    y = sp.Function("y")
    locals_map = {"t": t, "y": y, "Derivative": sp.Derivative, "sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "pi": sp.pi, "sqrt": sp.sqrt}
    lhs = sp.sympify(ode_lhs_str, locals=locals_map)
    ics_sym = None
    if ics:
        ics_sym = {}
        for k, v in ics.items():
            ics_sym[sp.sympify(k, locals=locals_map)] = sp.sympify(v, locals=locals_map)
    sol = sp.dsolve(sp.Eq(lhs, 0), y(t), ics=ics_sym)
    print("=== SYMPY ODE SOLUTION ===")
    print("ODE:", sp.Eq(lhs, 0))
    print("Solution:", sol)
    try:
        rhs = sol.rhs
        if not rhs.free_symbols - {t}:
            f_num = sp.lambdify(t, rhs, "numpy")
            ts = np.linspace(0.0, float(t_max), 500)
            ys = np.real(np.broadcast_to(np.asarray(f_num(ts), dtype=complex), ts.shape))
            fig, ax = plt.subplots(figsize=(7.2, 4.0), facecolor="#0b0f19")
            _style_ax(ax, title=title, xlabel="t", ylabel="y(t)")
            ax.plot(ts, ys, color="#38bdf8", linewidth=2.2)
            plt.tight_layout()
    except Exception as e:
        print("Plot skipped (general constants present):", e)
    return str(sol)


# 5. Thermodynamics: Ideal Otto, Brayton, and Carnot Cycles
def thermo_cycle(kind="otto", r=9.0, rp=10.0, T1=300.0, P1=100.0, T3=1800.0, gamma=1.4, R=0.287):
    kind = str(kind).lower().strip()
    cv = R / (gamma - 1.0)
    cp = gamma * cv

    if kind == "otto":
        v1 = R * T1 / P1
        v2 = v1 / r
        T2 = T1 * (r ** (gamma - 1.0))
        P2 = P1 * (r ** gamma)
        v3 = v2
        P3 = P2 * (T3 / T2)
        v4 = v1
        T4 = T3 / (r ** (gamma - 1.0))
        P4 = P3 / (r ** gamma)
        q_in = cv * (T3 - T2)
        q_out = cv * (T4 - T1)
        w_net = q_in - q_out
        eta = 1.0 - 1.0 / (r ** (gamma - 1.0))
        # Curves
        v12 = np.linspace(v1, v2, 120); P12 = P1 * (v1 / v12) ** gamma
        v23 = np.full(60, v2); P23 = np.linspace(P2, P3, 60)
        v34 = np.linspace(v3, v4, 120); P34 = P3 * (v3 / v34) ** gamma
        v41 = np.full(60, v1); P41 = np.linspace(P4, P1, 60)
        s1 = 0.0; s2 = 0.0
        T23 = np.linspace(T2, T3, 80); s23 = s2 + cv * np.log(T23 / T2)
        s3 = s23[-1]; s4 = s3
        T41 = np.linspace(T4, T1, 80); s41 = s1 + cv * np.log(T41 / T1)
        pv_x = np.concatenate([v12, v23, v34, v41]); pv_y = np.concatenate([P12, P23, P34, P41])
        ts_x = np.concatenate([[s1, s2], s23, [s3, s4], s41]); ts_y = np.concatenate([[T1, T2], T23, [T3, T4], T41])
        pts_pv = [(v1, P1), (v2, P2), (v3, P3), (v4, P4)]
        pts_ts = [(s1, T1), (s2, T2), (s3, T3), (s4, T4)]
        label = f"Ideal Otto Cycle (r={r})"
    else:  # Brayton
        P2 = P1 * rp
        T2 = T1 * (rp ** ((gamma - 1.0) / gamma))
        v1 = R * T1 / P1; v2 = R * T2 / P2
        P3 = P2; v3 = R * T3 / P3
        P4 = P1; T4 = T3 / (rp ** ((gamma - 1.0) / gamma)); v4 = R * T4 / P4
        q_in = cp * (T3 - T2); q_out = cp * (T4 - T1); w_net = q_in - q_out
        eta = 1.0 - 1.0 / (rp ** ((gamma - 1.0) / gamma))
        v12 = np.linspace(v1, v2, 120); P12 = P1 * (v1 / v12) ** gamma
        v23 = np.linspace(v2, v3, 60); P23 = np.full(60, P2)
        v34 = np.linspace(v3, v4, 120); P34 = P3 * (v3 / v34) ** gamma
        v41 = np.linspace(v4, v1, 60); P41 = np.full(60, P1)
        s1 = 0.0; s2 = 0.0
        T23 = np.linspace(T2, T3, 80); s23 = s2 + cp * np.log(T23 / T2)
        s3 = s23[-1]; s4 = s3
        T41 = np.linspace(T4, T1, 80); s41 = s1 + cp * np.log(T41 / T1)
        pv_x = np.concatenate([v12, v23, v34, v41]); pv_y = np.concatenate([P12, P23, P34, P41])
        ts_x = np.concatenate([[s1, s2], s23, [s3, s4], s41]); ts_y = np.concatenate([[T1, T2], T23, [T3, T4], T41])
        pts_pv = [(v1, P1), (v2, P2), (v3, P3), (v4, P4)]
        pts_ts = [(s1, T1), (s2, T2), (s3, T3), (s4, T4)]
        label = f"Ideal Brayton Cycle (rp={rp})"

    print(f"=== {label.upper()} ===")
    print(f"States T [K]: T1={T1:.1f}, T2={T2:.1f}, T3={T3:.1f}, T4={T4:.1f}")
    print(f"q_in = {q_in:.2f} kJ/kg | w_net = {w_net:.2f} kJ/kg | Thermal Efficiency = {eta*100:.2f}%")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.9), facecolor="#0b0f19")
    _style_ax(ax1, title=f"{label} — P-v", xlabel="v [m^3/kg]", ylabel="P [kPa]")
    ax1.plot(pv_x, pv_y, color="#38bdf8", linewidth=2.1)
    for idx, (vx, px) in enumerate(pts_pv, 1):
        ax1.scatter([vx], [px], color="#fbbf24", zorder=5)
        ax1.annotate(f"{idx}", (vx, px), xytext=(4, 4), textcoords="offset points", color="#fbbf24", fontsize=9)

    _style_ax(ax2, title="T-s Diagram", xlabel="Delta s [kJ/(kg.K)]", ylabel="T [K]")
    ax2.plot(ts_x, ts_y, color="#a78bfa", linewidth=2.1)
    for idx, (sx, tx) in enumerate(pts_ts, 1):
        ax2.scatter([sx], [tx], color="#34d399", zorder=5)
        ax2.annotate(f"{idx}", (sx, tx), xytext=(4, 4), textcoords="offset points", color="#34d399", fontsize=9)
    plt.tight_layout()
    return {"cycle": kind, "efficiency_pct": round(eta * 100.0, 2), "w_net_kj_kg": round(w_net, 2), "q_in_kj_kg": round(q_in, 2)}
"""


def audit_plot_png(png_path: Path) -> Dict[str, Any]:
    try:
        img = mpimg.imread(str(png_path))
        rgb = np.stack([img, img, img], axis=-1) if img.ndim == 2 else img[:, :, :3].astype(np.float32)
        if rgb.max() > 1.5:
            rgb = rgb / 255.0
        h, w, _ = rgb.shape
        inner = rgb[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
        std = float(np.std(inner))
        pure_black_pct = float(np.mean(np.max(inner, axis=2) < 0.025) * 100.0)
        pure_white_pct = float(np.mean(np.min(inner, axis=2) > 0.975) * 100.0)

        warning = None
        if std < 0.015:
            warning = "PLOT_BLANK_OR_FLAT_FIX_CODE"
        elif pure_black_pct > 82.0:
            warning = "PLOT_MOSTLY_BLACK_NAN_OR_OVERFLOW_USE_LM_DOMAIN_COLOR"
        elif pure_white_pct > 96.0:
            warning = "PLOT_MOSTLY_WHITE_EMPTY_CHECK_LIMITS"

        return {"ok": warning is None, "std": round(std, 4), "pure_black_pct": round(pure_black_pct, 1), "pure_white_pct": round(pure_white_pct, 1), "warning": warning}
    except Exception as e:
        return {"ok": True, "warning": None, "audit_error": str(e)}


def verify_auth(authorization: Optional[str] = Header(default=None)):
    token = (authorization or "").replace("Bearer ", "").strip()
    if SECRET and token != SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")


def load_cache() -> Dict[str, Any]:
    if not TEMP_FSRS_PATH.exists():
        return {}
    try:
        return json.loads(TEMP_FSRS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_cache(cards: Dict[str, Any]):
    try:
        TEMP_FSRS_PATH.write_text(json.dumps(cards, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


class PythonReq(BaseModel):
    code: str
    timeout: int = 25


class PdfExtractReq(BaseModel):
    filename: str = "document.pdf"
    data_base64: str
    max_pages: int = 40


class FsrsReviewReq(BaseModel):
    topic_id: str
    title: str = ""
    course: str = "عمومی"
    rating: int = 3
    card_state: Optional[Dict[str, Any]] = None


class FsrsDueReq(BaseModel):
    cards: List[Dict[str, Any]] = []
    limit: int = 15


class NeuroTask(BaseModel):
    title: str
    priority: str = "med"
    category: str = ""
    estimated_min: int = 45
    due: str = ""


class NeuroPlanReq(BaseModel):
    tasks: List[NeuroTask]
    available_hours: float = 4.5
    energy_level: int = 4
    start_hour: int = 9


@app.get("/health")
def health():
    return {
        "ok": True,
        "engine": "life-os-cloud-brain",
        "version": "1.3.0",
        "runtime": "render-docker-python",
        "helpers": [
            "lm.domain_color",
            "lm.residue_report",
            "lm.fourier_series_plot",
            "lm.beam_sfd_bmd",
            "lm.control_bode_step",
            "lm.vibration_modal",
            "lm.ode_solve",
            "lm.thermo_cycle",
        ],
        "pdf_extractor": True,
        "python": sys.version.split()[0],
        "utc": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/pdf/extract", dependencies=[Depends(verify_auth)])
def extract_pdf(req: PdfExtractReq):
    try:
        raw = base64.b64decode(req.data_base64)
        if len(raw) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="PDF exceeds 15 MB cloud limit")
        reader = PdfReader(io.BytesIO(raw))
        total_pages = len(reader.pages)
        limit = max(1, min(int(req.max_pages or 40), total_pages))

        pages_out = []
        chunks = []
        for idx in range(limit):
            txt = (reader.pages[idx].extract_text() or "").strip()
            if txt:
                pages_out.append({"page": idx + 1, "text": txt[:4000]})
                chunks.append(f"--- Page {idx + 1} ---\n{txt}")

        full_text = "\n\n".join(chunks)
        return {
            "ok": True,
            "filename": req.filename,
            "total_pages": total_pages,
            "extracted_pages": len(pages_out),
            "char_count": len(full_text),
            "text": full_text[:35000],
            "preview": full_text[:1800],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"PDF parse error: {e}")


@app.post("/run-python", dependencies=[Depends(verify_auth)])
def run_python(req: PythonReq):
    t0 = time.perf_counter()
    timeout = max(3, min(int(req.timeout or 25), 55))

    with tempfile.TemporaryDirectory(prefix="lifeos_py_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "lifeos_math.py").write_text(LIFEOS_MATH_SOURCE, encoding="utf-8")
        user_file = tmp / "user_script.py"
        runner_file = tmp / "runner.py"
        plots_dir = tmp / "plots"
        plots_dir.mkdir(exist_ok=True)
        user_file.write_text(req.code, encoding="utf-8")

        runner_code = f"""
import os, sys
sys.path.insert(0, {str(tmp)!r})
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
import scipy
import lifeos_math as lm
plt.show = lambda *a, **kw: None

ns = {{"__name__": "__main__", "np": np, "sp": sp, "scipy": scipy, "plt": plt, "lm": lm, "lifeos_math": lm}}
with open({str(user_file)!r}, "r", encoding="utf-8") as f:
    src = f.read()

exec(compile(src, "cloud_script.py", "exec"), ns)

for idx, num in enumerate(plt.get_fignums()):
    fig = plt.figure(num)
    fig.savefig(os.path.join({str(plots_dir)!r}, f"plot_{{idx}}.png"), dpi=140, bbox_inches="tight")
plt.close("all")
"""
        runner_file.write_text(runner_code, encoding="utf-8")

        try:
            proc = subprocess.run([sys.executable, str(runner_file)], cwd=str(tmp), capture_output=True, text=True, timeout=timeout)
            images, image_audit = [], []
            for p in sorted(plots_dir.glob("plot_*.png"))[:5]:
                image_audit.append(audit_plot_png(p))
                images.append("data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii"))
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "stdout": proc.stdout[:12000],
                "stderr": proc.stderr[:6000],
                "images": images,
                "image_audit": image_audit,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "exit_code": -1, "stdout": "", "stderr": f"Execution timed out after {timeout}s", "images": [], "image_audit": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.post("/fsrs/review", dependencies=[Depends(verify_auth)])
def fsrs_review(req: FsrsReviewReq):
    rating_map = {1: Rating.Again, 2: Rating.Hard, 3: Rating.Good, 4: Rating.Easy}
    rating_enum = rating_map.get(int(req.rating), Rating.Good)
    cache = load_cache()
    existing_state = req.card_state or cache.get(req.topic_id, {}).get("card")

    scheduler = Scheduler(desired_retention=0.90)
    now = datetime.now(timezone.utc)
    card = Card.from_dict(existing_state) if existing_state else Card()
    updated_card, _ = scheduler.review_card(card, rating_enum, review_datetime=now)
    try:
        retrievability = float(scheduler.get_card_retrievability(updated_card))
    except Exception:
        retrievability = 1.0

    card_dict = updated_card.to_dict()
    due_dt = updated_card.due
    next_days = max(0.0, round((due_dt - now).total_seconds() / 86400.0, 2))
    cache[req.topic_id] = {"topic_id": req.topic_id, "title": req.title or req.topic_id, "course": req.course, "card": card_dict}
    save_cache(cache)

    return {
        "ok": True,
        "topic_id": req.topic_id,
        "title": req.title or req.topic_id,
        "course": req.course,
        "stability_days": round(float(updated_card.stability or 0.0), 2),
        "difficulty": round(float(updated_card.difficulty or 0.0), 2),
        "retrievability_pct": round(retrievability * 100.0, 1),
        "next_due_utc": due_dt.isoformat(),
        "next_interval_days": next_days,
        "card_state": card_dict,
    }


@app.post("/fsrs/due", dependencies=[Depends(verify_auth)])
def fsrs_due(req: FsrsDueReq):
    scheduler = Scheduler(desired_retention=0.90)
    now = datetime.now(timezone.utc)
    source_items = req.cards if req.cards else list(load_cache().values())
    ranked = []
    for entry in source_items:
        try:
            card_data = entry.get("card") or entry.get("card_state")
            if not card_data:
                continue
            card = Card.from_dict(card_data)
            try:
                r = float(scheduler.get_card_retrievability(card))
            except Exception:
                r = 0.0
            due_dt = card.due
            ranked.append({
                "topic_id": entry.get("topic_id", ""),
                "title": entry.get("title", ""),
                "course": entry.get("course", "عمومی"),
                "is_due": due_dt <= now,
                "retrievability_pct": round(r * 100.0, 1),
                "stability_days": round(float(card.stability or 0.0), 2),
                "difficulty": round(float(card.difficulty or 0.0), 2),
                "due_utc": due_dt.isoformat(),
            })
        except Exception:
            continue
    ranked.sort(key=lambda x: (not x["is_due"], x["retrievability_pct"], x["due_utc"]))
    return {"ok": True, "total_cards": len(ranked), "due_count": sum(1 for x in ranked if x["is_due"]), "items": ranked[: req.limit]}


@app.post("/neuro/plan", dependencies=[Depends(verify_auth)])
def neuro_plan(req: NeuroPlanReq):
    deep_kw = ("ریاضی", "دینامیک", "ترمو", "مقاومت", "مواد", "عددی", "کنترل", "کد", "پایتون", "متلب", "امتحان", "تمرین", "اثبات", "code", "math", "exam", "python", "matlab")
    creative_kw = ("طراحی", "پوستر", "پروژه", "پژوهش", "مقاله", "تدوین", "design", "ui", "write")

    def classify(t: NeuroTask):
        txt = f"{t.title} {t.category}".lower()
        p_score = {"high": 3, "med": 2, "low": 1}.get(t.priority, 2)
        if any(k in txt for k in deep_kw):
            tier, label = 1, "Tier 1 — Prefrontal Deep Work"
        elif any(k in txt for k in creative_kw):
            tier, label = 2, "Tier 2 — Creative / Analytical"
        else:
            tier, label = 3, "Tier 3 — Execution / Admin"
        return {"task": t, "tier": tier, "tier_label": label, "score": p_score * 10 + (4 - tier) * 3}

    ranked = sorted([classify(t) for t in req.tasks], key=lambda x: -x["score"])
    mits, overflow = ranked[:3], ranked[3:]
    total_min = int(max(1.0, req.available_hours) * 60)
    cursor_min = req.start_hour * 60
    used_min = 0
    blocks = []

    def fmt(m: int) -> str:
        h, mm = divmod(m % 1440, 60)
        return f"{h:02d}:{mm:02d}"

    for idx, item in enumerate(mits):
        if used_min >= total_min:
            break
        dur = min(90 if req.energy_level >= 3 else 50, max(25, item["task"].estimated_min), total_min - used_min)
        s_t, e_t = fmt(cursor_min), fmt(cursor_min + dur)
        blocks.append({
            "slot": f"{s_t} - {e_t}",
            "duration_min": dur,
            "title": item["task"].title,
            "tier": item["tier_label"],
            "if_then_trigger": f"اگر ساعت {s_t} شد، گوشی را دور می‌گذارم و ۲ دقیقه اول روی «{item['task'].title}» شروع می‌کنم.",
        })
        cursor_min += dur
        used_min += dur
        if idx < len(mits) - 1 and (used_min + 15) <= total_min:
            blocks.append({
                "slot": f"{fmt(cursor_min)} - {fmt(cursor_min + 15)}",
                "duration_min": 15,
                "title": "وقفه تثبیت عصبی (NSDR / استراحت بدون صفحه نمایش)",
                "tier": "Neural Consolidation",
                "if_then_trigger": "بلافاصله پس از بلوک، ۱۵ دقیقه استراحت بدون موبایل برای تثبیت حافظه.",
            })
            cursor_min += 15
            used_min += 15

    return {
        "ok": True,
        "neuro_protocol": {"working_memory_cap": 3, "ultradian_block_min": 90 if req.energy_level >= 3 else 50, "consolidation_break_min": 15},
        "schedule": blocks,
        "deferred_to_prevent_overload": [x["task"].title for x in overflow],
    }