import base64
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

app = FastAPI(title="Life OS Cloud Brain", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SECRET = os.environ.get("LIFE_OS_BRAIN_SECRET", "1234").strip()
TEMP_FSRS_PATH = Path("/tmp/lifeos_fsrs_cache.json")

# Pre-bundled scientific & complex-analysis helper toolkit (auto-available as `lm`)
LIFEOS_MATH_SOURCE = r"""
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb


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

    # Phase -> Hue [0, 1]
    H = np.clip((arg_safe + np.pi) / (2.0 * np.pi), 0.0, 1.0)
    # Smooth arctan lightness: |w|=0 -> dark, |w|=1 -> vivid, |w|->inf -> white
    L = (2.0 / np.pi) * np.arctan(mag_safe)
    # Modulus & phase contour lines for engineering readability
    log_m = np.log2(np.clip(mag_safe, 1e-12, 1e12))
    mod_rings = 0.86 + 0.14 * np.cos(2.0 * np.pi * log_m)

    V = np.where(L <= 0.5, 2.0 * L, 1.0) * mod_rings
    S = np.where(L <= 0.5, 0.96, 2.0 * (1.0 - L) * 0.96)

    # Overflow / essential-singularity blowup -> bright soft glow instead of black NaN
    S = np.where(bad, 0.12, S)
    V = np.where(bad, 0.94, V)

    hsv = np.stack([H, np.clip(S, 0.0, 1.0), np.clip(V, 0.0, 1.0)], axis=-1)
    rgb = hsv_to_rgb(hsv)

    fig, ax = plt.subplots(figsize=(6.8, 5.6), facecolor="#0b0f19")
    ax.set_facecolor("#0b0f19")
    ax.imshow(
        rgb,
        origin="lower",
        extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
        aspect="equal",
        interpolation="bilinear",
    )

    ax.axhline(0, color="#ffffff", alpha=0.35, linewidth=0.9, linestyle="--")
    ax.axvline(0, color="#ffffff", alpha=0.35, linewidth=0.9, linestyle="--")
    if show_grid:
        ax.grid(True, color="#ffffff", alpha=0.14, linewidth=0.5)

    if contour is not None:
        c = np.asarray(contour, dtype=np.complex128)
        ax.plot(c.real, c.imag, color="#ffffff", linewidth=2.2, linestyle="-", label="Contour C")

    if poles:
        px = [complex(p).real for p in poles]
        py = [complex(p).imag for p in poles]
        ax.scatter(px, py, marker="x", s=95, linewidths=2.4, color="#ff4d6d", zorder=6, label="Poles / Singularities")

    if zeros:
        zx = [complex(z0).real for z0 in zeros]
        zy = [complex(z0).imag for z0 in zeros]
        ax.scatter(zx, zy, marker="o", s=70, facecolors="none", edgecolors="#38bdf8", linewidths=2.0, zorder=6, label="Zeros")

    # Compact phase legend bar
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
        laurent_w = sp.series(g, w, 0, 6).removeO()
        laurent_inf = laurent_w.subs(w, 1 / z)
    except Exception:
        laurent_inf = "Unavailable"

    print("=== SYMPY VERIFIED RESIDUE REPORT ===")
    print(f"f({var}) =", expr)
    print(f"Laurent expansion near infinity: {laurent_inf}")
    print(f"Coefficient c_(-1) of 1/{var} near infinity = {c_minus_1}")
    print(f"Res(f, infinity) = -c_(-1) = {res_inf}")
    print(f"Counterclockwise integral (1/(2*pi*i)) * oint_{{|{var}|=R}} f({var}) d{var} = +c_(-1) = {c_minus_1}")

    finite_residues = {}
    try:
        denom = sp.fraction(sp.together(expr))[1]
        cand = list(sp.solve(denom, z))
        for p in cand[:8]:
            try:
                r = sp.simplify(sp.residue(expr, z, p))
                finite_residues[str(p)] = str(r)
                print(f"Res(f, {var}={p}) = {r}")
            except Exception as e:
                print(f"Res(f, {var}={p}) = [non-elementary / essential: {e}]")
    except Exception:
        pass

    return {
        "expr": str(expr),
        "laurent_inf": str(laurent_inf),
        "c_minus_1": str(c_minus_1),
        "res_infinity": str(res_inf),
        "finite_residues": finite_residues,
    }


def fourier_series_plot(expr_str, L=np.pi, terms_list=(1, 3, 10), title="Fourier Series Approximation"):
    x = sp.Symbol("x", real=True)
    L_sp = sp.nsimplify(L)
    expr = sp.sympify(expr_str, locals={"x": x, "pi": sp.pi, "Abs": sp.Abs})
    fs = sp.fourier_series(expr, (x, -L_sp, L_sp))

    xs = np.linspace(-float(L), float(L), 600)
    f_num = sp.lambdify(x, expr, "numpy")
    y_true = np.broadcast_to(np.asarray(f_num(xs), dtype=float), xs.shape)

    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor="#0b0f19")
    ax.set_facecolor("#0b0f19")
    ax.plot(xs, y_true, color="#f8fafc", linewidth=2.2, linestyle="--", label="Original f(x)")

    colors = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24"]
    for idx, n in enumerate(terms_list):
        trunc = fs.truncate(n)
        t_num = sp.lambdify(x, trunc, "numpy")
        yt = np.broadcast_to(np.asarray(t_num(xs), dtype=float), xs.shape)
        ax.plot(xs, yt, color=colors[idx % len(colors)], linewidth=1.8, label=f"N = {n}")

    ax.set_title(title, color="#f8fafc")
    ax.set_xlabel("x", color="#cbd5e1")
    ax.set_ylabel("f(x)", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(True, alpha=0.2, color="#64748b")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    plt.tight_layout()

    print("a0 =", sp.simplify(fs.a0))
    print("First 4 terms =", fs.truncate(4))
    return fig, ax, fs
"""


def audit_plot_png(png_path: Path) -> Dict[str, Any]:
    try:
        img = mpimg.imread(str(png_path))
        if img.ndim == 2:
            rgb = np.stack([img, img, img], axis=-1)
        else:
            rgb = img[:, :, :3].astype(np.float32)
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

        return {
            "ok": warning is None,
            "std": round(std, 4),
            "pure_black_pct": round(pure_black_pct, 1),
            "pure_white_pct": round(pure_white_pct, 1),
            "warning": warning,
        }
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
        "version": "1.2.0",
        "runtime": "render-docker-python",
        "helpers": ["lm.domain_color", "lm.residue_report", "lm.fourier_series_plot"],
        "python": sys.version.split()[0],
        "utc": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/run-python", dependencies=[Depends(verify_auth)])
def run_python(req: PythonReq):
    t0 = time.perf_counter()
    timeout = max(3, min(int(req.timeout or 25), 55))

    with tempfile.TemporaryDirectory(prefix="lifeos_py_") as tmpdir:
        tmp = Path(tmpdir)
        helper_file = tmp / "lifeos_math.py"
        user_file = tmp / "user_script.py"
        runner_file = tmp / "runner.py"
        plots_dir = tmp / "plots"
        plots_dir.mkdir(exist_ok=True)

        helper_file.write_text(LIFEOS_MATH_SOURCE, encoding="utf-8")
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
import lifeos_math as lm
plt.show = lambda *a, **kw: None

ns = {{
    "__name__": "__main__",
    "np": np,
    "sp": sp,
    "plt": plt,
    "lm": lm,
    "lifeos_math": lm,
}}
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
            proc = subprocess.run(
                [sys.executable, str(runner_file)],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            images = []
            image_audit = []
            for p in sorted(plots_dir.glob("plot_*.png"))[:5]:
                image_audit.append(audit_plot_png(p))
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                images.append(f"data:image/png;base64,{b64}")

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
            return {
                "ok": False,
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Execution timed out after {timeout}s",
                "images": [],
                "image_audit": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }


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

    cache[req.topic_id] = {
        "topic_id": req.topic_id,
        "title": req.title or req.topic_id,
        "course": req.course,
        "card": card_dict,
    }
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
    return {
        "ok": True,
        "total_cards": len(ranked),
        "due_count": sum(1 for x in ranked if x["is_due"]),
        "items": ranked[: req.limit],
    }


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
        "neuro_protocol": {
            "working_memory_cap": 3,
            "ultradian_block_min": 90 if req.energy_level >= 3 else 50,
            "consolidation_break_min": 15,
        },
        "schedule": blocks,
        "deferred_to_prevent_overload": [x["task"].title for x in overflow],
    }
