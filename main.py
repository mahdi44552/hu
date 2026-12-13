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

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fsrs import Card, Rating, Scheduler
from pydantic import BaseModel

app = FastAPI(title="Life OS Cloud Brain", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SECRET = os.environ.get("LIFE_OS_BRAIN_SECRET", "1234").strip()
TEMP_FSRS_PATH = Path("/tmp/lifeos_fsrs_cache.json")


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
    rating: int = 3  # 1=Again, 2=Hard, 3=Good, 4=Easy
    card_state: Optional[Dict[str, Any]] = None  # Passed from D1 for permanent persistence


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
        "runtime": "render-docker-python",
        "python": sys.version.split()[0],
        "utc": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/run-python", dependencies=[Depends(verify_auth)])
def run_python(req: PythonReq):
    t0 = time.perf_counter()
    timeout = max(3, min(int(req.timeout or 25), 55))

    with tempfile.TemporaryDirectory(prefix="lifeos_py_") as tmpdir:
        tmp = Path(tmpdir)
        user_file = tmp / "user_script.py"
        runner_file = tmp / "runner.py"
        plots_dir = tmp / "plots"
        plots_dir.mkdir(exist_ok=True)

        user_file.write_text(req.code, encoding="utf-8")
        runner_code = f"""
import os
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **kw: None

ns = {{"__name__": "__main__"}}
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
            for p in sorted(plots_dir.glob("plot_*.png"))[:5]:
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                images.append(f"data:image/png;base64,{b64}")

            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "stdout": proc.stdout[:12000],
                "stderr": proc.stderr[:6000],
                "images": images,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Execution timed out after {timeout}s",
                "images": [],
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