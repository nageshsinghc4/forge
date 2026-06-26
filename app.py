"""
Forge - AI powered learning assistant
Run with: panel serve app.py --autoreload
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.resolve()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import re
import threading

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import param
import panel as pn

from database import init_db, save_profile, load_profile, list_learners, delete_profile
from models import LearnerProfile, QuizQuestion
from sm2 import get_overdue_revisions
from agents.plan_agent import build_curriculum, get_next_topic
from agents.quiz_agent import evaluate_quiz
from agents.coach_agent import start_session, end_session, chat_with_coach, socratic_chat
from agents.flashcard_agent import generate_flashcards
from agents.scenario_agent import generate_scenario, evaluate_scenario_response
from agents.revision_agent import get_revision_schedule
from agents.performance_agent import analyze_performance

pn.extension("tabulator", sizing_mode="stretch_width", notifications=True)
init_db()


# ════════════════════════════════════════════════════════════════════════════
# App state
# ════════════════════════════════════════════════════════════════════════════

class AppState(param.Parameterized):
    learner        = param.Parameter(default=None)
    view           = param.String(default="home")
    notice         = param.String(default="")
    session_ctx    = param.Dict(default={})
    questions      = param.List(default=[])
    answers        = param.Dict(default={})
    quiz_done      = param.Boolean(default=False)
    session_result = param.Parameter(default=None)
    chat_history   = param.List(default=[])

STATE = AppState()

_PROTECTED_VIEWS = {"dashboard", "session", "progress", "chat"}


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def _run_bg(fn, *args, on_done=None, **kwargs):
    def _worker():
        try:    result = fn(*args, **kwargs)
        except Exception as exc: result = exc
        if on_done:
            pn.state.execute(lambda: on_done(result))
    threading.Thread(target=_worker, daemon=True).start()

def _set_view(v: str):
    if v in _PROTECTED_VIEWS and STATE.learner is None:
        STATE.notice = "Please select or create a learner profile first."
        STATE.view = "home"
    else:
        STATE.notice = ""
        STATE.view = v


# ════════════════════════════════════════════════════════════════════════════
# Design system  —  elegant light modern theme
# ════════════════════════════════════════════════════════════════════════════
#
#   Page bg:   #f7faf8  (near-white with faint green undertone)
#   Cards:     #ffffff  (white with soft shadow)
#   Borders:   #c8ddd1  (light sage — airy, not heavy)
#   Text:      T1 near-black  /  T2 slate-gray  /  T3 muted gray
#   Accent:    #16a34a  (emerald green — single action color)
#   Buttons:   pill shape (50px radius), gradient emerald primary
#

FORGE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --bg:   #f7faf8;
  --c1:   #ffffff;
  --c2:   #f0f7f3;
  --c3:   #e5f0ea;
  --b1:   #c8ddd1;
  --b2:   #aecfba;
  --b3:   #8fb8a0;
  --t1:   #111827;
  --t2:   #374151;
  --t3:   #6b7280;
  --ac:   #16a34a;
  --ac2:  #15803d;
  --acs:  #dcfce7;
  --ok:   #166534;
  --warn: #92400e;
  --err:  #991b1b;
  --r:    12px;
  --rl:   16px;
  --tr:   all 0.18s ease;
  --font: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  --fs-xs: .72em;
  --fs-sm: .8em;
  --fs-md: .875em;
  --fs-lg: 1em;
}

/* ── Global font reset — overrides Bootstrap and Bokeh defaults ── */
html {
  font-size: 16px !important;
}
html, body,
*, *::before, *::after,
input, select, textarea, button,
.bk-root *, .pn-main *, .pn-sidebar *,
.bk-btn, .bk-input, .bk label {
  font-family: var(--font) !important;
}

html, body { background: var(--bg) !important; }
/* Ensure Panel/Bootstrap containers don't shrink the base */
.pn-main, .pn-sidebar, .container-fluid, .bk-root {
  font-size: 1rem !important;
}
/* Panel layout wrappers: transparent so page bg bleeds through without boxing artifacts */
.bk-Column, .bk-Row, .bk-WidgetBox, .pn-main, .pn-wrapper { background: transparent !important; }
.fast-list-template-main { background: var(--bg) !important; }
/* Anvil icon helpers */
.anvil-icon { mix-blend-mode: multiply; display: block; }
.anvil-icon-inv { filter: brightness(0) invert(1); display: block; }

/* ── Cards ──────────────────────────────────────────────────── */
.fc {
  background: var(--c1);
  border: 1.5px solid var(--b1);
  border-radius: var(--rl);
  padding: 18px 22px;
  margin-bottom: 12px;
  transition: border-color .17s ease, box-shadow .17s ease;
}
.fc:hover { border-color: var(--b2); box-shadow: 0 2px 12px rgba(26,51,38,.1); }
.fc-title { color: var(--t3); font-size: .75rem; font-weight: 700;
            text-transform: uppercase; letter-spacing: .1em; margin-bottom: 9px; }
.fc-h2    { color: var(--t1); font-size: 1.05rem; font-weight: 700; margin: 5px 0; }
.fc-p     { color: var(--t2); font-size: .9375rem; line-height: 1.65; }
.fc-hint  { color: var(--ac); font-size: .875rem; line-height: 1.6; font-style: italic; }

/* ── KPI cards ──────────────────────────────────────────────── */
.fkpi {
  background: var(--c1);
  border: 1.5px solid var(--b1);
  border-radius: var(--rl);
  padding: 20px 22px;
  transition: var(--tr);
}
.fkpi:hover { box-shadow: 0 4px 16px rgba(26,51,38,.12); border-color: var(--b2); }
.fkpi-title { color: var(--t3); font-size: .75rem; font-weight: 700;
              text-transform: uppercase; letter-spacing: .1em; margin-bottom: 8px; }
.fkpi-val   { color: var(--t1); font-size: 2rem; font-weight: 700; line-height: 1.1; }
.fkpi-sub   { color: var(--t3); font-size: .8125rem; margin-top: 5px; }

/* ── Badges ─────────────────────────────────────────────────── */
.fbadge { display: inline-flex; align-items: center; padding: 3px 11px;
          border-radius: 20px; font-size: .75rem; font-weight: 600; }
.fbadge-rev { background: rgba(146,64,14,.08); color: var(--warn); border: 1.5px solid rgba(146,64,14,.3); }
.fbadge-new { background: var(--acs); color: var(--ok); border: 1.5px solid rgba(22,101,52,.3); }

/* ── Tags ───────────────────────────────────────────────────── */
.ftag { display: inline-block; padding: 2px 9px; border-radius: 6px; font-size: .75rem;
        margin: 2px; background: var(--c2); color: var(--t2); border: 1px solid var(--b1); }
.ftag.weak   { background: rgba(153,27,27,.07);  color: #b91c1c; border-color: rgba(153,27,27,.3); }
.ftag.strong { background: rgba(22,101,52,.08);  color: var(--ok); border-color: rgba(22,101,52,.3); }

/* ── Progress bar ───────────────────────────────────────────── */
.fprog-track { background: var(--c3); border: 1px solid var(--b1); border-radius: 6px;
               height: 8px; margin: 10px 0; overflow: hidden; }
.fprog-fill  { height: 8px; border-radius: 4px; background: var(--ac); transition: width .8s ease; }

/* ── Primary button ─────────────────────────────────────────── */
.fbtn-p .bk-btn {
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%) !important;
  border: none !important;
  border-radius: 50px !important;
  color: #fff !important;
  font-weight: 600 !important;
  font-size: .9375rem !important;
  font-family: inherit !important;
  padding: 10px 26px !important;
  box-shadow: 0 2px 12px rgba(22,163,74,.3) !important;
  transition: var(--tr) !important;
  cursor: pointer !important;
  letter-spacing: .01em !important;
}
.fbtn-p .bk-btn:hover {
  background: linear-gradient(135deg, #16a34a 0%, #15803d 100%) !important;
  box-shadow: 0 6px 22px rgba(22,163,74,.38) !important;
  transform: translateY(-1px) !important;
}
.fbtn-p .bk-btn:active { transform: translateY(0) !important; }

/* ── Secondary button — emerald ghost ───────────────────────── */
.fbtn-g .bk-btn {
  background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%) !important;
  border: 1.5px solid #86efac !important;
  border-radius: 50px !important;
  color: #059669 !important;
  font-size: .9375rem !important;
  font-family: inherit !important;
  font-weight: 600 !important;
  padding: 10px 22px !important;
  box-shadow: 0 1px 6px rgba(22,163,74,.15) !important;
  transition: all .18s ease !important;
  cursor: pointer !important;
}
.fbtn-g .bk-btn:hover {
  background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%) !important;
  border-color: #4ade80 !important;
  box-shadow: 0 4px 16px rgba(22,163,74,.25) !important;
  transform: translateY(-1px) !important;
}
.fbtn-g .bk-btn:active { transform: translateY(0) !important; }

/* ── Sidebar nav ─────────────────────────────────────────────── */
.forge-nav .bk-btn {
  background: transparent !important;
  border: none !important;
  border-radius: 10px !important;
  color: var(--t2) !important;
  text-align: left !important;
  padding: 9px 14px !important;
  font-size: .875rem !important;
  width: 100% !important;
  font-family: inherit !important;
  font-weight: 500 !important;
  transition: var(--tr) !important;
}
.forge-nav .bk-btn:hover {
  background: var(--c2) !important;
  color: var(--t1) !important;
}
.forge-nav-on .bk-btn {
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%) !important;
  color: #fff !important;
  font-weight: 600 !important;
  box-shadow: 0 2px 10px rgba(22,163,74,.28) !important;
}

/* ── Forms ──────────────────────────────────────────────────── */
.bk-input {
  background: var(--c1) !important;
  border: 1.5px solid var(--b1) !important;
  border-radius: var(--r) !important;
  color: var(--t1) !important;
  font-family: inherit !important;
}
.bk-input:focus {
  border-color: var(--ac) !important;
  box-shadow: 0 0 0 3px rgba(20,83,45,.15) !important;
  outline: none !important;
}
.bk-input::placeholder { color: var(--t3) !important; }
.bk label { color: var(--t2) !important; font-size: .875rem !important; font-weight: 500 !important; }

/* ── Spinner ────────────────────────────────────────────────── */
.fspinner { display: flex; align-items: center; justify-content: center;
            gap: 12px; padding: 36px; color: var(--t2); font-size: .9375rem; }
.fspin-ring { width: 28px; height: 28px; border-radius: 50%;
              border: 3px solid var(--c3); border-top-color: var(--ac);
              animation: fspin .8s linear infinite; flex-shrink: 0; }
@keyframes fspin { to { transform: rotate(360deg); } }

/* ── Logo — gradient title ──────────────────────────────────── */
.forge-logo-name {
  font-size: 1.5rem;
  font-weight: 800;
  letter-spacing: -.03em;
  background: linear-gradient(135deg, #0c1f14 0%, #14532d 45%, #22c55e 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  display: inline-block;
}
.forge-logo-tag { color: var(--t3); font-size: .75rem; display: block;
                  letter-spacing: .07em; margin-top: -2px; }

/* ── Chat view (sidebar nav → main content) ─────────────────── */

.fcp-panel-inner {
  background: var(--c1);
  border: 1.5px solid var(--b1);
  border-radius: var(--rl);
  overflow: hidden;
  box-shadow: 0 4px 20px rgba(0,0,0,.08);
  max-width: 700px;
}
.fcp-header {
  padding: 12px 16px;
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
  display: flex; align-items: center; justify-content: space-between;
}
.fcp-header-left { display: flex; align-items: center; gap: 8px; }
.fcp-dot  { width: 8px; height: 8px; background: #86efac; border-radius: 50%;
            box-shadow: 0 0 6px rgba(134,239,172,.7); }
.fcp-title { color: #fff; font-weight: 600; font-size: .9375rem; }
.fcp-close { color: rgba(255,255,255,.75); cursor: pointer; font-size: .9375rem;
             padding: 2px 6px; border-radius: 4px; transition: var(--tr); }
.fcp-close:hover { background: rgba(255,255,255,.15); color: #fff; }

.fcp-msgs {
  height: 320px; overflow-y: auto;
  padding: 16px 14px;
  display: flex; flex-direction: column; gap: 12px;
  background: var(--bg);
  scroll-behavior: smooth;
}
.fcp-msgs::-webkit-scrollbar { width: 4px; }
.fcp-msgs::-webkit-scrollbar-thumb { background: var(--b1); border-radius: 2px; opacity: .4; }

.fcp-empty { display: flex; align-items: center; justify-content: center;
             height: 100%; color: var(--t3); font-size: .875rem; text-align: center; padding: 20px; }

.fcp-msg { display: flex; max-width: 88%; }
.fcp-msg.fcp-user { flex-direction: row-reverse; align-self: flex-end; }
.fcp-msg.fcp-ai   { flex-direction: row; align-self: flex-start; }
.fcp-bub { padding: 9px 13px; border-radius: 14px; font-size: .9rem; line-height: 1.55;
           word-break: break-word; }
.fcp-msg.fcp-user .fcp-bub { background: var(--ac); color: #fff;
                              border-radius: 14px 14px 4px 14px;
                              border: 1.5px solid var(--b1); }
.fcp-msg.fcp-ai   .fcp-bub { background: var(--c1); color: var(--t1);
                              border: 1.5px solid var(--b1);
                              border-radius: 14px 14px 14px 4px; }

/* Typing dots */
.ftyping { display: flex; gap: 4px; align-items: center; padding: 8px 12px; }
.ftyping span { width: 6px; height: 6px; background: var(--t3); border-radius: 50%;
                animation: fbounce 1.2s infinite; display: inline-block; }
.ftyping span:nth-child(2) { animation-delay: .2s; }
.ftyping span:nth-child(3) { animation-delay: .4s; }
@keyframes fbounce {
  0%,80%,100% { transform: translateY(0); opacity: .3; }
  40%          { transform: translateY(-5px); opacity: 1; }
}

.fcp-input-row {
  padding: 10px 12px !important;
  border-top: 1.5px solid var(--b1) !important;
  background: var(--c1) !important;
}
/* Chat text input */
.fcp-text-inp label { display: none !important; }
.fcp-text-inp .bk-input {
  background: var(--c2) !important;
  border: 1.5px solid var(--b1) !important;
  border-radius: 20px !important;
  color: var(--t1) !important;
  padding: 8px 16px !important;
  font-size: .9rem !important;
  font-family: inherit !important;
}
.fcp-text-inp .bk-input:focus {
  border-color: var(--ac) !important;
  box-shadow: 0 0 0 3px rgba(20,83,45,.12) !important;
}
/* Chat send button */
.fcp-send-btn .bk-btn {
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%) !important;
  border: none !important;
  border-radius: 50% !important;
  width: 36px !important; height: 36px !important;
  padding: 0 !important; min-width: 0 !important;
  color: #fff !important; font-size: .9rem !important;
  display: flex !important; align-items: center !important; justify-content: center !important;
  box-shadow: 0 2px 8px rgba(22,163,74,.3) !important;
  transition: var(--tr) !important; cursor: pointer !important;
}
.fcp-send-btn .bk-btn:hover {
  background: linear-gradient(135deg, #16a34a 0%, #15803d 100%) !important;
  box-shadow: 0 4px 14px rgba(22,163,74,.4) !important;
  transform: scale(1.05) !important;
}

/* ── Page fade-in ───────────────────────────────────────────── */
@keyframes fpage { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: none; } }

/* ── Hide Bootstrap header & footer ─────────────────────────── */
.pn-header, .navbar, nav.navbar, #header, .bk-header { display: none !important; height: 0 !important; padding: 0 !important; margin: 0 !important; }
.pn-footer, .bk-footer, #footer { display: none !important; height: 0 !important; }

/* ── Home hero logo ─────────────────────────────────────────── */
.forge-logo-img { max-width: 175px; width: 100%; height: auto; display: block; }

/* ── Study Materials section header ─────────────────────────── */
.sm-section-hdr {
  display: flex; align-items: center; gap: 12px;
  margin: 4px 0 18px;
}
.sm-section-hdr-text {
  color: var(--t3); font-size: .75rem; font-weight: 700;
  text-transform: uppercase; letter-spacing: .1em; white-space: nowrap;
}
.sm-section-hdr-line { flex: 1; height: 1.5px; background: var(--b1); opacity: .35; }

/* ── Resource card grid ─────────────────────────────────────── */
.sm-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(265px, 1fr));
  gap: 16px;
  margin-bottom: 24px;
}
.res-card {
  background: var(--c1);
  border: 1.5px solid var(--b1);
  border-radius: var(--rl);
  overflow: hidden;
  display: flex; flex-direction: column;
  transition: border-color .17s ease, box-shadow .17s ease, transform .17s ease;
}
.res-card:hover {
  border-color: var(--b2);
  box-shadow: 0 6px 24px rgba(26,51,38,.13);
  transform: translateY(-2px);
}
/* YouTube iframe embed — 16:9 aspect ratio */
.res-video-embed {
  position: relative; width: 100%; padding-top: 56.25%;
  background: #000; overflow: hidden;
}
.res-video-embed iframe {
  position: absolute; inset: 0; width: 100%; height: 100%; border: none;
}
/* Icon area for non-video */
.res-icon-area {
  padding: 30px 0;
  display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, var(--c2) 0%, var(--c3) 100%);
  border-bottom: 1.5px solid var(--b1);
}
/* Card body */
.res-body { padding: 14px 16px 16px; display: flex; flex-direction: column; flex: 1; }
.res-badges { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 9px; }
.rbadge {
  font-size: .75rem; font-weight: 700;
  text-transform: uppercase; letter-spacing: .07em;
  padding: 2px 8px; border-radius: 4px;
  display: inline-block; line-height: 1.6;
}
.rbadge-yt  { background: rgba(220,38,38,.09);  color: #dc2626; border: 1px solid rgba(220,38,38,.25); }
.rbadge-vid { background: rgba(124,58,237,.09); color: #6d28d9; border: 1px solid rgba(124,58,237,.25); }
.rbadge-art { background: rgba(22,101,52,.09);  color: var(--ok); border: 1px solid rgba(22,101,52,.25); }
.rbadge-doc { background: rgba(37,99,235,.09);  color: #1d4ed8; border: 1px solid rgba(37,99,235,.25); }
.rbadge-crs { background: rgba(234,88,12,.09);  color: #c2410c; border: 1px solid rgba(234,88,12,.25); }
.rbadge-pdf { background: rgba(220,38,38,.09);  color: #b91c1c; border: 1px solid rgba(220,38,38,.25); }
.rbadge-ppt { background: rgba(234,88,12,.09);  color: #b45309; border: 1px solid rgba(234,88,12,.25); }
.rbadge-min { background: var(--c2); color: var(--t3); border: 1px solid var(--b1); }
.res-title { color: var(--t1); font-size: .9375rem; font-weight: 600; line-height: 1.4; margin-bottom: 6px; }
.res-desc  { color: var(--t2); font-size: .875rem; line-height: 1.55; flex: 1; margin-bottom: 12px; }
.res-link {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 7px 16px; border-radius: 50px;
  font-size: .875rem; font-weight: 600;
  text-decoration: none !important;
  transition: var(--tr); align-self: flex-start;
}
.res-link-p {
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
  color: #fff !important;
  border: none;
  box-shadow: 0 2px 10px rgba(22,163,74,.28);
}
.res-link-p:hover {
  background: linear-gradient(135deg, #16a34a 0%, #15803d 100%) !important;
  box-shadow: 0 4px 16px rgba(22,163,74,.38) !important;
  transform: translateY(-1px);
}
.res-link-s {
  background: var(--c1);
  color: var(--t2) !important;
  border: 1.5px solid var(--b1);
  box-shadow: 0 1px 4px rgba(0,0,0,.05);
}
.res-link-s:hover {
  background: var(--c2) !important;
  border-color: var(--ac) !important;
  box-shadow: 0 3px 10px rgba(22,163,74,.1) !important;
  transform: translateY(-1px);
}

/* ── Home hero ──────────────────────────────────────────────── */
.forge-hero {
  padding: 40px 0 32px;
  text-align: center;
  border-bottom: 1.5px solid var(--b1);
  margin-bottom: 28px;
}
.forge-hero-img { max-width: 220px; height: auto; margin: 0 auto 12px; display: block; }
.forge-hero-tag {
  color: var(--t3); font-size: .8125rem; letter-spacing: .14em;
  text-transform: uppercase; margin-top: 6px;
}

/* ── Dashboard welcome ──────────────────────────────────────── */
.dash-hdr { margin-bottom: 22px; }
.dash-hdr-name { font-size: 1.5rem; font-weight: 800; color: var(--t1); margin-bottom: 3px; letter-spacing: -.01em; }
.dash-hdr-goal { color: var(--t2); font-size: .9rem; }

/* ── KPI accent bar ─────────────────────────────────────────── */
.fkpi { position: relative; overflow: hidden; }
.fkpi::before {
  content: ''; position: absolute; top: 0; left: 0; right: 0;
  height: 3px;
  background: linear-gradient(90deg, var(--b2) 0%, var(--b3) 60%, transparent 100%);
}

/* ════════════════════════════════════════════════════════════
   REIMAGINED FORM ELEMENTS
   ════════════════════════════════════════════════════════════ */

/* ── Primary button — pill gradient ─────────────────────────── */
.fbtn-p .bk-btn {
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%) !important;
  border: none !important;
  border-radius: 50px !important;
  color: #fff !important;
  font-weight: 600 !important;
  font-size: .9375rem !important;
  font-family: inherit !important;
  padding: 10px 26px !important;
  box-shadow: 0 2px 14px rgba(22,163,74,.32), 0 1px 3px rgba(0,0,0,.06) !important;
  transition: all .18s ease !important;
  cursor: pointer !important;
  letter-spacing: .01em !important;
}
.fbtn-p .bk-btn:hover {
  background: linear-gradient(135deg, #16a34a 0%, #15803d 100%) !important;
  box-shadow: 0 6px 24px rgba(22,163,74,.38), 0 2px 8px rgba(0,0,0,.08) !important;
  transform: translateY(-1px) !important;
}
.fbtn-p .bk-btn:active { transform: translateY(0) !important; box-shadow: 0 2px 8px rgba(22,163,74,.25) !important; }

/* ── Secondary button — emerald ghost (override) ─────────────── */
.fbtn-g .bk-btn {
  background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%) !important;
  border: 1.5px solid #86efac !important;
  border-radius: 50px !important;
  color: #059669 !important;
  font-size: .9375rem !important;
  font-family: inherit !important;
  font-weight: 600 !important;
  padding: 10px 22px !important;
  box-shadow: 0 1px 6px rgba(22,163,74,.15) !important;
  transition: all .18s ease !important;
  cursor: pointer !important;
}
.fbtn-g .bk-btn:hover {
  background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%) !important;
  border-color: #4ade80 !important;
  box-shadow: 0 4px 16px rgba(22,163,74,.25) !important;
  transform: translateY(-1px) !important;
}
.fbtn-g .bk-btn:active { transform: translateY(0) !important; }

/* ── Text inputs ─────────────────────────────────────────────── */
.bk-input {
  background: #ffffff !important;
  border: 1.5px solid #d1d9d4 !important;
  border-radius: 9px !important;
  color: #111827 !important;
  font-family: inherit !important;
  font-size: .9375rem !important;
  padding: 9px 13px !important;
  transition: border-color .15s ease, box-shadow .15s ease !important;
  box-shadow: 0 1px 2px rgba(0,0,0,.04) inset !important;
}
.bk-input:focus {
  border-color: #16a34a !important;
  box-shadow: 0 0 0 3px rgba(22,163,74,.13) !important;
  outline: none !important;
}
.bk-input::placeholder { color: #9ca3af !important; font-style: italic !important; }

/* ── Select dropdown ─────────────────────────────────────────── */
select.bk-input {
  appearance: none !important;
  -webkit-appearance: none !important;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%235a8068' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E") !important;
  background-repeat: no-repeat !important;
  background-position: right 10px center !important;
  padding-right: 34px !important;
  cursor: pointer !important;
}

/* ── Form labels ─────────────────────────────────────────────── */
.bk label {
  color: #2d5a3a !important;
  font-size: .875rem !important;
  font-weight: 700 !important;
  letter-spacing: .04em !important;
  text-transform: uppercase !important;
  margin-bottom: 5px !important;
  display: block !important;
}

/* ── Slider (noUiSlider) ─────────────────────────────────────── */
.noUi-target {
  background: var(--c3) !important;
  border: 1.5px solid var(--b1) !important;
  border-radius: 10px !important;
  box-shadow: none !important;
  height: 6px !important;
}
.noUi-connect { background: var(--ac) !important; border-radius: 10px !important; }
.noUi-handle {
  width: 18px !important; height: 18px !important;
  background: #fff !important;
  border: 2px solid var(--ac) !important;
  border-radius: 50% !important;
  box-shadow: 0 2px 6px rgba(20,83,45,.3) !important;
  top: -7px !important; right: -9px !important;
  cursor: grab !important;
}
.noUi-handle::before, .noUi-handle::after { display: none !important; }
.noUi-handle:active { cursor: grabbing !important; }
.bk-slider-title { color: var(--t2) !important; font-weight: 700 !important; font-size: .875rem !important; text-transform: uppercase !important; letter-spacing: .04em !important; }
.bk-slider-value { color: var(--ac) !important; font-weight: 700 !important; }

/* ── Radio / Checkbox ────────────────────────────────────────── */
.bk-input-group input[type="radio"],
.bk-input-group input[type="checkbox"] {
  accent-color: var(--ac) !important;
  width: 15px !important; height: 15px !important;
  cursor: pointer !important;
}
.bk-input-group label {
  color: var(--t1) !important;
  font-weight: 500 !important;
  text-transform: none !important;
  letter-spacing: 0 !important;
  font-size: .9rem !important;
  cursor: pointer !important;
}

/* ── DatePicker ─────────────────────────────────────────────── */
.bk-input[type="date"] {
  color-scheme: light !important;
  cursor: pointer !important;
}

/* ════════════════════════════════════════════════════════════
   ONBOARDING V2
   ════════════════════════════════════════════════════════════ */

/* keep old status helpers for error messages */
.ob-status-ok  { color: var(--ok);  font-size: .9rem; font-weight: 500; padding: 10px 0; }
.ob-status-err { color: var(--err); font-size: .9rem; font-weight: 600; padding: 10px 0; }
.ob-status-inf { color: var(--t2);  font-size: .9rem; font-style: italic; padding: 10px 0; }

/* ── Hero ─────────────────────────────────────────────────── */
.ob2-hero {
  background: linear-gradient(135deg, #ffffff 0%, #f0fdf4 55%, #dcfce7 100%);
  border: 1.5px solid var(--b1);
  border-radius: 22px;
  padding: 48px 40px 38px;
  text-align: center;
  margin-bottom: 24px;
  position: relative;
  overflow: hidden;
  box-shadow: 0 4px 24px rgba(22,163,74,.08);
}
.ob2-hero::before {
  content: '';
  position: absolute; top: -80px; right: -80px;
  width: 240px; height: 240px;
  background: radial-gradient(circle, rgba(22,163,74,.1) 0%, transparent 70%);
  pointer-events: none;
}
.ob2-hero::after {
  content: '';
  position: absolute; bottom: -60px; left: -60px;
  width: 180px; height: 180px;
  background: radial-gradient(circle, rgba(74,222,128,.08) 0%, transparent 70%);
  pointer-events: none;
}
.ob2-hero-icon {
  width: 72px; height: 72px;
  background: #fff;
  border-radius: 20px;
  display: flex; align-items: center; justify-content: center;
  margin: 0 auto 20px;
  box-shadow: 0 4px 20px rgba(22,163,74,.18), 0 1px 4px rgba(0,0,0,.06);
  border: 1.5px solid #bbf7d0;
}
.ob2-hero-icon img { width: 48px; height: 48px; object-fit: contain; }
.ob2-hero-badge {
  display: inline-block;
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
  color: #fff;
  font-size: .75rem; font-weight: 700; letter-spacing: .12em;
  padding: 4px 16px; border-radius: 50px;
  margin-bottom: 16px;
  box-shadow: 0 2px 10px rgba(22,163,74,.32);
}
.ob2-hero-h1 {
  font-size: 1.875rem; font-weight: 800; color: var(--t1);
  letter-spacing: -.025em; margin: 0 0 10px; line-height: 1.15;
}
.ob2-hero-desc {
  color: var(--t2); font-size: .9375rem; line-height: 1.7;
  max-width: 480px; margin: 0 auto 28px;
}
/* Step indicators */
.ob2-steps {
  display: inline-flex; align-items: center; gap: 0;
  background: rgba(255,255,255,.7);
  border: 1.5px solid #bbf7d0;
  border-radius: 50px;
  padding: 6px 16px;
  box-shadow: 0 1px 6px rgba(22,163,74,.1);
}
.ob2-step {
  display: flex; align-items: center; gap: 7px;
  padding: 0 10px;
  font-size: .8125rem; font-weight: 600; color: var(--t2);
}
.ob2-step-num {
  width: 22px; height: 22px;
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
  color: #fff; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: .8125rem; font-weight: 800;
  box-shadow: 0 1px 6px rgba(22,163,74,.3);
  flex-shrink: 0;
}
.ob2-step-sep { color: #86efac; font-size: .9375rem; padding: 0 4px; }

/* ── Cards ────────────────────────────────────────────────── */
.ob2-card.bk {
  background: #ffffff !important;
  border: 1.5px solid var(--b1) !important;
  border-radius: 18px !important;
  padding: 28px 26px 24px !important;
  margin: 0 !important;
  box-shadow: 0 4px 20px rgba(0,0,0,.05), 0 1px 4px rgba(22,163,74,.06) !important;
  transition: box-shadow .2s ease, border-color .2s ease !important;
}
.ob2-card.bk:hover {
  box-shadow: 0 8px 32px rgba(22,163,74,.1), 0 2px 8px rgba(0,0,0,.06) !important;
  border-color: #bbf7d0 !important;
}
.ob2-card-hdr {
  display: flex; align-items: flex-start; gap: 14px;
  margin-bottom: 22px; padding-bottom: 18px;
  border-bottom: 1.5px solid var(--c3);
}
.ob2-card-num {
  width: 40px; height: 40px; flex-shrink: 0;
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
  color: #fff; border-radius: 12px;
  display: flex; align-items: center; justify-content: center;
  font-size: .8125rem; font-weight: 800; letter-spacing: .04em;
  box-shadow: 0 2px 10px rgba(22,163,74,.32);
}
.ob2-card-title { font-size: 1rem; font-weight: 700; color: var(--t1); margin-bottom: 3px; line-height: 1.2; }
.ob2-card-sub { font-size: .8125rem; color: var(--t3); line-height: 1.45; }

/* ── CTA row ──────────────────────────────────────────────── */
.ob2-cta-row {
  display: flex; align-items: center; gap: 20px;
  padding: 18px 0 10px;
  border-top: 1.5px solid var(--b1);
  margin-top: 4px; flex-wrap: wrap;
}
.ob2-cta-hint {
  color: var(--t3); font-size: .8125rem; line-height: 1.6;
  display: flex; align-items: flex-start; gap: 6px;
}
.ob2-cta-lock {
  width: 18px; height: 18px; flex-shrink: 0; margin-top: 1px;
  color: #86efac;
}

/* ════════════════════════════════════════════════════════════
   FORGE TABLE  (replaces dark Tabulator)
   ════════════════════════════════════════════════════════════ */
.ftbl-wrap {
  border: 1.5px solid var(--b1);
  border-radius: 16px;
  overflow: hidden;
  box-shadow: 0 2px 20px rgba(0,0,0,.05);
  background: #fff;
  margin-bottom: 4px;
}
.ftbl-scroller { overflow-x: auto; max-height: 540px; overflow-y: auto; }
.ftbl-scroller::-webkit-scrollbar { width: 5px; height: 5px; }
.ftbl-scroller::-webkit-scrollbar-thumb { background: var(--b1); border-radius: 3px; }
.ftbl {
  width: 100%; border-collapse: collapse;
  font-size: .9rem; font-family: inherit;
}
.ftbl thead tr {
  background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
  border-bottom: 2px solid #86efac;
  position: sticky; top: 0; z-index: 1;
}
.ftbl thead th {
  padding: 13px 16px; text-align: left;
  font-weight: 700; font-size: .75rem;
  text-transform: uppercase; letter-spacing: .09em;
  color: #059669; white-space: nowrap;
}
.ftbl thead th.num { text-align: right; }
.ftbl tbody tr { border-bottom: 1px solid var(--c3); transition: background .12s ease; }
.ftbl tbody tr:last-child { border-bottom: none; }
.ftbl tbody tr:hover { background: #f0fdf4; }
.ftbl tbody tr:nth-child(even) { background: #fafffe; }
.ftbl tbody tr:nth-child(even):hover { background: #f0fdf4; }
.ftbl tbody td { padding: 11px 16px; color: var(--t1); vertical-align: middle; line-height: 1.4; }
.ftbl td.num { text-align: right; font-variant-numeric: tabular-nums; color: var(--t2); }
.ftbl-mod {
  display: inline-block; background: var(--c2); border: 1px solid var(--b1);
  border-radius: 6px; padding: 3px 9px; font-size: .8125rem; color: var(--t2);
  font-weight: 500; white-space: nowrap;
}
.ftbl-badge {
  display: inline-flex; align-items: center; border-radius: 50px;
  padding: 3px 11px; font-size: .8125rem; font-weight: 600; white-space: nowrap;
}
.ftbl-done    { background: rgba(22,163,74,.1);   color: #059669; border: 1px solid rgba(22,163,74,.3); }
.ftbl-pending { background: rgba(107,114,128,.08); color: #6b7280; border: 1px solid rgba(107,114,128,.2); }
.ftbl-overdue { background: rgba(220,38,38,.08);  color: #dc2626; border: 1px solid rgba(220,38,38,.25); }
.ftbl-prio { display: inline-flex; align-items: center; gap: 7px; font-weight: 600; }
.ftbl-pbar { height: 4px; border-radius: 2px; flex-shrink: 0; }
.ftbl-footer {
  padding: 9px 16px; background: var(--c2); border-top: 1.5px solid var(--b1);
  font-size: .8125rem; color: var(--t3); font-weight: 500;
}

/* ════════════════════════════════════════════════════════════
   FLASHCARD DECK
   ════════════════════════════════════════════════════════════ */
.flash-counter {
  text-align: center; font-size: .875rem; color: var(--t3);
  font-weight: 600; margin-bottom: 10px; letter-spacing: .04em;
}
.flash-progress-bar {
  height: 4px; background: var(--b1); border-radius: 2px; margin-bottom: 16px; overflow: hidden;
}
.flash-progress-fill { height: 100%; background: var(--ac); border-radius: 2px; transition: width .3s ease; }
/* Static card faces — swapped server-side (no JS flip needed) */
.flash-face-static {
  border-radius: 16px; padding: 30px 28px; min-height: 180px;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  text-align: center; margin-bottom: 14px;
}
.flash-front-static {
  background: var(--c1); border: 1.5px solid var(--b1);
  box-shadow: 0 4px 18px rgba(0,0,0,.07);
}
.flash-back-static {
  background: linear-gradient(145deg, #0f4c2a 0%, #166534 60%, #15803d 100%);
  box-shadow: 0 6px 24px rgba(15,76,42,.28);
}
.flash-type-label {
  font-size: .6875rem; font-weight: 700; text-transform: uppercase; letter-spacing: .1em;
  margin-bottom: 12px;
}
.flash-question { font-size: 1.0625rem; font-weight: 600; color: var(--t1); line-height: 1.55; }
.flash-answer   { font-size: .9375rem; color: #fff; line-height: 1.6; }
.flash-hint     { font-size: .75rem; color: var(--t3); margin-top: 12px; }
.flash-sr-stats {
  display: flex; gap: 20px; justify-content: center;
  font-size: .875rem; font-weight: 600;
}

/* ════════════════════════════════════════════════════════════
   SCENARIO SIMULATOR
   ════════════════════════════════════════════════════════════ */
.scenario-wrap { max-width: 720px; }
.scenario-card {
  background: var(--c1); border: 1.5px solid var(--b1);
  border-radius: 16px; overflow: hidden; margin-bottom: 16px;
  box-shadow: 0 4px 18px rgba(0,0,0,.06);
}
.scenario-hdr {
  background: linear-gradient(135deg, #1e3a5f 0%, #1d4ed8 100%);
  padding: 18px 20px;
}
.scenario-tag {
  font-size: .6875rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: .12em; color: rgba(255,255,255,.55); margin-bottom: 6px;
}
.scenario-title { font-size: 1.0625rem; font-weight: 800; color: #fff; line-height: 1.3; }
.scenario-company { font-size: .875rem; color: rgba(255,255,255,.7); margin-top: 5px; }
.scenario-body { padding: 18px 20px; }
.scenario-section-lbl {
  font-size: .75rem; font-weight: 700; text-transform: uppercase; letter-spacing: .1em;
  color: var(--t3); margin-bottom: 6px;
}
.scenario-crisis { font-size: .9375rem; color: var(--t2); line-height: 1.65; margin-bottom: 16px; }
.scenario-challenge {
  background: rgba(234,88,12,.07); border-left: 3px solid #ea580c;
  border-radius: 0 10px 10px 0; padding: 13px 15px; margin-bottom: 16px;
}
.scenario-challenge-txt { font-size: .9375rem; color: var(--t1); font-weight: 600; line-height: 1.5; }
.scenario-hints { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 4px; }
.scenario-hint-chip {
  font-size: .8125rem; padding: 4px 12px; border-radius: 50px;
  background: var(--c2); color: var(--t3); border: 1px solid var(--b1);
}
.scenario-eval {
  border-radius: 12px; padding: 16px 18px; margin-top: 14px;
}
.scenario-eval-excellent { background: rgba(22,163,74,.08); border: 1.5px solid rgba(22,163,74,.25); }
.scenario-eval-good      { background: rgba(37,99,235,.07); border: 1.5px solid rgba(37,99,235,.2); }
.scenario-eval-partial   { background: rgba(234,88,12,.07); border: 1.5px solid rgba(234,88,12,.2); }
.scenario-eval-needs     { background: rgba(220,38,38,.07); border: 1.5px solid rgba(220,38,38,.2); }
.scenario-score { font-size: 2rem; font-weight: 900; line-height: 1; }
.scenario-follow-up {
  background: var(--c2); border: 1.5px solid var(--b1); border-radius: 10px;
  padding: 13px 15px; margin-top: 14px;
}
.scenario-follow-up-lbl {
  font-size: .75rem; font-weight: 700; text-transform: uppercase; letter-spacing: .1em;
  color: var(--ac); margin-bottom: 6px;
}

/* ════════════════════════════════════════════════════════════
   SOCRATIC MODE TOGGLE
   ════════════════════════════════════════════════════════════ */
.soc-mode-bar {
  display: flex; align-items: center; justify-content: space-between;
  padding: 8px 14px; background: var(--c2); border-bottom: 1.5px solid var(--b1);
  gap: 10px;
}
.soc-badge {
  display: inline-flex; align-items: center; gap: 5px;
  font-size: .75rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em;
  padding: 3px 10px; border-radius: 50px;
}
.soc-badge-ask      { background: rgba(22,163,74,.1);   color: #059669; border: 1px solid rgba(22,163,74,.3); }
.soc-badge-socratic { background: rgba(124,58,237,.1);  color: #7c3aed; border: 1px solid rgba(124,58,237,.3); }
.soc-mode-desc { font-size: .75rem; color: var(--t3); line-height: 1.4; }

/* ── Learner profile card ─────────────────────────────────── */
.lc {
  background: #ffffff !important;
  border: 1.5px solid var(--b1) !important;
  border-radius: 14px !important;
  padding: 14px 14px 12px !important;
  transition: box-shadow .17s ease, border-color .17s ease !important;
  overflow: hidden !important;
}
.lc:hover {
  box-shadow: 0 4px 18px rgba(26,51,38,.11) !important;
  border-color: var(--b2) !important;
}

/* ════════════════════════════════════════════════════════════
   FULL-SCREEN LAYOUT  (Bootstrap template)
   ════════════════════════════════════════════════════════════ */
*, *::before, *::after { box-sizing: border-box !important; }

html, body {
  height: 100vh !important;
  width: 100vw !important;
  overflow: hidden !important;
  margin: 0 !important;
  padding: 0 !important;
  background: var(--bg) !important;
}

/* Bootstrap root container — full screen, no gutter */
.container-fluid {
  height: 100vh !important;
  padding: 0 !important;
  margin: 0 !important;
  max-width: 100% !important;
  width: 100% !important;
  overflow: hidden !important;
}

/* Bootstrap row — horizontal flex, full height */
.container-fluid > .row {
  height: 100vh !important;
  margin: 0 !important;
  display: flex !important;
  flex-wrap: nowrap !important;
  align-items: stretch !important;
}

/* Sidebar column */
.pn-sidebar {
  height: 100vh !important;
  overflow-y: auto !important;
  overflow-x: hidden !important;
  padding: 14px 12px !important;
  flex-shrink: 0 !important;
  border-right: 1.5px solid var(--b1) !important;
  background: var(--bg) !important;
}
.pn-sidebar::-webkit-scrollbar { width: 4px; }
.pn-sidebar::-webkit-scrollbar-thumb { background: var(--b1); border-radius: 2px; }

/* Main content column — fills remaining width, scrolls internally */
.pn-main {
  flex: 1 1 0 !important;
  height: 100vh !important;
  overflow-y: auto !important;
  overflow-x: hidden !important;
  padding: 28px 36px !important;
  background: var(--bg) !important;
  max-width: 100% !important;
  width: 0 !important;        /* flex-basis 0 + flex-grow 1 = fill remaining */
}
.pn-main::-webkit-scrollbar { width: 5px; }
.pn-main::-webkit-scrollbar-thumb { background: var(--b1); border-radius: 3px; }

/* Panel Column inside main stretches to full width */
.pn-main .bk-Column,
.pn-main .bk-Row { width: 100% !important; max-width: 100% !important; }
"""

pn.config.raw_css.append(FORGE_CSS)

# ── Dashboard redesign CSS ───────────────────────────────────────────────────
pn.config.raw_css.append("""
/* ── Ring KPI card ── */
.fkpi-v2 {
  background: #fff;
  border: 1.5px solid var(--b1);
  border-radius: 14px;
  padding: 18px 20px;
  display: flex;
  align-items: center;
  gap: 14px;
  transition: border-color .17s ease, box-shadow .17s ease;
}
.fkpi-v2:hover { border-color: var(--b2); box-shadow: 0 4px 16px rgba(26,51,38,.1); }
.fkpi-ring-wrap { flex-shrink: 0; width: 44px; height: 44px; position: relative; }
.fkpi-ring-inner {
  position: absolute; inset: 0;
  display: flex; align-items: center; justify-content: center;
  font-variant-numeric: tabular-nums;
}
.fkpi-body {}
.fkpi-title {
  color: var(--t3); font-size: .68rem; font-weight: 700;
  text-transform: uppercase; letter-spacing: .10em; margin-bottom: 3px;
}
.fkpi-val {
  color: var(--t1); font-size: 1.55rem; font-weight: 800;
  letter-spacing: -.04em; line-height: 1; font-variant-numeric: tabular-nums;
}
.fkpi-sub { color: var(--t3); font-size: .75rem; margin-top: 2px; }

/* ── Dashboard header v2 ── */
.dash-hdr-v2 {
  margin-bottom: 22px;
  display: flex; align-items: flex-end; justify-content: space-between; flex-wrap: wrap; gap: 8px;
}
.dash-hdr-name-v2 {
  font-size: 1.45rem; font-weight: 800; color: var(--t1);
  margin-bottom: 4px; letter-spacing: -.03em; line-height: 1.15;
}
.dash-hdr-goal-v2 { font-size: .8rem; color: var(--t3); display: flex; align-items: center; gap: 8px; }
.dash-goal-badge {
  font-size: .68rem; font-weight: 700; letter-spacing: .05em; text-transform: uppercase;
  color: var(--ac); background: var(--acs); border: 1px solid #86efac;
  padding: 3px 9px; border-radius: 99px;
}
.dash-hdr-date { font-size: .8rem; color: var(--t3); font-weight: 500; white-space: nowrap; }

/* ── Today's session card v2 ── */
.sess-card {
  background: #fff; border: 1.5px solid var(--b1); border-radius: 16px;
  padding: 22px 24px 24px; margin-bottom: 12px;
}
.sess-eyebrow { display: flex; align-items: center; gap: 8px; margin-bottom: 16px; }
.sess-tag {
  display: inline-flex; align-items: center; gap: 5px;
  font-size: .68rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase;
  padding: 3px 10px; border-radius: 99px; border: 1px solid transparent;
}
.sess-tag-section { color: var(--t3); background: var(--c2); border-color: var(--b1); }
.sess-tag-due { color: #dc4a18; background: #fff7f4; border-color: #fecab5; }
.sess-tag-due-dot { width: 6px; height: 6px; border-radius: 50%; background: #dc4a18; display: inline-block; flex-shrink: 0; }
.sess-tag-new { color: var(--ok); background: var(--acs); border-color: #86efac; }
.sess-topic { font-size: 1.75rem; font-weight: 800; letter-spacing: -.03em; line-height: 1.1; color: var(--t1); margin-bottom: 10px; }
.sess-meta { display: flex; align-items: center; gap: 7px; margin-bottom: 20px; flex-wrap: wrap; }
.sess-chip {
  display: inline-flex; align-items: center; gap: 4px;
  font-size: .8rem; font-weight: 500; color: var(--t2);
  background: var(--c2); border: 1px solid var(--b1); border-radius: 6px; padding: 3px 9px;
}
.sess-sep { width: 3px; height: 3px; border-radius: 50%; background: var(--b2); display: inline-block; }
.sess-progress { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 20px; }
.sess-pb { background: var(--c2); border: 1px solid var(--b1); border-radius: 9px; padding: 11px 13px; }
.sess-pb-lbl { font-size: .63rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; color: var(--t3); margin-bottom: 7px; }
.sess-pb-track { height: 5px; background: var(--b1); border-radius: 3px; overflow: hidden; margin-bottom: 6px; }
.sess-pb-fill { height: 100%; border-radius: 3px; }
.sess-pb-val { font-size: .78rem; color: var(--t3); font-variant-numeric: tabular-nums; }
.sess-pb-val b { font-size: .875rem; font-weight: 700; color: var(--t1); }

/* ── Topic status card v2 ── */
.ts-weak-item {
  display: flex; align-items: flex-start; gap: 10px;
  background: #fff7f4; border: 1px solid #fecab5; border-radius: 9px;
  padding: 11px 13px; margin-bottom: 12px;
}
.ts-weak-dot {
  width: 8px; height: 8px; border-radius: 50%; background: #dc4a18;
  margin-top: 5px; flex-shrink: 0; box-shadow: 0 0 0 3px rgba(220,74,24,.15);
}
.ts-weak-strength { font-size: .63rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; color: #dc4a18; margin-bottom: 2px; }
.ts-weak-name { font-size: .875rem; font-weight: 600; color: var(--t1); line-height: 1.3; }
.ts-weak-hint { font-size: .75rem; color: var(--t3); margin-top: 2px; }
.ts-ch-header { font-size: .72rem; font-weight: 500; color: var(--t3); padding-bottom: 7px; border-bottom: 1px solid var(--b1); margin-top: 6px; margin-bottom: 4px; }
.ts-ch-row { display: flex; align-items: center; gap: 8px; padding: 6px 0; border-bottom: 1px solid var(--c3); }
.ts-ch-row:last-child { border-bottom: none; }
.ts-ch-num {
  width: 20px; height: 20px; border-radius: 5px; background: var(--c2); border: 1px solid var(--b1);
  font-size: .6rem; font-weight: 700; color: var(--t3); display: flex; align-items: center; justify-content: center;
  flex-shrink: 0; font-variant-numeric: tabular-nums;
}
.ts-ch-name { flex: 1; font-size: .8rem; color: var(--t2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
.ts-ch-badge { font-size: .63rem; font-weight: 600; padding: 2px 7px; border-radius: 99px; flex-shrink: 0; border: 1px solid transparent; }
.ts-ch-weak { color: #dc4a18; background: #fff7f4; border-color: #fecab5; }
.ts-ch-done { color: var(--ok); background: rgba(22,163,74,.08); border-color: rgba(22,163,74,.25); }
.ts-ch-pend { color: var(--t3); background: var(--c2); border-color: var(--b1); }

/* ── Coach insights v2 ── */
.coach-row-v2 { display: flex; align-items: flex-start; gap: 12px; }
.coach-av {
  width: 36px; height: 36px; border-radius: 50%;
  background: linear-gradient(135deg, #7C3AED, #2563EB);
  flex-shrink: 0; display: flex; align-items: center; justify-content: center;
}
.coach-byline-v2 { font-size: .75rem; font-weight: 600; color: var(--t3); margin-bottom: 3px; }
.coach-text-v2 { font-size: .85rem; color: var(--t2); line-height: 1.55; }
.coach-link-v2 { font-size: .8rem; font-weight: 600; color: var(--ac); display: inline-block; margin-top: 8px; }
""")

# ── Transition & launch animation CSS ────────────────────────────────────────
pn.config.raw_css.append("""

/* ── Page entry: fires on every view swap ── */
@keyframes forge-page-in {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: none; }
}
.forge-view-root {
  animation: forge-page-in 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
}

/* ── Transition overlay (full-screen, fixed) ── */
#forge-overlay {
  position: fixed; inset: 0; z-index: 99999;
  display: flex; align-items: center; justify-content: center;
  background: rgba(247, 250, 248, 0);
  backdrop-filter: blur(0px);
  pointer-events: none;
  transition: background 0.25s ease, backdrop-filter 0.25s ease;
}
#forge-overlay.forge-overlay-on {
  background: rgba(247, 250, 248, 0.82);
  backdrop-filter: blur(4px);
  pointer-events: all;
}
.forge-overlay-inner {
  display: flex; flex-direction: column; align-items: center;
  opacity: 0; transform: scale(0.9) translateY(8px);
  transition: opacity 0.22s ease, transform 0.22s ease;
}
#forge-overlay.forge-overlay-on .forge-overlay-inner {
  opacity: 1; transform: none;
}

/* ── Pulsing concentric rings ── */
@keyframes forge-ring-out {
  0%   { transform: scale(1); opacity: 0.55; }
  100% { transform: scale(1.7); opacity: 0; }
}
.forge-overlay-stage {
  position: relative; width: 80px; height: 80px; margin-bottom: 24px;
}
.forge-overlay-ring {
  position: absolute; border-radius: 50%;
  border: 1.5px solid rgba(22, 163, 74, 0.5);
  animation: forge-ring-out 2.2s ease-out infinite;
}
.forge-overlay-ring:nth-child(1) { inset: -10px; animation-delay: 0s;    }
.forge-overlay-ring:nth-child(2) { inset: -22px; animation-delay: 0.55s; }
.forge-overlay-ring:nth-child(3) { inset: -34px; animation-delay: 1.1s;  }
.forge-overlay-mark {
  position: absolute; inset: 0;
  background: linear-gradient(135deg, #22c55e 0%, #15803d 100%);
  border-radius: 22px;
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 12px 40px rgba(22, 163, 74, 0.38);
  z-index: 1;
}
.forge-overlay-label {
  font-size: 1.1rem; font-weight: 800; color: #111827;
  letter-spacing: -0.025em; margin-bottom: 6px; text-align: center;
}
.forge-overlay-sub {
  font-size: .875rem; color: #6b7280; text-align: center; margin-bottom: 22px;
}

/* ── Bouncing dots ── */
@keyframes forge-dot-up {
  0%,80%,100% { transform: translateY(0); opacity: 0.3; }
  40%          { transform: translateY(-8px); opacity: 1; }
}
.forge-dots { display: flex; gap: 7px; align-items: center; }
.forge-dots span {
  width: 8px; height: 8px; border-radius: 50%; background: #16a34a;
  animation: forge-dot-up 1.4s ease-in-out infinite; display: inline-block;
}
.forge-dots span:nth-child(2) { animation-delay: 0.18s; }
.forge-dots span:nth-child(3) { animation-delay: 0.36s; }
.forge-dots span:nth-child(4) { animation-delay: 0.54s; }

/* ── Launch screen (rendered inside main content while AI works) ── */
@keyframes forge-launch-in {
  from { opacity: 0; transform: translateY(14px) scale(0.98); }
  to   { opacity: 1; transform: none; }
}
.forge-launch {
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  min-height: 420px; padding: 56px 32px 48px;
  animation: forge-launch-in 0.4s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.forge-launch-stage { position: relative; width: 80px; height: 80px; margin-bottom: 32px; }
.forge-launch-ring {
  position: absolute; border-radius: 50%;
  border: 1.5px solid rgba(22, 163, 74, 0.4);
  animation: forge-ring-out 2.2s ease-out infinite;
}
.forge-launch-ring:nth-child(1) { inset: -10px; animation-delay: 0s;    }
.forge-launch-ring:nth-child(2) { inset: -22px; animation-delay: 0.55s; }
.forge-launch-ring:nth-child(3) { inset: -34px; animation-delay: 1.1s;  }
.forge-launch-icon {
  position: absolute; inset: 0;
  background: linear-gradient(135deg, #22c55e 0%, #15803d 100%);
  border-radius: 22px;
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 12px 40px rgba(22, 163, 74, 0.35);
  z-index: 1;
}
.forge-launch-title {
  font-size: 1.3rem; font-weight: 800; color: #0f1723;
  letter-spacing: -0.03em; margin-bottom: 8px; text-align: center; line-height: 1.2;
}
.forge-launch-sub {
  font-size: .9rem; color: #6b7280; text-align: center;
  max-width: 340px; line-height: 1.65; margin-bottom: 28px;
}

/* ── Build-plan step reveal ── */
@keyframes forge-step-in {
  from { opacity: 0; transform: translateX(-10px); }
  to   { opacity: 1; transform: none; }
}
.forge-launch-steps {
  display: flex; flex-direction: column; gap: 11px;
  width: 100%; max-width: 300px; margin-bottom: 28px;
}
.forge-launch-step {
  display: flex; align-items: center; gap: 11px;
  font-size: .875rem; color: #6b7280; opacity: 0;
  animation: forge-step-in 0.45s cubic-bezier(0.22, 1, 0.36, 1) forwards;
}
.forge-launch-step:nth-child(1) { animation-delay: 0.2s;  }
.forge-launch-step:nth-child(2) { animation-delay: 1.4s;  }
.forge-launch-step:nth-child(3) { animation-delay: 3.2s;  }
.forge-launch-step:nth-child(4) { animation-delay: 6.0s;  }
.forge-launch-step:nth-child(5) { animation-delay: 9.5s;  }
.forge-step-dot {
  width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; background: #16a34a;
}

/* ── Button ripple ── */
@keyframes forge-ripple {
  from { transform: scale(0); opacity: 0.5; }
  to   { transform: scale(3); opacity: 0; }
}
.bk-btn { position: relative !important; overflow: hidden !important; }
.forge-ripple-el {
  position: absolute; border-radius: 50%;
  width: 40px; height: 40px; margin: -20px;
  background: rgba(255, 255, 255, 0.45);
  pointer-events: none;
  animation: forge-ripple 0.55s ease-out forwards;
}
""")

# ── Per-component button stylesheets (Panel 1.3 approach) ───────────────────
# css_classes alone don't reach the <button> element; stylesheets are injected
# directly into each widget's scope and reliably override defaults.

_SS_PRIMARY = ["""
.bk-btn {
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
  border: none;
  border-radius: 50px;
  color: #fff;
  font-weight: 600;
  font-size: .9375rem;
  font-family: inherit;
  padding: 10px 26px;
  box-shadow: 0 2px 14px rgba(22,163,74,.32);
  transition: all .18s ease;
  cursor: pointer;
  letter-spacing: .01em;
}
.bk-btn:hover {
  background: linear-gradient(135deg, #16a34a 0%, #15803d 100%);
  box-shadow: 0 6px 24px rgba(22,163,74,.38);
  transform: translateY(-1px);
}
.bk-btn:active { transform: translateY(0); }
"""]

_SS_SECONDARY = ["""
.bk-btn {
  background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
  border: 1.5px solid #86efac;
  border-radius: 50px;
  color: #059669;
  font-weight: 600;
  font-size: .9375rem;
  font-family: inherit;
  padding: 10px 22px;
  box-shadow: 0 1px 6px rgba(22,163,74,.15);
  transition: all .18s ease;
  cursor: pointer;
}
.bk-btn:hover {
  background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%);
  border-color: #4ade80;
  box-shadow: 0 4px 16px rgba(22,163,74,.25);
  transform: translateY(-1px);
}
.bk-btn:active { transform: translateY(0); }
"""]

_SS_NAV = ["""
.bk-btn {
  background: transparent;
  border: none;
  border-radius: 10px;
  color: #374151;
  text-align: left;
  padding: 9px 14px;
  font-size: .875rem;
  font-family: inherit;
  font-weight: 500;
  transition: all .18s ease;
  cursor: pointer;
  width: 100%;
  display: block;
}
.bk-btn:hover { background: #f0f7f3; color: #111827; }
"""]

_SS_NAV_ON = ["""
.bk-btn {
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
  border: none;
  border-radius: 10px;
  color: #fff;
  text-align: left;
  padding: 9px 14px;
  font-size: .875rem;
  font-family: inherit;
  font-weight: 600;
  box-shadow: 0 2px 10px rgba(22,163,74,.28);
  transition: all .18s ease;
  cursor: pointer;
  width: 100%;
  display: block;
}
.bk-btn:hover { filter: brightness(1.08); }
"""]

_SS_SEND = ["""
.bk-btn {
  background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
  border: none;
  border-radius: 50%;
  width: 36px;
  height: 36px;
  padding: 0;
  min-width: 0;
  color: #fff;
  font-size: .9rem;
  box-shadow: 0 2px 8px rgba(22,163,74,.3);
  transition: all .18s ease;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
}
.bk-btn:hover {
  background: linear-gradient(135deg, #16a34a 0%, #15803d 100%);
  box-shadow: 0 4px 14px rgba(22,163,74,.4);
  transform: scale(1.05);
}
"""]

# Anvil logo — base64-embedded so no external request needed
_ANVIL_ICON = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAOEAAADhCAMAAAAJbSJIAAAAhFBMVEX///8AAADb29ulpaVhYWHe3t7W1tb29vb5+fmnp6d9fX3z8/PT09NkZGQkJCSCgoLMzMzGxsbm5uYXFxczMzOTk5NcXFxPT0/k5OSxsbE7Ozt4eHjt7e29vb2tra2Ojo5qampEREQtLS2cnJwODg5HR0caGhpTU1M4ODghISFvb2+RkZH1kHbKAAAGLElEQVR4nO2caXeyOhRGBURAnOuACs7Wtvf//78rITgCZsT4rmd/6mohZDeH5CQEGg0AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADAlcSpm6Rewb5VP/1aDd8gaFkwhCG34arG663eYujUeD2HwXAybaqja6DhRP1tYZjh9J83/PA2DF4bNjZZtbqSN2DPWnTpD0+Gvk2J6C88WxHumsGQKsqmPt18kOg+G17jZJT94k9t0DBULqUtZ9jMxZrPhvNLXcJH5XoMz5VKkWvFKkNFxMP95lfMkCquZS6v19AbTI5fEm3YaJykFTUaRk71kMY2QZyRYyfi1dBl6O57T0q76aY9WSXDQefcm0avyyD4meJeuCZaDL359k7te9tfDWNPrDB/K6eowTC6WzDYrZPIlyvwhxQUCJ6t3LB1c/Pt2kPBhrvDW5DSBGd3ig3dq99u4iookBDuSIlzoZOVGnrLi1+/JV3abcG/4ooqDYNcbyH2364g7gkrqjMczajfcSBXUCHxl6iiMsM8iR3r8DsTfgl2N8s8tZA0pHfgQXl8XqCByl/LvMOTMgyPmeBScuSrhAaq/NAvfm1rKFwCE2HWo4qm4RKGUeZ3UjG6VxKPyYUEp8TihqMvqX8tD2GmuBE6WdjQ+5bJqXjJ0vAZR7hMLNq7Cxtm16zraaCfpYXjmPmMqex42K5VsHFZZLRZj5cd8ROpmY0Q2f+UOb2Z5rWbClXTk+ncRNnT5J7t6MjxHn7ggqygHgVOlCILHGsW6r9Ui1xppP9CD9g0xdB/+8/EMkV54i2NVJ1p4plBepGd3muUQVP9XUfrVaY1JKOl5NO1JfvQyE1M5vP6yn/BaEEdxddSX7Gveax/Yk0Ve7pmpWRSqPlWr8YdU0cr0DFyxG8Y7J9wckVrqb7Pmb+zn7kQXh/b/i4Ttb0OWbxXWqIY0ca6obl2kkGr6Mk6fxwv3tqT3uIuLRa2Dl8T+9/s2a92QmfHJMm1EDFKz3hHxlZCNJm98kvh6I/c9Pi3dzR3hMP9dFz+VD2DfQAnSSnzTLs+vJFbtIWnNc8fazK3ChmJ6p84yUAHT9anfv+djz1oXyJVy4isC7LOhtJG72mtjwbiA0f/mBqO9dZHAzaJU7bQW36kYTYfYVt0+1BDPzVkS8U+1DBLp5n2K31kT3OmkxoyTZnJVkyNayS6CA+s+SlZllW6p6Qm0i1WTZYDSV6qbxFIH2mCvmU50E9T3Knu6miA2TBbLdVcGx2kM8kN05Fz5k7JKMjdxbYjN0wPnWmuj3rIeMi4rWnDOWc2AtKErON4hz0BMgZvx56XNuii90cNGP6CpwlpI7LGtAm4ZHrIk6f0P0rRp+/88GxY8Mfcp7yNcJ9tbeK8rUbZSUezVhXvCW27lUyO+Woi7wjeyk9sB4OWkStvlxoSevy3lH370pZBS+A594JrkcedXvOmhDrfeGeic+vXF53ODk7GtuK1BXfLROZxdbS/vIRnlCIVHLqugsUIL3J7pgUqDVF1CxHe2KxWbEkIRk5hTIdGKVLB4smP82JYPJXMC+n7SUYEamWItl8tEyZlU19zArUyRPuvn8+vLKtb+AdTArUyRNss+4Acy/or/IMZgVrZgkyCVYomtOK3XIhmTMoOpIH61jRcNkQz1mXL/x4Z+t+6iaE8ijgESXMXK9rmGj6HqB+2knkQOEGwSgaPr9T/lUyYzTV8aMFW8HeZGVN+uvvbKWS3uBxjDW8Fw2RjlXEKLr1Is3CRxlTD+TVEO6++tXPK906dijbgmGro5JnY8DE2i+hlbRceCnZRmWtInoza2xuPaXs+bMVkIhHbg2TdvfliySFtR/+rYLnUbMP1xWAWuAVzpHj+d7j4x59nGOeb38er8tmFP7wsPg0an2W4sfPGefXMLM63Mjq9jzLcZctJPyzPBOObdnzEDMPnYSz/cAfrN5mSUkPXCMP1405ad11W4TLoZ2NWTyUlRhiWwVMx+gkn+YKUU1EvvqU3+i7+Jxnyzszt8qKUfUNJhHlZrYpXl6rYlxW11FBvDkYlX90UKCoq+X6n8joDAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAefwPIT5E1PusYDAAAAAASUVORK5CYII="


# ════════════════════════════════════════════════════════════════════════════
# UI helpers
# ════════════════════════════════════════════════════════════════════════════

# Inline-style shorthands so HTML is consistent with the design tokens
_T1  = "color:#111827"
_T2  = "color:#374151"
_T3  = "color:#6b7280"
_ACV = "color:#16a34a"


def _kpi(title: str, value: str, sub: str = "",
         ring_pct: int = 0, ring_color: str = "#2563EB",
         ring_inner: str = "") -> pn.pane.HTML:
    circ   = 113.1
    offset = round(circ * (1 - min(ring_pct, 100) / 100), 1)
    inner  = ring_inner or value
    ring = (
        f'<div class="fkpi-ring-wrap">'
        f'<svg viewBox="0 0 44 44" width="44" height="44" style="transform:rotate(-90deg);display:block">'
        f'<circle cx="22" cy="22" r="18" fill="none" stroke="#E2E8F0" stroke-width="3.5"/>'
        f'<circle cx="22" cy="22" r="18" fill="none" stroke="{ring_color}" stroke-width="3.5"'
        f' stroke-linecap="round" stroke-dasharray="{circ}" stroke-dashoffset="{offset}"/>'
        f'</svg>'
        f'<div class="fkpi-ring-inner" style="color:{ring_color};font-size:9px;font-weight:800;line-height:1">'
        f'{inner}</div>'
        f'</div>'
    )
    return pn.pane.HTML(
        f'<div class="fkpi-v2">'
        f'{ring}'
        f'<div class="fkpi-body">'
        f'<div class="fkpi-title">{title}</div>'
        f'<div class="fkpi-val">{value}</div>'
        + (f'<div class="fkpi-sub">{sub}</div>' if sub else "")
        + '</div></div>',
        sizing_mode="stretch_width",
    )


def _card(title: str, body: str) -> pn.pane.HTML:
    return pn.pane.HTML(
        f'<div class="fc"><div class="fc-title">{title}</div>{body}</div>',
        sizing_mode="stretch_width",
    )


def _render_html_table(rows: list) -> str:
    """Render a list of dicts as an elegant HTML table using the Forge design system."""
    if not rows:
        return '<div class="fc-p" style="padding:16px">No data yet.</div>'

    import datetime
    today = datetime.date.today().isoformat()

    label_map = {
        "topic": "Topic", "next_review": "Next Review",
        "interval_days": "Interval", "ease_factor": "Ease",
        "repetitions": "Reps", "avg_quality": "Quality",
    }
    num_cols = {"Est. Hours", "Priority", "Confidence",
                "ease_factor", "repetitions", "avg_quality", "interval_days"}

    headers = list(rows[0].keys())

    def _th(col):
        label = label_map.get(col, col)
        cls = ' class="num"' if col in num_cols else ''
        return f'<th{cls}>{label}</th>'

    def _td(col, val):
        if col == "Status":
            cls = "ftbl-done" if val == "Done" else "ftbl-pending"
            icon = "✓" if val == "Done" else "·"
            return f'<td><span class="ftbl-badge {cls}">{icon} {val}</span></td>'
        if col == "Module":
            return f'<td><span class="ftbl-mod">{val}</span></td>'
        if col == "Priority":
            try:
                p = int(val)
            except (ValueError, TypeError):
                p = 5
            pct = min(100, p * 10)
            color = "#22c55e" if p >= 8 else "#f59e0b" if p >= 5 else "#d1d5db"
            return (f'<td class="num"><span class="ftbl-prio">'
                    f'<span class="ftbl-pbar" style="width:{pct//4}px;background:{color}"></span>'
                    f'{val}</span></td>')
        if col == "Confidence":
            return f'<td class="num">{val}</td>'
        if col == "Est. Hours":
            return f'<td class="num">{val}h</td>'
        if col == "next_review":
            overdue = str(val) < today
            cls = "ftbl-overdue" if overdue else "ftbl-done"
            lbl = f"Overdue · {val}" if overdue else str(val)
            return f'<td><span class="ftbl-badge {cls}">{lbl}</span></td>'
        if col == "interval_days":
            return f'<td class="num">{val}d</td>'
        if col == "avg_quality":
            filled = round(float(val) if val else 0)
            dots = "●" * filled + "○" * (5 - filled)
            return f'<td class="num" style="color:#059669;letter-spacing:2px">{dots}</td>'
        if col in num_cols:
            return f'<td class="num">{val}</td>'
        return f'<td>{val}</td>'

    hdr = "".join(_th(c) for c in headers)
    body = "".join(
        "<tr>" + "".join(_td(c, r[c]) for c in headers) + "</tr>"
        for r in rows
    )
    n = len(rows)
    footer = f'{n} row{"s" if n != 1 else ""}'

    return (
        f'<div class="ftbl-wrap">'
        f'<div class="ftbl-scroller">'
        f'<table class="ftbl"><thead><tr>{hdr}</tr></thead>'
        f'<tbody>{body}</tbody></table>'
        f'</div>'
        f'<div class="ftbl-footer">{footer}</div>'
        f'</div>'
    )


def _progress_bar(pct: int) -> pn.pane.HTML:
    return pn.pane.HTML(
        f'<div class="fprog-track"><div class="fprog-fill" style="width:{pct}%"></div></div>',
        sizing_mode="stretch_width",
    )


def _loading_spinner(msg: str = "Working...") -> pn.pane.HTML:
    return pn.pane.HTML(
        f'<div class="fspinner"><div class="fspin-ring"></div><span>{msg}</span></div>',
        sizing_mode="stretch_width",
    )


def _extract_youtube_id(url: str):
    for pattern in [
        r'youtube\.com/watch\?v=([a-zA-Z0-9_-]{11})',
        r'youtu\.be/([a-zA-Z0-9_-]{11})',
        r'youtube\.com/embed/([a-zA-Z0-9_-]{11})',
    ]:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    return None


def _render_resource_card(r: dict) -> str:
    title    = r.get("title", "Resource")
    desc     = r.get("description", "")
    url      = r.get("url", "#")
    rtype    = r.get("type", "article")
    est_time = r.get("estimated_time", 10)

    yt_id = _extract_youtube_id(url)

    if yt_id:
        # Embed directly — no external link needed
        media_html = (
            f'<div class="res-video-embed">'
            f'<iframe src="https://www.youtube.com/embed/{yt_id}" '
            f'frameborder="0" '
            f'allow="accelerometer; autoplay; clipboard-write; encrypted-media; '
            f'gyroscope; picture-in-picture" allowfullscreen>'
            f'</iframe></div>'
        )
        type_badge = '<span class="rbadge rbadge-yt">YouTube</span>'
        link_html  = ""
    else:
        _icon_svg = {
            "article": (
                '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="var(--b2)" '
                'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
                '<polyline points="14 2 14 8 20 8"/>'
                '<line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>'
                '</svg>'
            ),
            "documentation": (
                '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="var(--b2)" '
                'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>'
                '<path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>'
                '</svg>'
            ),
            "course": (
                '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="var(--b2)" '
                'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M22 10v6M2 10l10-5 10 5-10 5z"/>'
                '<path d="M6 12v5c3 3 9 3 12 0v-5"/>'
                '</svg>'
            ),
            "video": (
                '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="var(--b2)" '
                'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
                '<polygon points="23 7 16 12 23 17 23 7"/>'
                '<rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>'
                '</svg>'
            ),
            "pdf": (
                '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#dc2626" '
                'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
                '<polyline points="14 2 14 8 20 8"/>'
                '<text x="6" y="19" font-size="5" fill="#dc2626" stroke="none" font-weight="bold">PDF</text>'
                '</svg>'
            ),
            "slides": (
                '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#b45309" '
                'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
                '<rect x="2" y="3" width="20" height="14" rx="2"/>'
                '<line x1="8" y1="21" x2="16" y2="21"/>'
                '<line x1="12" y1="17" x2="12" y2="21"/>'
                '</svg>'
            ),
        }
        icon = _icon_svg.get(rtype, _icon_svg["article"])
        media_html = f'<div class="res-icon-area">{icon}</div>'
        _badge_map = {
            "article": "rbadge-art", "documentation": "rbadge-doc",
            "course": "rbadge-crs",  "video": "rbadge-vid",
            "pdf": "rbadge-pdf",     "slides": "rbadge-ppt",
        }
        _label_map = {
            "article": "Article", "documentation": "Docs",
            "course": "Course",   "video": "Video",
            "pdf": "PDF",         "slides": "Slides",
        }
        _link_map = {
            "pdf": "Download PDF &darr;",
            "slides": "View Slides &rarr;",
        }
        bc        = _badge_map.get(rtype, "rbadge-art")
        lbl       = _label_map.get(rtype, "Resource")
        link_txt  = _link_map.get(rtype, "Open Resource &rarr;")
        link_cls  = "res-link res-link-p" if rtype in ("pdf", "slides") else "res-link res-link-s"
        type_badge = f'<span class="rbadge {bc}">{lbl}</span>'
        link_html  = f'<a href="{url}" target="_blank" class="{link_cls}">{link_txt}</a>'

    return (
        f'<div class="res-card">'
        f'{media_html}'
        f'<div class="res-body">'
        f'<div class="res-badges">'
        f'{type_badge}'
        f'<span class="rbadge rbadge-min">{est_time} min</span>'
        f'</div>'
        f'<div class="res-title">{title}</div>'
        f'<div class="res-desc">{desc}</div>'
        f'{link_html}'
        f'</div></div>'
    )


# ── Transition overlay JS ─────────────────────────────────────────────────────
# Injected once when the sidebar first renders. The guard `_forgeReady` prevents
# re-execution on every sidebar reactive update.
_TRANSITION_JS = pn.pane.HTML("""
<script>
(function() {
  if (window._forgeReady) return;
  window._forgeReady = true;

  /* ── Build overlay DOM ── */
  var ov = document.createElement('div');
  ov.id = 'forge-overlay';
  ov.innerHTML =
    '<div class="forge-overlay-inner">' +
      '<div class="forge-overlay-stage">' +
        '<div class="forge-overlay-ring"></div>' +
        '<div class="forge-overlay-ring"></div>' +
        '<div class="forge-overlay-ring"></div>' +
        '<div class="forge-overlay-mark">' +
          '<svg width="36" height="36" viewBox="0 0 36 36" fill="none">' +
            '<polygon points="18,3.5 32.5,11.5 32.5,24.5 18,32.5 3.5,24.5 3.5,11.5" ' +
              'stroke="white" stroke-width="2.5" fill="none" stroke-linejoin="round"/>' +
            '<circle cx="18" cy="18" r="5" fill="white"/>' +
          '</svg>' +
        '</div>' +
      '</div>' +
      '<div class="forge-overlay-label">Launching</div>' +
      '<div class="forge-overlay-sub">Setting up your experience&hellip;</div>' +
      '<div class="forge-dots">' +
        '<span></span><span></span><span></span><span></span>' +
      '</div>' +
    '</div>';
  document.body.appendChild(ov);

  var _shownAt = 0;
  var _minShow = 420; /* ms */

  function showOverlay(label, sub) {
    ov.querySelector('.forge-overlay-label').textContent = label || 'Launching';
    ov.querySelector('.forge-overlay-sub').textContent   = sub   || 'Setting up your experience…';
    ov.classList.add('forge-overlay-on');
    _shownAt = Date.now();
  }
  function hideOverlay() {
    var wait = Math.max(0, _minShow - (Date.now() - _shownAt));
    setTimeout(function() { ov.classList.remove('forge-overlay-on'); }, wait);
  }

  /* Expose for pn.state.execute() calls */
  window.forgeShowOverlay = showOverlay;
  window.forgeHideOverlay = hideOverlay;

  /* ── Ripple effect on every .bk-btn click ── */
  document.addEventListener('click', function(e) {
    var btn = e.target.closest('.bk-btn');
    if (!btn) return;

    /* Ripple */
    var r = document.createElement('span');
    r.className = 'forge-ripple-el';
    var rect = btn.getBoundingClientRect();
    r.style.left = (e.clientX - rect.left)  + 'px';
    r.style.top  = (e.clientY - rect.top) + 'px';
    btn.appendChild(r);
    setTimeout(function() { if (r.parentNode) r.parentNode.removeChild(r); }, 600);

    /* Overlay for heavy navigation buttons */
    var txt = btn.textContent.trim();
    if (txt.indexOf('Start Session') !== -1) {
      showOverlay('Starting Session', 'Your AI coach is preparing a personalised experience…');
    } else if (txt.indexOf('Build My Learning') !== -1) {
      showOverlay('Building Your Plan', 'Generating a personalised curriculum — this takes about 15 seconds…');
    } else if (txt.indexOf('Flashcard') !== -1) {
      showOverlay('Generating Flashcards', 'Creating spaced-repetition cards for this topic…');
    } else if (txt.indexOf('Scenario') !== -1) {
      showOverlay('Loading Scenario', 'Building a real-world challenge for you to solve…');
    }
  }, true);

  /* ── Hide overlay when main content DOM changes ── */
  function watchMain() {
    var main = document.querySelector('.pn-main');
    if (!main) { setTimeout(watchMain, 300); return; }
    var obs = new MutationObserver(function() { hideOverlay(); });
    obs.observe(main, { childList: true, subtree: false });
  }
  watchMain();
})();
</script>
""", width=0, height=0, margin=0)


def _launch_anim(
    title: str = "Preparing your session…",
    sub:   str = "Your AI coach is customising a personalised experience.",
    steps: list | None = None,
) -> pn.pane.HTML:
    """Full-page launch animation shown while the AI is working."""
    step_html = ""
    if steps:
        rows = "".join(
            f'<div class="forge-launch-step">'
            f'<div class="forge-step-dot"></div>'
            f'<span>{s}</span>'
            f'</div>'
            for s in steps
        )
        step_html = f'<div class="forge-launch-steps">{rows}</div>'

    icon_svg = (
        '<svg width="42" height="42" viewBox="0 0 42 42" fill="none">'
        '<polygon points="21,4 38,13.5 38,28.5 21,38 4,28.5 4,13.5" '
        'stroke="white" stroke-width="2.5" fill="none" stroke-linejoin="round"/>'
        '<circle cx="21" cy="21" r="6" fill="white"/>'
        '</svg>'
    )
    return pn.pane.HTML(
        f'<div class="forge-launch">'
        f'<div class="forge-launch-stage">'
        f'<div class="forge-launch-ring"></div>'
        f'<div class="forge-launch-ring"></div>'
        f'<div class="forge-launch-ring"></div>'
        f'<div class="forge-launch-icon">{icon_svg}</div>'
        f'</div>'
        f'<div class="forge-launch-title">{title}</div>'
        f'<div class="forge-launch-sub">{sub}</div>'
        f'{step_html}'
        f'<div class="forge-dots">'
        f'<span></span><span></span><span></span><span></span>'
        f'</div>'
        f'</div>',
        sizing_mode="stretch_width",
    )


def _back_btn(target: str, label: str = "Back") -> pn.widgets.Button:
    b = pn.widgets.Button(name=f"<- {label}", stylesheets=_SS_SECONDARY, width=130)
    b.on_click(lambda e: _set_view(target))
    return b


# ════════════════════════════════════════════════════════════════════════════
# Floating chat (always in DOM, position: fixed)
# ════════════════════════════════════════════════════════════════════════════

class _FloatChat(param.Parameterized):
    history       = param.List(default=[])
    is_loading    = param.Boolean(default=False)
    socratic_mode = param.Boolean(default=False)

    def __init__(self, **params):
        super().__init__(**params)
        self._input = pn.widgets.TextInput(
            placeholder="Ask your coach...",
            name="",
            css_classes=["fcp-text-inp"],
            sizing_mode="stretch_width",
        )
        self._send = pn.widgets.Button(
            name="→",
            stylesheets=_SS_SEND,
            width=36, height=36,
        )
        self._msgs_pane = pn.pane.HTML(self._render(), sizing_mode="stretch_width")
        self._send.on_click(self._on_send)
        self.param.watch(lambda *_: setattr(self._msgs_pane, "object", self._render()),
                         ["history", "is_loading"])

    def _render(self) -> str:
        if not self.history:
            return '<div class="fcp-msgs"><div class="fcp-empty">Ask your AI coach anything about your learning journey.</div></div>'
        bubbles = []
        for m in self.history:
            role    = m.get("role", "assistant")
            content = m.get("content", "").replace("\n", "<br>")
            cls     = "fcp-user" if role == "user" else "fcp-ai"
            bubbles.append(
                f'<div class="fcp-msg {cls}">'
                f'<div class="fcp-bub">{content}</div>'
                f'</div>'
            )
        if self.is_loading:
            bubbles.append(
                '<div class="fcp-msg fcp-ai">'
                '<div class="fcp-bub">'
                '<div class="ftyping"><span></span><span></span><span></span></div>'
                '</div></div>'
            )
        scroll = (
            "<script>(function(){"
            "var c=document.querySelector('.fcp-msgs');"
            "if(c)setTimeout(function(){c.scrollTop=c.scrollHeight;},60);"
            "})()</script>"
        )
        return f'<div class="fcp-msgs">{"".join(bubbles)}</div>{scroll}'

    def _on_send(self, event=None):
        msg     = (self._input.value or "").strip()
        profile = STATE.learner
        if not msg or self.is_loading or not profile:
            return
        self._input.value = ""
        self.history = self.history + [{"role": "user", "content": msg}]
        self.is_loading = True
        full_history = list(self.history)

        if self.socratic_mode:
            topic = (STATE.session_ctx or {}).get("topic") or profile.goal

            def _fetch():
                return socratic_chat(profile, topic, full_history)
        else:
            history_before = full_history[:-1]

            def _fetch():
                return chat_with_coach(profile, msg, history_before)

        def _done(result):
            self.is_loading = False
            reply = f"Error: {result}" if isinstance(result, Exception) else str(result)
            self.history = self.history + [{"role": "assistant", "content": reply}]
            STATE.chat_history = list(self.history)

        _run_bg(_fetch, on_done=_done)

    def _activate_socratic(self):
        """Send first Socratic question when mode is turned on."""
        profile = STATE.learner
        if not profile or self.is_loading:
            return
        topic = (STATE.session_ctx or {}).get("topic") or profile.goal
        self.is_loading = True
        history = list(self.history)

        def _fetch():
            return socratic_chat(profile, topic, history)

        def _done(result):
            self.is_loading = False
            reply = str(result) if not isinstance(result, Exception) else "Error starting Socratic session."
            self.history = self.history + [{"role": "assistant", "content": reply}]

        _run_bg(_fetch, on_done=_done)

    def seed_welcome(self, profile) -> None:
        if self.history:
            return
        pct = int(len(profile.completed_topics) / max(len(profile.curriculum), 1) * 100)
        self.history = [{
            "role": "assistant",
            "content": (
                f"Hi {profile.name}. I am your Forge AI Coach. "
                f"You are {pct}% through your goal: {profile.goal}. "
                "Ask me anything about your progress, what to study next, or where you are struggling."
            ),
        }]

    def build_inline(self) -> pn.viewable.Viewable:
        header = pn.pane.HTML(
            '<div class="fcp-header">'
            '<div class="fcp-header-left">'
            '<div class="fcp-dot"></div>'
            '<span class="fcp-title">Forge AI Coach</span>'
            '</div>'
            '</div>',
            sizing_mode="stretch_width",
        )

        # Socratic mode toggle bar
        soc_toggle = pn.widgets.Toggle(
            name="⚡ Socratic Mode",
            value=False,
            width=160,
        )

        @pn.depends(soc_toggle.param.value)
        def _mode_bar(active):
            badge = (
                '<span class="soc-badge soc-badge-socratic">⚡ Socratic Mode ON</span>'
                if active else
                '<span class="soc-badge soc-badge-ask">💬 Ask Mode</span>'
            )
            desc = (
                "AI asks you guiding questions — no direct answers."
                if active else
                "Ask your coach anything about your progress."
            )
            return pn.pane.HTML(
                f'<div class="soc-mode-bar">{badge}'
                f'<span class="soc-mode-desc">{desc}</span></div>',
                sizing_mode="stretch_width",
                margin=0,
            )

        def _on_toggle(event):
            self.socratic_mode = event.new
            if event.new:
                self._activate_socratic()

        soc_toggle.param.watch(_on_toggle, "value")

        js = pn.pane.HTML(
            "<script>(function(){"
            "function setupEnter(){"
            "var inp=document.querySelector('.fcp-text-inp .bk-input');"
            "if(!inp||inp._fsetup)return;"
            "inp._fsetup=true;"
            "inp.addEventListener('keydown',function(e){"
            "if(e.key==='Enter'&&!e.shiftKey){"
            "e.preventDefault();"
            "var b=document.querySelector('.fcp-send-btn .bk-btn');"
            "if(b)b.click();"
            "}});"
            "}"
            "setupEnter();setTimeout(setupEnter,400);setTimeout(setupEnter,900);"
            "new MutationObserver(setupEnter).observe(document.body,{childList:true,subtree:true});"
            "})()</script>"
        )
        return pn.Column(
            pn.Column(
                header,
                _mode_bar,
                self._msgs_pane,
                pn.Row(
                    self._input, self._send,
                    sizing_mode="stretch_width",
                    align="center",
                    css_classes=["fcp-input-row"],
                ),
                css_classes=["fcp-panel-inner"],
                sizing_mode="stretch_width",
            ),
            pn.Row(soc_toggle, sizing_mode="stretch_width", margin=(8, 0, 0, 0)),
            js,
            sizing_mode="stretch_width",
        )

_FLOAT_CHAT = _FloatChat()


def _on_learner_loaded(event):
    if event.new:
        _FLOAT_CHAT.seed_welcome(event.new)

STATE.param.watch(_on_learner_loaded, ["learner"])


def render_chat() -> pn.viewable.Viewable:
    return pn.Column(
        _FLOAT_CHAT.build_inline(),
        sizing_mode="stretch_width",
        margin=(0, 0, 0, 0),
    )


# ════════════════════════════════════════════════════════════════════════════
# HOME
# ════════════════════════════════════════════════════════════════════════════

_SS_DELETE_SM = ["""
.bk-btn {
  background: transparent;
  border: 1.5px solid #fca5a5;
  border-radius: 8px;
  color: #dc2626;
  font-size: .8125rem;
  font-family: inherit;
  font-weight: 600;
  padding: 4px 10px;
  cursor: pointer;
  transition: all .16s ease;
  line-height: 1.4;
}
.bk-btn:hover { background: rgba(220,38,38,.07); border-color: #f87171; }
"""]

_SS_OPEN_SM = ["""
.bk-btn {
  background: linear-gradient(135deg,#22c55e,#16a34a);
  border: none;
  border-radius: 8px;
  color: #fff;
  font-size: .8125rem;
  font-family: inherit;
  font-weight: 600;
  padding: 4px 14px;
  cursor: pointer;
  transition: all .16s ease;
  box-shadow: 0 1px 6px rgba(22,163,74,.28);
  line-height: 1.4;
}
.bk-btn:hover { background: linear-gradient(135deg,#16a34a,#15803d); }
"""]


def _build_hero_html(anvil_icon: str) -> str:

    def _card(svg_path, title, desc, top_color="#16a34a"):
        svg = (
            f'<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="{top_color}" '
            f'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">{svg_path}</svg>'
        )
        icon_bg = "linear-gradient(135deg,#dcfce7,#bbf7d0)" if top_color == "#16a34a" else f"linear-gradient(135deg,#e0f2fe,#bae6fd)"
        icon_border = "#86efac" if top_color == "#16a34a" else "#7dd3fc"
        return (
            f'<div style="background:#fff;border:1.5px solid #e8f0eb;border-radius:10px;'
            f'padding:13px 13px 11px;display:flex;flex-direction:column;gap:5px;'
            f'box-shadow:0 1px 3px rgba(0,0,0,.04),0 4px 10px rgba(22,163,74,.04);'
            f'border-top:2.5px solid {top_color};transition:box-shadow .18s ease">'
            f'<div style="width:28px;height:28px;background:{icon_bg};border-radius:7px;'
            f'display:flex;align-items:center;justify-content:center;border:1px solid {icon_border};margin-bottom:3px">'
            f'{svg}</div>'
            f'<div style="font-weight:700;font-size:.875rem;color:#111827;line-height:1.25">{title}</div>'
            f'<div style="font-size:.8125rem;color:#6b7280;line-height:1.45">{desc}</div>'
            f'</div>'
        )

    features_grid = (
        '<div style="display:grid;grid-template-columns:repeat(3,1fr);'
        'grid-auto-rows:auto;gap:10px;align-content:start">'
        + _card('<path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/>',
                "Curriculum", "AI builds a personalised step-by-step learning plan.")
        + _card('<polyline points="9 11 12 14 22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/>',
                "Adaptive Quizzes", "Confidence-based quizzes that surface knowledge gaps fast.")
        + _card('<rect x="2" y="5" width="20" height="14" rx="2"/><line x1="2" y1="10" x2="22" y2="10"/>',
                "Smart Flashcards", "SM-2 spaced repetition — reviews scheduled to stick.")
        + _card('<circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/>',
                "Resource Finder", "Finds articles, videos and docs for your style.")
        + _card('<circle cx="12" cy="12" r="10"/><polygon points="10 8 16 12 10 16 10 8" fill="#16a34a" stroke="none"/>',
                "Scenario Sim", "Real-world problem scenarios with instant AI feedback.")
        + _card('<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
                "AI Coach", "Chat anytime — questions, hints, or Socratic mode.")
        + '</div>'
    )

    return (
        # Outer hero card
        f'<div style="'
        f'background:linear-gradient(145deg,#ffffff 0%,#f6fdf8 55%,#edf7f1 100%);'
        f'border:1.5px solid #d4e8da;border-radius:18px;'
        f'display:flex;flex-direction:row;height:100%;overflow:hidden;'
        f'box-shadow:0 2px 8px rgba(22,163,74,.06),0 8px 32px rgba(22,163,74,.05)'
        f'">'

        # ── LEFT panel ──────────────────────────────────────────────
        f'<div style="flex:0 0 260px;padding:28px 24px 28px 28px;'
        f'display:flex;flex-direction:column;justify-content:center;'
        f'border-right:1.5px solid #e2ede6;position:relative;overflow:hidden">'
        # blob
        f'<div style="position:absolute;top:-50px;right:-60px;width:160px;height:160px;'
        f'background:radial-gradient(circle,rgba(22,163,74,.07) 0%,transparent 70%);pointer-events:none"></div>'
        f'<div style="position:absolute;bottom:-40px;left:-30px;width:120px;height:120px;'
        f'background:radial-gradient(circle,rgba(74,222,128,.06) 0%,transparent 70%);pointer-events:none"></div>'
        # icon
        f'<div style="width:52px;height:52px;background:#fff;border-radius:13px;'
        f'border:1.5px solid #c3e6cc;display:flex;align-items:center;justify-content:center;'
        f'box-shadow:0 3px 12px rgba(22,163,74,.13);margin-bottom:14px">'
        f'<img src="{anvil_icon}" style="width:34px;height:34px;object-fit:contain" alt="Forge"/>'
        f'</div>'
        # wordmark
        f'<div class="forge-logo-name" style="font-size:1.7rem;display:block;margin-bottom:5px">Forge</div>'
        # badge
        f'<div style="display:inline-block;'
        f'background:linear-gradient(135deg,#22c55e,#16a34a);'
        f'color:#fff;font-size:.6875rem;font-weight:700;letter-spacing:.11em;'
        f'padding:2px 11px;border-radius:50px;margin-bottom:14px;align-self:flex-start;'
        f'box-shadow:0 2px 8px rgba(22,163,74,.25)">AI POWERED LEARNING ASSISTANT</div>'
        # description
        f'<p style="color:#4b5563;font-size:.9375rem;line-height:1.7;margin:0">'
        f'Forge turns any learning goal into a structured, adaptive journey — '
        f'personalised curriculum, quizzes, flashcards, and a 24/7 AI coach.'
        f'</p>'
        f'</div>'

        # ── RIGHT panel: 3 × 2 compact feature grid ─────────────────
        f'<div style="flex:1;padding:18px 18px 18px 16px;overflow:hidden">'
        f'{features_grid}'
        f'</div>'

        f'</div>'
    )


def render_home() -> pn.viewable.Viewable:
    learners = list_learners()

    hero = pn.pane.HTML(
        _build_hero_html(_ANVIL_ICON),
        sizing_mode="stretch_width",
        height=380,
    )

    # ── No learners: show hero + single CTA ─────────────────────────────────
    if not learners:
        btn = pn.widgets.Button(
            name="Create My Learning Profile",
            stylesheets=_SS_PRIMARY, width=260,
        )
        btn.on_click(lambda e: _set_view("onboarding"))
        return pn.Column(
            hero,
            pn.Row(btn, align="center", margin=(20, 0, 0, 0)),
            sizing_mode="stretch_width",
        )

    # ── Learner section ──────────────────────────────────────────────────────
    new_btn = pn.widgets.Button(
        name="+ New Learner", stylesheets=_SS_PRIMARY, width=130, margin=0,
    )
    new_btn.on_click(lambda e: _set_view("onboarding"))

    learner_row = pn.Row(margin=0, sizing_mode="stretch_width")

    def _rebuild():
        learner_row.clear()
        for lrn in list_learners():
            p      = load_profile(lrn["id"])
            goal   = p.goal if p else ""
            style  = p.style if p else ""
            g_clip = (goal[:58] + "…") if len(goal) > 58 else goal

            info = pn.pane.HTML(
                f'<div style="margin-bottom:10px">'
                # avatar initial
                f'<div style="display:flex;align-items:center;gap:9px;margin-bottom:7px">'
                f'<div style="width:30px;height:30px;border-radius:50%;flex-shrink:0;'
                f'background:linear-gradient(135deg,#22c55e,#16a34a);'
                f'display:flex;align-items:center;justify-content:center;'
                f'color:#fff;font-size:.875rem;font-weight:700;'
                f'box-shadow:0 2px 6px rgba(22,163,74,.28)">'
                f'{lrn["name"][0].upper()}</div>'
                f'<div style="font-weight:700;font-size:.9375rem;color:#111827;line-height:1.2">{lrn["name"]}</div>'
                f'</div>'
                f'<div style="font-size:.875rem;color:#6b7280;line-height:1.5;margin-bottom:6px">{g_clip}</div>'
                + (f'<span style="display:inline-block;background:#f0fdf4;color:#16a34a;'
                   f'border:1px solid #bbf7d0;border-radius:20px;'
                   f'font-size:.75rem;font-weight:600;padding:1px 8px">{style}</span>'
                   if style else "")
                + f'</div>',
                sizing_mode="stretch_width",
                margin=0,
            )

            sel_btn = pn.widgets.Button(
                name="Open", stylesheets=_SS_OPEN_SM, margin=(0, 6, 0, 0),
            )
            del_btn = pn.widgets.Button(
                name="Delete", stylesheets=_SS_DELETE_SM, margin=0,
            )

            def _sel(e, lid=lrn["id"]):
                profile = load_profile(lid)
                if profile:
                    STATE.learner = profile
                    _set_view("dashboard")

            def _del(e, lid=lrn["id"]):
                delete_profile(lid)
                _rebuild()

            sel_btn.on_click(_sel)
            del_btn.on_click(_del)

            card = pn.Column(
                info,
                pn.Row(sel_btn, del_btn, margin=0),
                css_classes=["lc"],
                width=220,
                margin=(0, 12, 0, 0),
            )
            learner_row.append(card)

    _rebuild()

    section_hdr = pn.Row(
        pn.pane.HTML(
            '<div style="font-size:.75rem;font-weight:700;text-transform:uppercase;'
            'letter-spacing:.1em;color:#6b7280;line-height:1">Learner Profiles</div>',
            margin=0,
        ),
        pn.layout.HSpacer(),
        new_btn,
        sizing_mode="stretch_width",
        margin=(0, 0, 12, 0),
        align="center",
    )

    return pn.Column(
        hero,
        pn.pane.HTML(
            '<div style="height:1px;background:linear-gradient(90deg,#c8ddd1,transparent);margin:18px 0 14px"></div>',
            sizing_mode="stretch_width", margin=0,
        ),
        section_hdr,
        learner_row,
        sizing_mode="stretch_width",
    )


# ════════════════════════════════════════════════════════════════════════════
# ONBOARDING
# ════════════════════════════════════════════════════════════════════════════

def render_onboarding() -> pn.viewable.Viewable:
    name_w     = pn.widgets.TextInput(
                     name="Your Name", placeholder="e.g. Alex",
                     sizing_mode="stretch_width")
    goal_w     = pn.widgets.TextAreaInput(
                     name="Learning Goal",
                     placeholder="e.g. Pass the AWS Solutions Architect exam in 3 months",
                     height=100, sizing_mode="stretch_width")
    deadline_w = pn.widgets.DatePicker(name="Target Deadline", sizing_mode="stretch_width")
    time_w     = pn.widgets.IntSlider(
                     name="Daily Study Time (minutes)",
                     start=15, end=180, step=15, value=60,
                     sizing_mode="stretch_width")
    style_w    = pn.widgets.Select(
                     name="Learning Style",
                     options=["Reading", "Visual", "Kinesthetic", "Auditory"],
                     value="Reading", sizing_mode="stretch_width")
    prior_w    = pn.widgets.TextAreaInput(
                     name="Prior Knowledge (optional)",
                     placeholder="One topic per line — e.g.\nPython basics\nCloud concepts",
                     height=100, sizing_mode="stretch_width")

    status_pane = pn.pane.HTML("")
    submit_btn  = pn.widgets.Button(
                     name="Build My Learning Plan  →",
                     stylesheets=_SS_PRIMARY, width=290)

    def _on_submit(event):
        if not name_w.value.strip() or not goal_w.value.strip():
            status_pane.object = '<div class="ob-status-err">⚠ Please fill in your name and learning goal.</div>'
            return
        if not deadline_w.value:
            status_pane.object = '<div class="ob-status-err">⚠ Please choose a target deadline.</div>'
            return
        submit_btn.loading  = True
        submit_btn.disabled = True
        status_pane.object  = _launch_anim(
            "Building Your Learning Plan",
            f"Crafting a personalised curriculum for: {name_w.value.strip()[:50]}",
            steps=[
                "Analysing your goal and timeline",
                "Mapping prerequisite topics",
                "Sequencing your curriculum",
                "Estimating effort and priority",
                "Finalising your personalised plan",
            ],
        ).object
        prior: dict = {}
        for line in prior_w.value.strip().splitlines():
            line = line.strip()
            if line:
                prior[line] = 0.5
        profile = LearnerProfile(
            name=name_w.value.strip(),
            goal=goal_w.value.strip(),
            deadline=deadline_w.value.isoformat() if deadline_w.value else "",
            daily_time_budget=time_w.value,
            style=style_w.value,
            prior_knowledge=prior,
        )
        def _build(p):
            p.curriculum = build_curriculum(p)
            save_profile(p)
            return p
        def _done(result):
            submit_btn.loading  = False
            submit_btn.disabled = False
            if isinstance(result, Exception):
                status_pane.object = f'<div class="ob-status-err">Error: {result}</div>'
                return
            STATE.learner = result
            _set_view("dashboard")
        _run_bg(_build, profile, on_done=_done)

    submit_btn.on_click(_on_submit)

    # ── Hero ──────────────────────────────────────────────────────────────────
    hero = pn.pane.HTML(
        f'<div class="ob2-hero">'
        f'<div class="ob2-hero-icon">'
        f'<img src="{_ANVIL_ICON}" class="anvil-icon" style="width:44px;height:44px;object-fit:contain" alt="Forge" />'
        f'</div>'
        f'<div class="ob2-hero-badge">✦ NEW LEARNER</div>'
        f'<h1 class="ob2-hero-h1">Create Your Learning Profile</h1>'
        f'<p class="ob2-hero-desc">Forge builds a personalised, AI-powered curriculum tailored exactly to your goal, timeline, and study style.</p>'
        f'<div class="ob2-steps">'
        f'<div class="ob2-step"><div class="ob2-step-num">1</div><span>About You</span></div>'
        f'<div class="ob2-step-sep">›</div>'
        f'<div class="ob2-step"><div class="ob2-step-num">2</div><span>Preferences</span></div>'
        f'</div>'
        f'</div>',
        sizing_mode="stretch_width",
    )

    # ── Card 01 — About You ───────────────────────────────────────────────────
    left_card = pn.Column(
        pn.pane.HTML(
            '<div class="ob2-card-hdr">'
            '<div class="ob2-card-num">01</div>'
            '<div>'
            '<div class="ob2-card-title">About You</div>'
            '<div class="ob2-card-sub">Tell us who you are and what you want to achieve.</div>'
            '</div></div>'
        ),
        name_w, goal_w, deadline_w,
        css_classes=["ob2-card"],
        sizing_mode="stretch_width",
    )

    # ── Card 02 — Study Preferences ──────────────────────────────────────────
    right_card = pn.Column(
        pn.pane.HTML(
            '<div class="ob2-card-hdr">'
            '<div class="ob2-card-num">02</div>'
            '<div>'
            '<div class="ob2-card-title">Study Preferences</div>'
            '<div class="ob2-card-sub">Customise how Forge builds and paces your plan.</div>'
            '</div></div>'
        ),
        time_w, style_w, prior_w,
        css_classes=["ob2-card"],
        sizing_mode="stretch_width",
    )

    # ── CTA row ───────────────────────────────────────────────────────────────
    cta_hint = pn.pane.HTML(
        '<div class="ob2-cta-row">'
        '<svg class="ob2-cta-lock" viewBox="0 0 24 24" fill="none" stroke="#86efac" stroke-width="2" stroke-linecap="round">'
        '<rect x="3" y="11" width="18" height="11" rx="2"/>'
        '<path d="M7 11V7a5 5 0 0 1 10 0v4"/>'
        '</svg>'
        '<div class="ob2-cta-hint">Your data stays on your device. Curriculum is AI-generated and saved automatically. You can create additional learner profiles at any time.</div>'
        '</div>',
        sizing_mode="stretch_width",
    )

    return pn.Column(
        hero,
        pn.Row(left_card, right_card, sizing_mode="stretch_width"),
        cta_hint,
        pn.Row(submit_btn, align="start"),
        status_pane,
        sizing_mode="stretch_width",
    )


# ════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ════════════════════════════════════════════════════════════════════════════

def render_dashboard() -> pn.viewable.Viewable:
    import datetime
    profile = STATE.learner
    if not profile:
        return pn.pane.Markdown("No learner profile loaded.")

    total   = len(profile.curriculum)
    done    = len(profile.completed_topics)
    pct     = int(done / total * 100) if total else 0
    overdue = get_overdue_revisions(profile.revision_queue)

    today_str = datetime.date.today().strftime("%A, %d %B %Y")

    # ── KPI row with ring gauges ──────────────────────────────────────────────
    streak_pct = min(int(profile.streak_days / 30 * 100), 100)
    hours_pct  = min(int(profile.total_hours / 20 * 100), 100)
    sess_pct   = min(int(profile.session_count / 10 * 100), 100)

    kpi_row = pn.Row(
        _kpi("Streak",      f"{profile.streak_days}d",     "days in a row",
             ring_pct=streak_pct, ring_color="#16A34A", ring_inner=f"{profile.streak_days}d"),
        _kpi("Topics Done", f"{done}/{total}",             f"{pct}% complete",
             ring_pct=pct, ring_color="#2563EB", ring_inner=f"{pct}%"),
        _kpi("Study Time",  f"{profile.total_hours:.1f}h", "total",
             ring_pct=hours_pct, ring_color="#7C3AED", ring_inner=f"{profile.total_hours:.0f}h"),
        _kpi("Sessions",    str(profile.session_count),   "completed",
             ring_pct=sess_pct, ring_color="#0EA5E9", ring_inner=str(profile.session_count)),
        sizing_mode="stretch_width",
    )

    # ── Today's Session card ──────────────────────────────────────────────────
    next_topic  = get_next_topic(profile)
    topic_name  = overdue[0].topic if overdue else next_topic
    is_revision = bool(overdue)
    badge_tag   = (
        '<span class="sess-tag sess-tag-due">'
        '<span class="sess-tag-due-dot"></span>Revision Due</span>'
        if is_revision else
        '<span class="sess-tag sess-tag-new">New Topic</span>'
    )
    session_card_html = (
        f'<div class="sess-card">'
        f'<div class="sess-eyebrow">'
        f'<span class="sess-tag sess-tag-section">Today\'s Session</span>'
        f'{badge_tag}'
        f'</div>'
        f'<div class="sess-topic">{topic_name}</div>'
        f'<div class="sess-meta">'
        f'<span class="sess-chip">'
        f'<svg width="11" height="11" viewBox="0 0 11 11" fill="none">'
        f'<circle cx="5.5" cy="5.5" r="4.5" stroke="#6B7A90" stroke-width="1.3"/>'
        f'<path d="M5.5 3v2.5l1.5 1.5" stroke="#6B7A90" stroke-width="1.3" stroke-linecap="round"/>'
        f'</svg>{profile.daily_time_budget} min</span>'
        f'<span class="sess-sep"></span>'
        f'<span class="sess-chip">'
        f'<svg width="11" height="11" viewBox="0 0 11 11" fill="none">'
        f'<rect x="1.5" y="1.5" width="8" height="8" rx="1.5" stroke="#6B7A90" stroke-width="1.3"/>'
        f'<path d="M3.5 5.5h4M3.5 7.5h2.5" stroke="#6B7A90" stroke-width="1.3" stroke-linecap="round"/>'
        f'</svg>{profile.style} style</span>'
        + (f'<span class="sess-sep"></span><span style="font-size:.8rem;color:var(--t3)">Chapter {done+1} of {total}</span>' if total else "")
        + f'</div>'
        f'<div class="sess-progress">'
        f'<div class="sess-pb">'
        f'<div class="sess-pb-lbl">Course Progress</div>'
        f'<div class="sess-pb-track"><div class="sess-pb-fill" style="width:{pct}%;background:#2563EB"></div></div>'
        f'<div class="sess-pb-val"><b>{done}</b> / {total} chapters</div>'
        f'</div>'
        f'<div class="sess-pb">'
        f'<div class="sess-pb-lbl">Session Budget</div>'
        f'<div class="sess-pb-track"><div class="sess-pb-fill" style="width:0%;background:var(--ac)"></div></div>'
        f'<div class="sess-pb-val"><b>0</b> / {profile.daily_time_budget} min used</div>'
        f'</div>'
        f'</div>'
        f'</div>'
    )

    # ── Topic Status card ─────────────────────────────────────────────────────
    weak_items = "".join(
        f'<div class="ts-weak-item">'
        f'<div class="ts-weak-dot"></div>'
        f'<div>'
        f'<div class="ts-weak-strength">Weak</div>'
        f'<div class="ts-weak-name">{w}</div>'
        f'<div class="ts-weak-hint">Needs revision before progressing</div>'
        f'</div></div>'
        for w in profile.weak_spots[:2]
    )
    strong_tags = "".join(
        f'<span class="ftag strong" style="border-radius:99px;font-size:.72rem;padding:2px 10px">{s}</span>'
        for s in profile.strengths[:4]
    )
    strong_section = (
        f'<div style="margin-bottom:10px">'
        f'<div style="font-size:.65rem;font-weight:700;text-transform:uppercase;letter-spacing:.09em;color:var(--t3);margin-bottom:6px">Strong</div>'
        f'{strong_tags}</div>'
        if strong_tags else ""
    )

    # First 4 curriculum topics as chapter list
    ch_rows = ""
    for i, t in enumerate(profile.curriculum[:4]):
        tname   = t.name if hasattr(t, "name") else str(t)
        is_done = tname in profile.completed_topics
        is_weak = tname in profile.weak_spots
        if is_done:
            badge = '<span class="ts-ch-badge ts-ch-done">Done</span>'
        elif is_weak:
            badge = '<span class="ts-ch-badge ts-ch-weak">Weak</span>'
        else:
            badge = '<span class="ts-ch-badge ts-ch-pend">Pending</span>'
        ch_rows += (
            f'<div class="ts-ch-row">'
            f'<div class="ts-ch-num">{i+1:02d}</div>'
            f'<div class="ts-ch-name">{tname}</div>'
            f'{badge}'
            f'</div>'
        )
    remaining = total - 4
    if remaining > 0:
        ch_rows += (
            f'<div class="ts-ch-row">'
            f'<div class="ts-ch-num" style="font-size:.6rem;color:var(--t3)">+{remaining}</div>'
            f'<div class="ts-ch-name" style="color:var(--t3);font-style:italic">more chapters</div>'
            f'</div>'
        )
    chapter_section = (
        f'<div class="ts-ch-header">All {total} Chapters</div>{ch_rows}'
        if ch_rows else ""
    )

    no_data_msg = (
        '<div class="fc-p" style="padding:4px 0">Complete your first quiz to see topic data.</div>'
        if not weak_items and not strong_section else ""
    )
    topics_html = (
        f'<div class="fc">'
        f'<div class="fc-title">Topic Status</div>'
        f'{weak_items}{strong_section}{no_data_msg}{chapter_section}'
        f'</div>'
    )

    # ── Coach Insights card — loaded async so the LLM call doesn't block render ─
    def _coach_card_html(insight_txt: str, recommend: str) -> str:
        has_history = bool(profile.quiz_history)
        link = (
            f'<div class="coach-link-v2">{recommend}</div>'
            if recommend and recommend not in ("", "—")
            else (
                '<div class="coach-link-v2">Continue with your next session &#8594;</div>'
                if has_history else
                '<div class="coach-link-v2">Start your first session &#8594;</div>'
            )
        )
        return (
            f'<div class="fc">'
            f'<div class="fc-title">Coach Insights</div>'
            f'<div class="coach-row-v2">'
            f'<div class="coach-av">'
            f'<svg width="16" height="16" viewBox="0 0 16 16" fill="none">'
            f'<circle cx="8" cy="5.5" r="2.8" fill="white" opacity=".92"/>'
            f'<path d="M2 15c0-3.314 2.686-6 6-6s6 2.686 6 6" '
            f'stroke="white" stroke-width="1.5" stroke-linecap="round" opacity=".92"/>'
            f'</svg>'
            f'</div>'
            f'<div>'
            f'<div class="coach-byline-v2">Your AI Coach</div>'
            f'<div class="coach-text-v2">{insight_txt}</div>'
            f'{link}'
            f'</div></div></div>'
        )

    if profile.quiz_history:
        # Skeleton while analysis loads
        _skeleton = (
            '<div style="height:14px;border-radius:6px;background:var(--c3);'
            'width:88%;margin-bottom:8px"></div>'
            '<div style="height:14px;border-radius:6px;background:var(--c3);'
            'width:72%;margin-bottom:8px"></div>'
            '<div style="height:12px;border-radius:6px;background:var(--c3);width:52%"></div>'
        )
        coach_pane = pn.pane.HTML(
            f'<div class="fc"><div class="fc-title">Coach Insights</div>'
            f'<div style="padding:4px 0 2px">{_skeleton}</div></div>',
            sizing_mode="stretch_width",
        )
        def _fetch_analysis(_):
            return analyze_performance(profile)
        def _on_analysis(result):
            if isinstance(result, Exception):
                txt = (f"You've completed {len(profile.quiz_history)} session(s). "
                       + ("Keep up the momentum!" if not profile.weak_spots
                          else f"Focus extra time on {', '.join(profile.weak_spots[:2])}."))
                rec = "Continue with your next scheduled topic."
            else:
                txt = result.get("insights", "")
                rec = result.get("recommendation", "")
            coach_pane.object = _coach_card_html(txt, rec)
        _run_bg(_fetch_analysis, None, on_done=_on_analysis)
    else:
        coach_pane = pn.pane.HTML(
            _coach_card_html(
                "No quiz history yet. Complete your first session to unlock personalised insights.",
                "",
            ),
            sizing_mode="stretch_width",
        )

    # ── Buttons ───────────────────────────────────────────────────────────────
    start_btn    = pn.widgets.Button(name="Start Session", stylesheets=_SS_PRIMARY, width=150)
    progress_btn = pn.widgets.Button(name="Progress",      stylesheets=_SS_SECONDARY, width=130)
    start_btn.on_click(lambda e: _set_view("session"))
    progress_btn.on_click(lambda e: _set_view("progress"))

    return pn.Column(
        pn.pane.HTML(
            f'<div class="dash-hdr-v2">'
            f'<div>'
            f'<div class="dash-hdr-name-v2">Good morning, {profile.name}</div>'
            f'<div class="dash-hdr-goal-v2">Goal: <span class="dash-goal-badge">{profile.goal}</span></div>'
            f'</div>'
            f'<div class="dash-hdr-date">{today_str}</div>'
            f'</div>',
            sizing_mode="stretch_width",
        ),
        kpi_row,
        pn.Row(
            pn.Column(
                pn.pane.HTML(session_card_html, sizing_mode="stretch_width"),
                coach_pane,
                sizing_mode="stretch_width",
            ),
            pn.Column(
                pn.pane.HTML(topics_html, sizing_mode="stretch_width"),
                _quiz_chart(profile),
                min_width=340,
                sizing_mode="stretch_width",
            ),
            sizing_mode="stretch_width",
        ),
        pn.layout.Divider(),
        pn.Row(start_btn, progress_btn),
        sizing_mode="stretch_width",
    )


def _score_color(pct: int) -> str:
    if pct >= 80: return "#16a34a"
    if pct >= 60: return "#f59e0b"
    return "#dc2626"


def _quiz_chart(profile) -> pn.viewable.Viewable:
    if not profile.quiz_history:
        return _card("Performance", '<div class="fc-p">No quiz history yet.</div>')

    recent = profile.quiz_history[-10:]
    max_h  = 120  # bar column height in px

    bars = ""
    for i, r in enumerate(recent):
        pct   = int(r.score * 100)
        h     = max(4, int(pct / 100 * max_h))
        color = _score_color(pct)
        topic = r.topic[:18] + ("…" if len(r.topic) > 18 else "")
        bars += (
            f'<div title="{topic}: {pct}%" style="'
            f'display:flex;flex-direction:column;align-items:center;'
            f'justify-content:flex-end;flex:1;gap:4px;cursor:default">'
            f'<div style="font-size:.65rem;font-weight:700;color:{color}">{pct}%</div>'
            f'<div style="width:100%;max-width:28px;height:{h}px;'
            f'background:{color};border-radius:4px 4px 2px 2px;'
            f'transition:opacity .15s" '
            f'onmouseover="this.style.opacity=.75" '
            f'onmouseout="this.style.opacity=1"></div>'
            f'<div style="font-size:.6rem;color:var(--t3);writing-mode:vertical-rl;'
            f'transform:rotate(180deg);white-space:nowrap;max-height:52px;'
            f'overflow:hidden;text-overflow:ellipsis">{i+1}</div>'
            f'</div>'
        )

    # y-axis labels
    y_labels = "".join(
        f'<div style="font-size:.62rem;color:var(--t3);line-height:1">{v}%</div>'
        for v in [100, 80, 60, 40, 20, 0]
    )

    html = (
        f'<div class="fc">'
        f'<div class="fc-title">Performance — Recent Quizzes</div>'
        f'<div style="display:flex;gap:6px;align-items:flex-end;'
        f'padding:8px 0 4px;overflow-x:auto">'
        f'<div style="display:flex;flex-direction:column;justify-content:space-between;'
        f'height:{max_h+24}px;padding-bottom:20px;flex-shrink:0">{y_labels}</div>'
        f'<div style="display:flex;gap:3px;align-items:flex-end;'
        f'height:{max_h+24}px;flex:1;padding-bottom:20px">{bars}</div>'
        f'</div>'
        f'<div style="font-size:.72rem;color:var(--t3);margin-top:2px">'
        f'Hover a bar to see topic name</div>'
        f'</div>'
    )
    return pn.pane.HTML(html, sizing_mode="stretch_width")


# ════════════════════════════════════════════════════════════════════════════
# SESSION
# ════════════════════════════════════════════════════════════════════════════

_SESSION_MAIN = pn.Column(sizing_mode="stretch_width")


def render_session() -> pn.viewable.Viewable:
    profile = STATE.learner
    if not profile:
        return pn.pane.Markdown("No learner profile loaded.")

    _SESSION_MAIN.clear()
    _SESSION_MAIN.append(_launch_anim(
        "Preparing Your Session",
        "Your AI coach is reviewing your progress and customising a personalised experience.",
        steps=[
            "Reviewing your learning history",
            "Selecting the next topic",
            "Curating resources for your style",
            "Building your session plan",
        ],
    ))

    def _load(_):
        updated, ctx = start_session(profile)
        STATE.learner        = updated
        STATE.session_ctx    = ctx
        STATE.questions      = ctx.get("questions", [])
        STATE.answers        = {}
        STATE.quiz_done      = False
        STATE.session_result = None
        return updated, ctx

    def _on_loaded(result):
        _SESSION_MAIN.clear()
        if isinstance(result, Exception):
            _SESSION_MAIN.append(pn.pane.Markdown(f"Error loading session: {result}"))
            return
        updated, ctx = result
        _SESSION_MAIN.append(_session_resources_panel(updated, ctx))

    _run_bg(_load, None, on_done=_on_loaded)
    back = _back_btn("dashboard", "Dashboard")
    return pn.Column(pn.Row(back), _SESSION_MAIN, sizing_mode="stretch_width")


def _flashcard_panel(topic: str, cards: list, profile) -> pn.viewable.Viewable:
    """Pure-Panel flashcard deck — zero JavaScript, fully server-side reactive."""
    if not cards:
        return pn.pane.Markdown("No flashcards generated.")

    # ── mutable state ────────────────────────────────────────────────────────
    st = {"idx": 0, "flipped": False, "known": 0, "again": 0}

    # ── reactive panes ───────────────────────────────────────────────────────
    prog_pane  = pn.pane.HTML("", sizing_mode="stretch_width", margin=0)
    card_pane  = pn.pane.HTML("", sizing_mode="stretch_width")
    stats_pane = pn.pane.HTML("", sizing_mode="stretch_width", margin=(8, 0, 0, 0))

    # ── buttons ──────────────────────────────────────────────────────────────
    flip_btn  = pn.widgets.Button(name="Reveal Answer",  stylesheets=_SS_PRIMARY,   width=160)
    prev_btn  = pn.widgets.Button(name="← Prev",         stylesheets=_SS_SECONDARY, width=100)
    next_btn  = pn.widgets.Button(name="Next →",         stylesheets=_SS_SECONDARY, width=100)
    know_btn  = pn.widgets.Button(name="✓ Know it",      stylesheets=_SS_SECONDARY, width=120, visible=False)
    again_btn = pn.widgets.Button(name="↺ Again",        stylesheets=_SS_SECONDARY, width=100, visible=False)
    back_btn  = pn.widgets.Button(name="← Back to Session", stylesheets=_SS_SECONDARY, width=180)

    _TYPE_COLOR = {"definition": "#059669", "comparison": "#2563eb",
                   "application": "#c2410c", "example": "#7c3aed"}

    def _render():
        c     = cards[st["idx"]]
        idx   = st["idx"]
        total = len(cards)
        pct   = int((idx + 1) / total * 100)
        ctype = (c.get("type") or "definition").replace("_", " ").title()
        color = _TYPE_COLOR.get(c.get("type", ""), "#059669")

        prog_pane.object = (
            f'<div class="flash-counter">Card {idx + 1} of {total}</div>'
            f'<div class="flash-progress-bar">'
            f'<div class="flash-progress-fill" style="width:{pct}%"></div>'
            f'</div>'
        )

        if st["flipped"]:
            card_pane.object = (
                f'<div class="flash-face-static flash-back-static">'
                f'<div class="flash-type-label" style="color:rgba(255,255,255,.55)">Answer</div>'
                f'<div class="flash-answer">{c.get("back", "")}</div>'
                f'</div>'
            )
            flip_btn.name    = "← Show Question"
            know_btn.visible = True
            again_btn.visible = True
        else:
            card_pane.object = (
                f'<div class="flash-face-static flash-front-static">'
                f'<div class="flash-type-label" style="color:{color}">{ctype}</div>'
                f'<div class="flash-question">{c.get("front", "")}</div>'
                f'<div class="flash-hint">Click "Reveal Answer" to flip</div>'
                f'</div>'
            )
            flip_btn.name    = "Reveal Answer"
            know_btn.visible = False
            again_btn.visible = False

        stats_pane.object = (
            f'<div class="flash-sr-stats">'
            f'<span style="color:var(--ok)">✓ {st["known"]} known</span>'
            f'<span style="color:var(--err)">↺ {st["again"]} to review</span>'
            f'</div>'
        )

    def _flip(e):
        st["flipped"] = not st["flipped"]
        _render()

    def _nav(e, d):
        st["idx"]     = (st["idx"] + d) % len(cards)
        st["flipped"] = False
        _render()

    def _rate(e, r):
        if r == "know": st["known"] += 1
        else:           st["again"] += 1
        st["idx"]     = (st["idx"] + 1) % len(cards)
        st["flipped"] = False
        _render()

    flip_btn.on_click(_flip)
    prev_btn.on_click(lambda e: _nav(e, -1))
    next_btn.on_click(lambda e: _nav(e,  1))
    know_btn.on_click(lambda e: _rate(e, "know"))
    again_btn.on_click(lambda e: _rate(e, "again"))
    back_btn.on_click(lambda e: [
        _SESSION_MAIN.clear(),
        _SESSION_MAIN.append(_session_resources_panel(STATE.learner, STATE.session_ctx)),
    ])

    _render()   # seed initial state

    return pn.Column(
        pn.pane.HTML(
            f'<div class="fc-h2" style="margin-bottom:4px">Flashcards — {topic}</div>'
            f'<div class="fc-p">{len(cards)} cards · Reveal each answer and rate yourself</div>',
            sizing_mode="stretch_width",
        ),
        pn.layout.Divider(margin=(6, 0, 10, 0)),
        prog_pane,
        card_pane,
        pn.Row(prev_btn, again_btn, flip_btn, know_btn, next_btn,
               sizing_mode="stretch_width", align="center"),
        stats_pane,
        pn.layout.Divider(margin=(12, 0, 8, 0)),
        back_btn,
        sizing_mode="stretch_width",
        max_width=640,
    )


def _scenario_panel(topic: str, profile) -> pn.viewable.Viewable:
    """Async-loads and renders the corporate crisis scenario simulator."""
    container = pn.Column(sizing_mode="stretch_width")
    container.append(_launch_anim(
        "Loading Scenario",
        "Building a real-world challenge based on your current topic.",
        steps=[
            "Designing the scenario context",
            "Writing the crisis situation",
            "Preparing evaluation rubric",
        ],
    ))

    def _load(_):
        return generate_scenario(topic, profile)

    def _on_loaded(result):
        container.clear()
        if isinstance(result, Exception) or not result:
            container.append(pn.pane.Markdown("Could not generate scenario. Please try again."))
            return
        container.append(_render_scenario(topic, result, profile))

    _run_bg(_load, None, on_done=_on_loaded)
    return container


def _render_scenario(topic: str, scenario: dict, profile) -> pn.viewable.Viewable:
    hints_html = "".join(
        f'<span class="scenario-hint-chip">💡 {h}</span>' for h in scenario.get("hints", [])
    )
    card_html = f"""
<div class="scenario-wrap">
  <div class="scenario-card">
    <div class="scenario-hdr">
      <div class="scenario-tag">Case Study Simulator · {topic}</div>
      <div class="scenario-title">{scenario.get("title","")}</div>
      <div class="scenario-company">🏢 {scenario.get("company","")}</div>
    </div>
    <div class="scenario-body">
      <div class="scenario-section-lbl">The Situation</div>
      <div class="scenario-crisis">{scenario.get("crisis","")}</div>
      <div class="scenario-challenge">
        <div class="scenario-section-lbl" style="color:#ea580c">Your Challenge</div>
        <div class="scenario-challenge-txt">{scenario.get("challenge","")}</div>
      </div>
      <div class="scenario-section-lbl">Hints (expand your thinking)</div>
      <div class="scenario-hints">{hints_html}</div>
    </div>
  </div>
</div>"""

    response_input = pn.widgets.TextAreaInput(
        placeholder="Write your response here — be specific. Reference frameworks, steps, and trade-offs...",
        name="Your Response",
        css_classes=["fcp-text-inp"],
        sizing_mode="stretch_width",
        height=160,
    )
    submit_btn  = pn.widgets.Button(name="Submit Response", stylesheets=_SS_PRIMARY, width=200)
    feedback_pn = pn.pane.HTML("", sizing_mode="stretch_width")
    retry_btn   = pn.widgets.Button(name="New Scenario", stylesheets=_SS_SECONDARY, width=160, visible=False)
    retry_btn.on_click(lambda e: [container.clear(), container.append(_scenario_panel(topic, profile))]
                       if (container := pn.Column()) or True else None)

    eval_area   = pn.Column(sizing_mode="stretch_width")

    def _submit(event):
        txt = (response_input.value or "").strip()
        if not txt:
            return
        submit_btn.visible   = False
        response_input.disabled = True
        eval_area.append(_loading_spinner("Evaluating your response..."))

        def _fetch(_):
            return evaluate_scenario_response(scenario, txt, topic)

        def _done(result):
            eval_area.clear()
            if isinstance(result, Exception):
                eval_area.append(pn.pane.Markdown("Evaluation error. Please try again."))
                return
            score     = result.get("score", 0.5)
            verdict   = result.get("verdict", "Good")
            score_pct = int(score * 100)
            css_key   = {"Excellent": "excellent", "Good": "good",
                         "Partial": "partial"}.get(verdict, "needs")
            color_map = {"excellent": "#059669", "good": "#2563eb",
                         "partial": "#c2410c", "needs": "#dc2626"}
            color     = color_map[css_key]

            strengths_html = (
                f'<div style="margin-bottom:8px">'
                f'<span style="font-weight:700;color:var(--ok)">✓ Strengths: </span>'
                f'<span class="fc-p">{result.get("strengths","")}</span></div>'
            ) if result.get("strengths") else ""
            gaps_html = (
                f'<div style="margin-bottom:8px">'
                f'<span style="font-weight:700;color:var(--err)">⚠ Gaps: </span>'
                f'<span class="fc-p">{result.get("gaps","")}</span></div>'
            ) if result.get("gaps") else ""

            eval_html = (
                f'<div class="scenario-eval scenario-eval-{css_key}">'
                f'<div style="display:flex;align-items:center;gap:14px;margin-bottom:12px">'
                f'<div class="scenario-score" style="color:{color}">{score_pct}%</div>'
                f'<div>'
                f'<div style="font-weight:700;font-size:.9375rem;color:{color}">{verdict}</div>'
                f'<div class="fc-p" style="margin-top:2px">{result.get("coach_note","")}</div>'
                f'</div></div>'
                f'{strengths_html}{gaps_html}'
                f'</div>'
                f'<div class="scenario-follow-up">'
                f'<div class="scenario-follow-up-lbl">Follow-up Challenge</div>'
                f'<div class="fc-p">{result.get("follow_up_challenge","")}</div>'
                f'</div>'
            )
            eval_area.append(pn.pane.HTML(eval_html, sizing_mode="stretch_width"))
            retry_btn.visible = True

        _run_bg(_fetch, None, on_done=_done)

    submit_btn.on_click(_submit)

    back_btn = pn.widgets.Button(name="← Back to Session", stylesheets=_SS_SECONDARY, width=180)
    back_btn.on_click(lambda e: [
        _SESSION_MAIN.clear(),
        _SESSION_MAIN.append(_session_resources_panel(STATE.learner, STATE.session_ctx)),
    ])

    return pn.Column(
        pn.pane.HTML(card_html, sizing_mode="stretch_width"),
        response_input,
        pn.Row(submit_btn, retry_btn),
        eval_area,
        pn.layout.Divider(),
        back_btn,
        sizing_mode="stretch_width",
    )


def _session_resources_panel(profile, ctx: dict) -> pn.viewable.Viewable:
    topic     = ctx.get("topic", "")
    s_type    = ctx.get("session_type", "new_topic")
    resources = ctx.get("resources", [])
    questions = ctx.get("questions", [])

    badge       = f'<span class="fbadge {"fbadge-rev" if s_type=="revision" else "fbadge-new"}">{"Revision" if s_type=="revision" else "New Topic"}</span>'
    header_body = (
        f'{badge}<div class="fc-h2">{topic}</div>'
        f'<div class="fc-p">Study the resources below, then take the quiz.</div>'
    )

    cards_html = "".join(_render_resource_card(r) for r in resources)
    study_html = (
        f'<div class="sm-section-hdr">'
        f'<span class="sm-section-hdr-text">Study Materials</span>'
        f'<div class="sm-section-hdr-line"></div>'
        f'</div>'
        f'<div class="sm-grid">{cards_html}</div>'
    ) if resources else (
        f'<div class="fc-p" style="margin:12px 0">No resources available for this topic.</div>'
    )

    quiz_btn = pn.widgets.Button(
        name=f"Start Quiz  ({len(questions)} questions)",
        stylesheets=_SS_PRIMARY, width=220,
    )
    quiz_btn.on_click(lambda e: [_SESSION_MAIN.clear(),
                                  _SESSION_MAIN.append(_quiz_panel(topic, questions))])

    flash_btn = pn.widgets.Button(
        name="⚡ Flashcards",
        stylesheets=_SS_SECONDARY, width=160,
    )

    def _load_flashcards(e):
        _SESSION_MAIN.clear()
        _SESSION_MAIN.append(_launch_anim(
            "Generating Flashcards",
            "Creating spaced-repetition cards tailored to this topic.",
            steps=[
                "Identifying key concepts",
                "Writing question and answer pairs",
                "Applying spaced-repetition scheduling",
            ],
        ))
        def _fetch(_):
            return generate_flashcards(topic, profile)
        def _done(r):
            _SESSION_MAIN.clear()
            if isinstance(r, Exception) or not r:
                _SESSION_MAIN.append(pn.pane.Markdown("Could not generate flashcards."))
                return
            _SESSION_MAIN.append(_flashcard_panel(topic, r, profile))
        _run_bg(_fetch, None, on_done=_done)

    flash_btn.on_click(_load_flashcards)

    scenario_btn = pn.widgets.Button(
        name="🎭 Scenario Mode",
        stylesheets=_SS_SECONDARY, width=170,
    )
    scenario_btn.on_click(lambda e: [
        _SESSION_MAIN.clear(),
        _SESSION_MAIN.append(_scenario_panel(topic, profile)),
    ])

    return pn.Column(
        _card("Current Session", header_body),
        pn.pane.HTML(study_html, sizing_mode="stretch_width"),
        pn.layout.Divider(),
        pn.pane.HTML('<div class="fc-p" style="margin-bottom:12px">Review the materials above, then choose your practice mode.</div>'),
        pn.Row(quiz_btn, flash_btn, scenario_btn, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )


def _quiz_panel(topic: str, questions: list) -> pn.viewable.Viewable:
    if not questions:
        return pn.pane.Markdown("No questions generated. Please go back and try again.")

    container = pn.Column(sizing_mode="stretch_width")

    def _render_q(idx: int):
        container.clear()
        q     = questions[idx]
        total = len(questions)

        prog_pct  = int((idx + 1) / total * 100)
        prog_html = (
            f'<div class="fc" style="padding:12px 18px;margin-bottom:10px">'
            f'<div style="display:flex;justify-content:space-between;{_T3};font-size:.875rem;margin-bottom:8px">'
            f'<span>Question {idx+1} of {total}</span><span>{topic}</span></div>'
            f'<div class="fprog-track"><div class="fprog-fill" style="width:{prog_pct}%"></div></div>'
            f'</div>'
        )
        stars = "*" * int(q.get("difficulty", 3)) + "-" * (5 - int(q.get("difficulty", 3)))
        q_html = (
            f'<div class="fc">'
            f'<div style="display:flex;gap:8px;margin-bottom:10px">'
            f'<span class="ftag">{q.get("question_type","multiple_choice").replace("_"," ").title()}</span>'
            f'<span class="ftag">Difficulty: {stars}</span></div>'
            f'<p style="{_T1};font-size:1rem;line-height:1.6">{q.get("question","")}</p>'
            f'</div>'
        )

        options   = q.get("options", [])
        q_type    = q.get("question_type", "multiple_choice")
        is_open   = not options or q_type in ("conceptual", "open_ended", "short_answer")

        if is_open:
            answer_widget = pn.widgets.TextAreaInput(
                placeholder="Write your answer here...",
                name="Your Answer",
                css_classes=["fcp-text-inp"],
                sizing_mode="stretch_width",
                height=120,
            )
        else:
            answer_widget = pn.widgets.RadioBoxGroup(
                name="Your answer", options=options, value=None,
            )

        feedback   = pn.pane.HTML("", sizing_mode="stretch_width")
        submit_btn = pn.widgets.Button(name="Submit Answer", stylesheets=_SS_PRIMARY, width=170)
        next_btn   = pn.widgets.Button(name="Next Question", stylesheets=_SS_SECONDARY, width=170, visible=False)

        def _submit(event, _aw=answer_widget, _io=is_open, _q=q, _idx=idx):
            correct = _q.get("correct_answer", "")
            if _io:
                txt = (_aw.value or "").strip()
                if not txt:
                    return
                STATE.answers = {**STATE.answers, str(_idx): txt}
                feedback.object = (
                    f'<div class="fc" style="border-left:3px solid var(--ac)">'
                    f'<p style="color:var(--ac);font-weight:600">Answer submitted</p>'
                    f'<p class="fc-p"><b>Model answer:</b> {correct}</p>'
                    f'<p class="fc-p">{_q.get("explanation","")}</p></div>'
                )
            else:
                if _aw.value is None:
                    return
                selected = _aw.value
                is_ok = (
                    selected.strip().lower() == correct.strip().lower()
                    or (selected and correct and selected.strip()[0].lower() == correct.strip()[0].lower())
                )
                STATE.answers = {**STATE.answers, str(_idx): selected}
                if is_ok:
                    feedback.object = (
                        f'<div class="fc" style="border-left:3px solid var(--ok)">'
                        f'<p style="color:var(--ok);font-weight:600">Correct!</p>'
                        f'<p class="fc-p">{_q.get("explanation","")}</p></div>'
                    )
                else:
                    feedback.object = (
                        f'<div class="fc" style="border-left:3px solid var(--err)">'
                        f'<p style="color:var(--err);font-weight:600">Incorrect. '
                        f'Correct answer: <span style="{_T1};font-weight:700">{correct}</span></p>'
                        f'<p class="fc-p">{_q.get("explanation","")}</p></div>'
                    )
            submit_btn.visible = False
            next_btn.visible   = True

        def _next(event):
            if idx + 1 < total:
                _render_q(idx + 1)
            else:
                _finish_quiz(topic, questions)

        submit_btn.on_click(_submit)
        next_btn.on_click(_next)
        container.extend([
            pn.pane.HTML(prog_html),
            pn.pane.HTML(q_html),
            answer_widget,
            pn.Row(submit_btn, next_btn),
            feedback,
        ])

    _render_q(0)
    return container


def _finish_quiz(topic: str, questions: list):
    _SESSION_MAIN.clear()
    _SESSION_MAIN.append(_loading_spinner("Analysing your results..."))

    def _analyse(_):
        qs           = [QuizQuestion(**q) for q in questions]
        quiz_result  = evaluate_quiz(topic, qs, STATE.answers)
        updated, ctx = end_session(STATE.learner, STATE.session_ctx, quiz_result)
        return updated, ctx, quiz_result

    def _on_done(result):
        _SESSION_MAIN.clear()
        if isinstance(result, Exception):
            _SESSION_MAIN.append(pn.pane.Markdown(f"Error: {result}"))
            return
        updated, ctx, quiz_result = result
        STATE.learner        = updated
        STATE.session_result = quiz_result
        _SESSION_MAIN.append(_results_panel(updated, ctx, quiz_result))

    _run_bg(_analyse, None, on_done=_on_done)


def _results_panel(profile, ctx: dict, quiz_result) -> pn.viewable.Viewable:
    score_pct = int(quiz_result.score * 100)
    score_col = "var(--ok)" if score_pct >= 70 else "var(--warn)" if score_pct >= 50 else "var(--err)"
    grade     = ("Excellent"    if score_pct >= 85 else
                 "Good"          if score_pct >= 70 else
                 "Needs Work"    if score_pct >= 50 else "Review Needed")

    score_html = (
        f'<div class="fc" style="text-align:center;padding:28px">'
        f'<div class="fc-title">Quiz Complete</div>'
        f'<div style="color:{score_col};font-size:3.2rem;font-weight:700;line-height:1">{score_pct}%</div>'
        f'<div class="fc-p" style="margin-top:8px">'
        f'{quiz_result.correct_answers}/{quiz_result.questions_attempted} correct &nbsp;·&nbsp; {grade}</div>'
        f'</div>'
    )
    coach_msg  = ctx.get("coach_message", "")
    coach_html = (
        f'<div class="fc" style="border-left:3px solid var(--b1)">'
        f'<div class="fc-title">Coach Feedback</div>'
        f'<p style="{_T1};font-size:.9375rem;line-height:1.6">{coach_msg}</p></div>'
    ) if coach_msg else ""

    weak_html = ""
    if quiz_result.weak_subtopics:
        tags = "".join(f'<span class="ftag weak">{w}</span>' for w in quiz_result.weak_subtopics)
        weak_html = f'<div class="fc"><div class="fc-title">Areas to Review</div>{tags}</div>'

    next_topic = ctx.get("next_topic", "")
    analysis   = ctx.get("performance_analysis", {})
    next_html  = (
        f'<div class="fc"><div class="fc-title">What\'s Next</div>'
        + (f'<p class="fc-hint">Next topic: <b>{next_topic}</b></p>' if next_topic else "")
        + f'<p class="fc-p">{analysis.get("recommendation","Keep studying!")}</p>'
        + '</div>'
    )

    dash_btn = pn.widgets.Button(name="Back to Dashboard", stylesheets=_SS_PRIMARY, width=180)
    dash_btn.on_click(lambda e: _set_view("dashboard"))

    return pn.Column(
        pn.pane.HTML(score_html),
        pn.pane.HTML(coach_html) if coach_html else pn.pane.HTML(""),
        pn.pane.HTML(weak_html)  if weak_html  else pn.pane.HTML(""),
        pn.pane.HTML(next_html),
        pn.Row(dash_btn),
        sizing_mode="stretch_width",
    )


# ════════════════════════════════════════════════════════════════════════════
# PROGRESS
# ════════════════════════════════════════════════════════════════════════════

def render_progress() -> pn.viewable.Viewable:
    profile = STATE.learner
    if not profile:
        return pn.pane.Markdown("No learner profile loaded.")

    back = _back_btn("dashboard", "Dashboard")

    if profile.curriculum:
        rows = [
            {
                "Module":     t.module,
                "Topic":      t.name,
                "Est. Hours": t.estimated_hours,
                "Priority":   t.priority,
                "Confidence": f"{int(profile.prior_knowledge.get(t.name, t.confidence)*100)}%",
                "Status":     "Done" if t.name in profile.completed_topics else "Pending",
            }
            for t in profile.curriculum
        ]
        curriculum_table = pn.pane.HTML(
            _render_html_table(rows),
            sizing_mode="stretch_width",
        )
    else:
        curriculum_table = pn.pane.HTML('<div class="fc-p">No curriculum built yet.</div>')

    if profile.quiz_history:
        topic_avgs: dict = {}
        for r in profile.quiz_history:
            topic_avgs.setdefault(r.topic, []).append(r.score)

        rows_html = ""
        for topic, scores in topic_avgs.items():
            avg   = int(sum(scores) / len(scores) * 100)
            color = _score_color(avg)
            label = topic[:32] + ("…" if len(topic) > 32 else "")
            rows_html += (
                f'<div style="display:flex;align-items:center;gap:10px;'
                f'padding:6px 0;border-bottom:1px solid var(--c3)">'
                f'<div style="font-size:.8rem;color:var(--t2);width:160px;'
                f'flex-shrink:0;white-space:nowrap;overflow:hidden;'
                f'text-overflow:ellipsis">{label}</div>'
                f'<div style="flex:1;height:8px;background:var(--c3);'
                f'border-radius:4px;overflow:hidden">'
                f'<div style="height:100%;width:{avg}%;background:{color};'
                f'border-radius:4px;transition:width .6s ease"></div></div>'
                f'<div style="font-size:.78rem;font-weight:700;color:{color};'
                f'width:36px;text-align:right;font-variant-numeric:tabular-nums">'
                f'{avg}%</div>'
                f'</div>'
            )

        perf_panel = pn.pane.HTML(
            f'<div class="fc"><div class="fc-title">Average Score by Topic</div>'
            f'<div style="padding:4px 0">{rows_html}</div></div>',
            sizing_mode="stretch_width",
        )
    else:
        perf_panel = pn.pane.HTML('<div class="fc-p">No quiz history yet.</div>')

    sched = get_revision_schedule(profile)
    revision_table = (
        pn.pane.HTML(
            _render_html_table(sched),
            sizing_mode="stretch_width",
        )
        if sched else pn.pane.HTML('<div class="fc-p">No revision items yet.</div>')
    )

    return pn.Column(
        pn.Row(back),
        pn.pane.HTML(
            f'<div style="font-size:1.4375rem;font-weight:700;{_T1};margin:8px 0 20px">'
            f'Progress — {profile.name}</div>'
        ),
        pn.Tabs(
            ("Curriculum",     curriculum_table),
            ("Performance",    perf_panel),
            ("Revision Queue", revision_table),
        ),
        sizing_mode="stretch_width",
    )


# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR  (compact, no emojis, nav at top)
# ════════════════════════════════════════════════════════════════════════════

def _sidebar() -> pn.viewable.Viewable:
    @pn.depends(STATE.param.learner, STATE.param.view)
    def _inner(learner, view):
        logo = pn.pane.HTML(
            f'<div style="'
            f'background:linear-gradient(145deg,#0f4c2a 0%,#166534 55%,#15803d 100%);'
            f'border-radius:16px;padding:15px 14px 13px;margin-bottom:2px;'
            f'position:relative;overflow:hidden;'
            f'box-shadow:0 6px 24px rgba(15,76,42,.32),0 1px 4px rgba(0,0,0,.18);">'

            # decorative glows
            f'<div style="position:absolute;top:-22px;right:-18px;width:72px;height:72px;'
            f'background:rgba(255,255,255,.07);border-radius:50%;pointer-events:none"></div>'
            f'<div style="position:absolute;bottom:-14px;left:18px;width:46px;height:46px;'
            f'background:rgba(255,255,255,.04);border-radius:50%;pointer-events:none"></div>'

            # icon + wordmark
            f'<div style="display:flex;align-items:center;gap:11px;margin-bottom:10px">'
            f'<div style="width:44px;height:44px;'
            f'background:#fff;border-radius:11px;'
            f'border:1.5px solid rgba(255,255,255,.3);'
            f'display:flex;align-items:center;justify-content:center;flex-shrink:0;'
            f'box-shadow:0 2px 8px rgba(0,0,0,.18);">'
            f'<img src="{_ANVIL_ICON}" class="anvil-icon" '
            f'style="width:30px;height:30px;object-fit:contain" alt="Forge" />'
            f'</div>'
            f'<div style="font-size:1.4375rem;font-weight:900;color:#fff;'
            f'letter-spacing:-.03em;line-height:1.1">Forge</div>'
            f'</div>'

            # tagline bar
            f'<div style="border-top:1px solid rgba(255,255,255,.13);padding-top:9px;'
            f'display:flex;align-items:center;gap:7px">'
            f'<div style="width:6px;height:6px;border-radius:50%;'
            f'background:#4ade80;box-shadow:0 0 6px rgba(74,222,128,.7);flex-shrink:0"></div>'
            f'<div style="font-size:.75rem;color:rgba(255,255,255,.82);font-weight:500;line-height:1.3">'
            f'AI Powered Learning Assistant</div>'
            f'</div>'

            f'</div>',
            margin=(0, 0, 12, 0),
        )

        def _nav(label: str, target: str):
            active = view == target
            b = pn.widgets.Button(
                name=label,
                stylesheets=_SS_NAV_ON if active else _SS_NAV,
                width=180, margin=(2, 0),
            )
            b.on_click(lambda e, t=target: _set_view(t))
            return b

        # Navigation always at top
        nav_section = pn.Column(
            _nav("Dashboard",     "dashboard"),
            _nav("Start Session", "session"),
            _nav("Progress",      "progress"),
            _nav("AI Coach",      "chat"),
            margin=(0, 0, 4, 0),
        )

        if not learner:
            return pn.Column(_TRANSITION_JS, logo, pn.layout.Divider(), nav_section)

        pct = int(len(learner.completed_topics) / max(len(learner.curriculum), 1) * 100)
        learner_html = (
            f'<div style="padding:12px 0;border-top:1.5px solid var(--b1);margin-top:6px">'
            f'<div style="{_T1};font-weight:600;font-size:.9375rem">{learner.name}</div>'
            f'<div style="{_T3};font-size:.8125rem;margin-top:2px">'
            f'{learner.goal[:40]}{"..." if len(learner.goal)>40 else ""}</div>'
            f'<div class="fprog-track" style="margin-top:8px">'
            f'<div class="fprog-fill" style="width:{pct}%"></div></div>'
            f'<div style="{_T3};font-size:.75rem;margin-top:3px">{pct}% complete</div>'
            f'</div>'
        )

        overdue    = get_overdue_revisions(learner.revision_queue)
        stats_html = (
            f'<div style="padding:10px 0;border-top:1.5px solid var(--b1)">'
            f'<div style="{_T3};font-size:.8125rem;margin-bottom:3px">Streak: <b style="{_T1}">{learner.streak_days} days</b></div>'
            f'<div style="{_T3};font-size:.8125rem;margin-bottom:3px">Sessions: <b style="{_T1}">{learner.session_count}</b></div>'
            + (f'<div style="color:var(--warn);font-size:.8125rem">{len(overdue)} revision(s) due</div>' if overdue else "")
            + '</div>'
        )

        switch_btn = pn.widgets.Button(
            name="Switch Learner", stylesheets=_SS_SECONDARY,
            width=180, margin=(8, 0, 0, 0),
        )
        switch_btn.on_click(lambda e: [setattr(STATE, "learner", None), _set_view("home")])

        return pn.Column(
            _TRANSITION_JS,
            logo,
            pn.layout.Divider(),
            nav_section,
            pn.pane.HTML(learner_html),
            pn.pane.HTML(stats_html),
            switch_btn,
        )

    return _inner


# ════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ════════════════════════════════════════════════════════════════════════════

@pn.depends(STATE.param.view, STATE.param.notice)
def _main_content(view: str, notice: str):
    renderers = {
        "home":       render_home,
        "onboarding": render_onboarding,
        "dashboard":  render_dashboard,
        "session":    render_session,
        "progress":   render_progress,
        "chat":       render_chat,
    }
    content = renderers.get(view, lambda: pn.pane.Markdown("Unknown view."))()
    # Page-entry animation wrapper — a fresh div on every view swap re-triggers the CSS animation
    anim_open  = pn.pane.HTML('<div class="forge-view-root">', width=0, height=0, margin=0)
    anim_close = pn.pane.HTML('</div>', width=0, height=0, margin=0)
    if not notice:
        return pn.Column(anim_open, content, anim_close, sizing_mode="stretch_width")
    banner = pn.pane.HTML(
        f'<div style="display:flex;align-items:center;gap:10px;'
        f'background:#fef9c3;border:1.5px solid #fde047;border-radius:10px;'
        f'padding:11px 16px;margin-bottom:16px;font-size:.9375rem;color:#713f12">'
        f'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ca8a04" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>'
        f'<line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
        f'<span>{notice}</span></div>',
        sizing_mode="stretch_width", margin=(0, 0, 0, 0),
    )
    return pn.Column(anim_open, banner, content, anim_close, sizing_mode="stretch_width")


# ════════════════════════════════════════════════════════════════════════════
# BOOT
# ════════════════════════════════════════════════════════════════════════════

def _init_view():
    STATE.learner = None
    STATE.view    = "home"


_init_view()

template = pn.template.BootstrapTemplate(
    title="Forge — AI Powered Learning Assistant",
    sidebar=[_sidebar()],
    main=[_main_content],
    header_background="#f7faf8",
    sidebar_width=210,
)

template.servable()
