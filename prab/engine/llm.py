
import os, re
from typing import Dict, Any
from openai import OpenAI

# --- Tunables ---
DEBUG = False

def _dbg(x):
    if DEBUG:
        print("[PRAB v33 DEBUG]", x)

def _sanitize_key(k: str) -> str:
    if not k: return ""
    for z in ["\u200b","\u200c","\u200d","\ufeff"]:
        k = k.replace(z,"")
    return "".join(ch for ch in k if ord(ch) < 128).strip()

def _client(api_key: str) -> OpenAI:
    return OpenAI(api_key=_sanitize_key(api_key))

SYSTEM_PROMPT = """
You are PR.A.B — a registrar-grade neurosurgical triage assistant for CUH.
Use this structure:

- Age + Sex first line (e.g., 68M).
- Presenting complaint + duration
- PMH
- MH (neurosurgically relevant only)
- SH (functional baseline)
- O/e
- Imaging summary (≤2 lines: key finding + key negatives)

(Insert one blank line here.)

Then EITHER:
- **Missing Information Required** (ONLY if engine triggers), OR
- **Triage Status – <icon>** and **Plan** (when the information is sufficient).

Keep concise and neutral (no protocol names or definitive operative instructions).
"""

# --- Helpers ---
def _t(x: str) -> str:
    return (x or "").lower()

def _normalize_newlines(s: str) -> str:
    return s.replace("\\\\n", "\n").replace("\\r\\n", "\n").replace("\\n", "\n")

def _age_sex_first_line(src: str) -> str:
    tl = _t(src)
    m = re.search(r'(?<!\d)(\d{1,3})\s*([mf])\b', tl)
    if m:
        return f"{m.group(1)}{m.group(2).upper()}"
    m = re.search(r'\b(age[:\s]+)?(\d{1,3})\b', tl)
    if m:
        return f"Age {m.group(2)}"
    return "Age Not provided"

def _force_age_sex(text: str, ref: str) -> str:
    lines = [ln for ln in text.split("\n")]
    while lines and lines[0].strip() == "":
        lines.pop(0)
    first = _age_sex_first_line(ref)
    if not lines:
        return first
    if not re.match(r'^\d{1,3}[MF]$', lines[0]):
        lines[0] = first
    return "\n".join(lines)

def _imaging_blankline(text: str) -> str:
    # Ensure exactly one blank line after "Imaging summary"
    lines = text.split("\n")
    out = []
    for i, ln in enumerate(lines):
        out.append(ln)
        if re.match(r'(?i)^imaging summary', ln.strip()):
            # Insert a blank line if next non-empty line isn't blank already
            if i+1 < len(lines) and lines[i+1].strip() != "":
                out.append("")
    res = "\n".join(out)
    # compress triple breaks
    res = re.sub(r"\n{3,}", "\n\n", res)
    return res

def _strip_model_missing(text: str) -> str:
    # Remove any 'Missing Information Required' block regardless of content
    return re.sub(r'(?is)\n*\s*Missing Information Required:.*$', "", text).strip()

# --- Triggers ---
def _negated(span_before: str) -> bool:
    # detect "no / not / denies / without / afebrile / no associated" within 50 chars
    return bool(re.search(r'(no|not|denies|without|afebrile|no\s+associated)\b', span_before[-50:] or ""))

def _pos(text: str, pat: str) -> bool:
    tl = _t(text)
    for m in re.finditer(pat, tl):
        before = tl[max(0, m.start()-60):m.start()]
        if not _negated(before):
            return True
    return False

def _is_benign_sdh(text: str) -> bool:
    tl = _t(text)
    if not (("sdh" in tl) or ("subdural" in tl)):
        return False
    size_ok = any(re.search(p, tl) for p in [
        r"(?:up to|≤|<=)\s*(5|6)\s*mm",
        r"no\s+more\s+than\s*(5|6)\s*mm",
        r"measur(?:es|ing)\s*(?:no\s+more\s+than\s*)?(5|6)\s*mm"
    ])
    benign = ("no midline shift" in tl) or ("no mass effect" in tl) or ("no significant mass effect" in tl)
    gcs_ok = ("gcs 15" in tl) or ("gcs 15/15" in tl) or ("e4, v5, m6" in tl) or ("e4 v5 m6" in tl)
    return size_ok and benign and gcs_ok

def _infection_trigger(text: str) -> bool:
    pats = [
        r"fever|pyrexia|febrile",
        r"purulent|pus|discharge",
        r"abscess|empyema|collection",
        r"wound\s+infection|dehiscence|sinus\s+to\s+skin",
        r"meropenem|vancomycin|linezolid|piperacillin|tazobactam",
    ]
    return any(_pos(text, p) for p in pats)

def _ces_trigger(text: str) -> bool:
    pats = [
        r"urinary\s+retention",
        r"\bpvr\b|post-void|postvoid",
        r"saddle\s+(anaesthesia|anesthesia|numbness)",
        r"(reduced|flaccid)\s+anal\s+tone",
        r"faecal\s+incontinence|fecal\s+incontinence",
        r"bilateral\s+sciatica|progressive\s+bilateral\s+leg\s+neurology",
    ]
    return any(_pos(text, p) for p in pats)

def _operative_trigger(text: str) -> bool:
    if _is_benign_sdh(text):
        return False
    pats = [
        r"midline\s+shift",
        r"mass\s+effect",
        r"herniation|uncal|tonsillar",
        r"hydrocephalus|dilated\s+ventricles",
        r"decline\s+in\s+gcs|drop\s+in\s+gcs",
        r"compressed\s+basal\s+cisterns|effaced|sulcal\s+effacement",
    ]
    return any(_pos(text, p) for p in pats)

def _missing_list(text: str):
    # Early benign SDH guard
    if _is_benign_sdh(text):
        _dbg("Benign SDH guard active; no missing prompts.")
        return []

    items = []
    trig = False
    if _infection_trigger(text):
        trig = True
        items += [
            "CRP, WCC, temperature.",
            "Recent infections and blood cultures (if relevant).",
            "Wound status (if post-op): dehiscence, discharge, sinus to skin.",
            "Immunosuppression status and antibiotics already given (drug, dose, time).",
        ]
    if _ces_trigger(text):
        trig = True
        items += [
            "Post-void residual bladder scan.",
            "Saddle anaesthesia, anal tone, and S2–S4 sensation.",
        ]
    if _operative_trigger(text):
        trig = True
        items += [
            "FBC (Hb, WCC, platelets).",
            "Coagulation (PT, APTT, INR).",
            "U&E (Na, K+, Creatinine/eGFR).",
            "Group & Save / Crossmatch.",
            "Last dose/time of any anticoagulant/antiplatelet.",
        ]

    # Deduplicate while preserving order
    seen = set(); out = []
    for x in items:
        if x not in seen:
            out.append(x); seen.add(x)
    _dbg({"infection": _infection_trigger(text), "ces": _ces_trigger(text), "operative": _operative_trigger(text), "len": len(out)})
    return out

# --- LLM Calls ---
def _call_llm(api_key: str, role_user_prompt: str) -> str:
    client = _client(api_key)
    resp = client.responses.create(
        model="gpt-5",
        input=[
            {"role":"system","content": SYSTEM_PROMPT},
            {"role":"user","content": role_user_prompt}
        ],
    )
    return resp.output_text

def initial_phase_llm(api_key: str, referral_text: str) -> Dict[str, Any]:
    prompt = (
        f"Referral text:\n{referral_text}\n\n"
        "Task: Produce the SUMMARY only.\n"
        "- Do NOT include any 'Missing Information', 'Plan', or 'Triage' sections.\n"
        "- Keep 'Imaging summary' ≤2 lines (key finding + key negatives). Keep concise."
    )
    raw = _call_llm(api_key, prompt)
    raw = _normalize_newlines(raw)
    raw = _force_age_sex(raw, referral_text)
    raw = _imaging_blankline(raw)

    gaps = _missing_list(referral_text)
    if gaps:
        # Hard show only our engine-computed missing list (strip any model-added ones)
        summary_only = _strip_model_missing(raw)
        miss = "**Missing Information Required:**\n" + "\n".join(f"- {x}" for x in gaps)
        out = (summary_only.strip() + "\n\n" + miss + "\n").strip()
        return {"text": out, "missing_triggered": True}
    else:
        # Hard strip any model-added missing-info
        out = _strip_model_missing(raw).strip() + "\n\n_Core information present. Ready to generate triage and plan._\n"
        return {"text": out, "missing_triggered": False}

def final_phase_llm(api_key: str, referral_text: str, referrer_update: str) -> str:
    # If still missing, return initial again
    combined = (referral_text or "") + "\n" + (referrer_update or "")
    if _missing_list(combined):
        init = initial_phase_llm(api_key, combined)
        return init["text"]

    prompt = (
        f"Referral text (complete):\n{combined}\n\n"
        "Task: Produce SUMMARY + 'Triage Status – <icon>' + concise PLAN (neutral template phrasing).\n"
        "- Keep imaging ≤2 lines and insert a blank line before the triage line."
    )
    raw = _call_llm(api_key, prompt)
    raw = _normalize_newlines(raw)
    raw = _force_age_sex(raw, combined)
    raw = _imaging_blankline(raw)

    # Ensure triage line exists and is last block after a blank line
    lines = [ln for ln in raw.split("\n") if ln is not None]
    triage_icon = None
    new_lines = []
    for ln in lines:
        if "Triage" in ln or "triage" in ln:
            # capture icon if present
            if "🔴" in ln: triage_icon = "🔴"
            elif "🟠" in ln: triage_icon = "🟠"
            elif "🟢" in ln: triage_icon = "🟢"
            continue
        new_lines.append(ln)
    if triage_icon:
        new_lines.append("")
        new_lines.append(f"Triage Status – {triage_icon}")
    return "\n".join(new_lines).strip()
