
# PRAB v33 — CUH Neurosurgery
**Restored v20 behaviour** (concise, clean formatting) + header/logo styling, with a strict hard filter for Missing Info.

- Initial phase: **summary only**, no triage/plan. Missing info appears **only** if engine triggers (infection / CES / operative). Benign SDH guard suppresses prompts.
- Final phase: summary + **Triage Status – 🔴/🟠/🟢** + concise plan (neutral language). Guaranteed blank line before triage.
- Age+Sex forced on first line.

## Run
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
