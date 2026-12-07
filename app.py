"""
Customer churn predictor - Flask app for the ANN model (ANN.pkl).

Model facts (read from the file):
  * Keras 3.13.2 Sequential: 10 inputs -> Dense(8, relu) -> Dense(10, relu) -> Dense(1, sigmoid)
  * Binary output: probability of class 1

Files expected next to this app.py:
  * ANN.pkl      (required)  your trained model
  * scaler.pkl   (optional)  the scaler / preprocessor you fitted during training.
                             If you scaled your data before training (StandardScaler etc.),
                             you MUST upload it too, otherwise predictions will be wrong.
  * ann_weights.npz (optional) lightweight copy of the weights (see export_weights.py).
                             If present, the app runs on NumPy only and never imports
                             TensorFlow: ~100 MB of RAM instead of ~650 MB (fits Render free tier).

IMPORTANT: the FEATURES list below must match, in the same ORDER, the columns the model
was trained on. I assumed the common 10-column bank-churn layout. Edit names, labels,
ranges and encodings to match your own dataset.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import logging
import pickle
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template_string, request

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("churn-app")

BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------
# 1. Page text and model settings  (edit freely)
# --------------------------------------------------------------------------------------
APP_TITLE = "Customer churn predictor"
APP_SUBTITLE = "Enter a customer's details to estimate how likely they are to leave."
POSITIVE_LABEL = "Likely to leave"      # model output >= threshold (class 1)
NEGATIVE_LABEL = "Likely to stay"       # model output <  threshold (class 0)
THRESHOLD = 0.5

# --------------------------------------------------------------------------------------
# 2. Input features - ORDER MUST MATCH TRAINING COLUMNS
#    type "number": slider + number box   |   type "choice": pill buttons
#    For "choice", `value` is the number that was fed to the model during training.
# --------------------------------------------------------------------------------------
FEATURES = [
    # ---- Who they are
    {"name": "Geography", "label": "Country", "type": "choice", "group": "Who they are",
     "default": 0,
     "options": [{"label": "France", "value": 0},
                 {"label": "Germany", "value": 1},
                 {"label": "Spain", "value": 2}]},
    {"name": "Gender", "label": "Gender", "type": "choice", "group": "Who they are",
     "default": 0,
     "options": [{"label": "Female", "value": 0}, {"label": "Male", "value": 1}]},
    {"name": "Age", "label": "Age", "type": "number", "group": "Who they are",
     "min": 18, "max": 92, "step": 1, "default": 38, "suffix": "years"},

    # ---- Their money
    {"name": "CreditScore", "label": "Credit score", "type": "number", "group": "Their money",
     "min": 300, "max": 850, "step": 1, "default": 650},
    {"name": "Balance", "label": "Account balance", "type": "number", "group": "Their money",
     "min": 0, "max": 250000, "step": 500, "default": 75000},
    {"name": "EstimatedSalary", "label": "Estimated salary", "type": "number", "group": "Their money",
     "min": 0, "max": 200000, "step": 500, "default": 100000},

    # ---- Their relationship with the bank
    {"name": "Tenure", "label": "Years as a customer", "type": "number",
     "group": "Their relationship", "min": 0, "max": 10, "step": 1, "default": 5, "suffix": "years"},
    {"name": "NumOfProducts", "label": "Products held", "type": "choice",
     "group": "Their relationship", "default": 1,
     "options": [{"label": "1", "value": 1}, {"label": "2", "value": 2},
                 {"label": "3", "value": 3}, {"label": "4", "value": 4}]},
    {"name": "HasCrCard", "label": "Has a credit card", "type": "choice",
     "group": "Their relationship", "default": 1,
     "options": [{"label": "Yes", "value": 1}, {"label": "No", "value": 0}]},
    {"name": "IsActiveMember", "label": "Active member", "type": "choice",
     "group": "Their relationship", "default": 1,
     "options": [{"label": "Yes", "value": 1}, {"label": "No", "value": 0}]},
]

# --------------------------------------------------------------------------------------
# 3. Load model (and optional scaler) once, when the server starts
# --------------------------------------------------------------------------------------
# File names - keep these files in the SAME folder as app.py
MODEL_FILE = "ANN.pkl"             # your trained Keras model (required in full mode)
SCALER_FILE = "scaler.pkl"         # optional: scaler fitted during training
WEIGHTS_FILE = "ann_weights.npz"   # optional: lightweight weights (NumPy mode, no TensorFlow)


def _path(name):
    p = BASE_DIR / name
    return p if p.exists() else None


MODEL_PATH = _path(MODEL_FILE)
SCALER_PATH = _path(SCALER_FILE)
WEIGHTS_PATH = _path(WEIGHTS_FILE)

if WEIGHTS_PATH is not None:
    # ---- Lightweight mode: pure NumPy forward pass, no TensorFlow needed -------------
    _w = np.load(WEIGHTS_PATH, allow_pickle=False)
    _layers = []
    for i, act in enumerate(_w["activations"].tolist()):
        _layers.append((_w[f"W{i}"], _w[f"b{i}"], act))
    _ACTS = {
        "relu": lambda z: np.maximum(z, 0.0),
        "sigmoid": lambda z: 1.0 / (1.0 + np.exp(-z)),
        "tanh": np.tanh,
        "linear": lambda z: z,
    }

    def score(x):
        a = x.astype("float64")
        for W, b, act in _layers:
            a = _ACTS[act](a @ W + b)
        return float(a[0][0])

    log.info("Running in NumPy mode using %s", WEIGHTS_PATH.name)
else:
    # ---- Full mode: unpickle the Keras model from ANN.pkl ----------------------------
    if MODEL_PATH is None:
        raise FileNotFoundError(f"{MODEL_FILE} not found next to app.py (or add {WEIGHTS_FILE}).")
    with open(MODEL_PATH, "rb") as fh:
        model = pickle.load(fh)
    model(np.zeros((1, len(FEATURES)), dtype="float32"), training=False)  # warm-up

    def score(x):
        return float(np.asarray(model(x, training=False))[0][0])

    log.info("Loaded Keras model from %s", MODEL_PATH.name)

scaler = None
if SCALER_PATH is not None:
    with open(SCALER_PATH, "rb") as fh:
        scaler = pickle.load(fh)
    log.info("Loaded scaler from %s", SCALER_PATH.name)
else:
    log.warning("No scaler.pkl found - inputs go to the model unscaled.")

# --------------------------------------------------------------------------------------
# 4. Flask app
# --------------------------------------------------------------------------------------
app = Flask(__name__)


def _group_features():
    groups = {}
    for f in FEATURES:
        groups.setdefault(f["group"], []).append(f)
    return list(groups.items())


def _parse(payload):
    """Validate the JSON body and return a (1, n_features) float32 array."""
    if not isinstance(payload, dict):
        raise ValueError("Send the form values as a JSON object.")
    row = []
    for f in FEATURES:
        raw = payload.get(f["name"])
        if raw is None or raw == "":
            raise ValueError(f"{f['label']} is required.")
        try:
            val = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{f['label']} must be a number.")
        if not np.isfinite(val):
            raise ValueError(f"{f['label']} must be a finite number.")
        if f["type"] == "number" and not (f["min"] <= val <= f["max"]):
            raise ValueError(f"{f['label']} must be between {f['min']} and {f['max']}.")
        if f["type"] == "choice" and val not in [o["value"] for o in f["options"]]:
            raise ValueError(f"Choose a valid option for {f['label']}.")
        row.append(val)
    return np.array([row], dtype="float32")


@app.get("/")
def index():
    return render_template_string(
        PAGE,
        title=APP_TITLE,
        subtitle=APP_SUBTITLE,
        groups=_group_features(),
        n_features=len(FEATURES),
        scaled=scaler is not None,
        threshold=THRESHOLD,
    )


@app.post("/predict")
def predict():
    try:
        x = _parse(request.get_json(silent=True))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    try:
        if scaler is not None:
            x = np.asarray(scaler.transform(x), dtype="float32")
        prob = score(x)
    except Exception:  # pragma: no cover
        log.exception("Prediction failed")
        return jsonify(error="The model could not score this input. Check the server logs."), 500

    is_positive = prob >= THRESHOLD
    tier = "low" if prob < 0.35 else "medium" if prob < 0.65 else "high"
    return jsonify(
        probability=prob,
        percent=round(prob * 100, 1),
        label=POSITIVE_LABEL if is_positive else NEGATIVE_LABEL,
        positive=is_positive,
        tier=tier,
        threshold=THRESHOLD,
    )


@app.get("/health")
def health():
    return jsonify(status="ok", scaler_loaded=scaler is not None)


# --------------------------------------------------------------------------------------
# 5. HTML / CSS / JS (kept inside app.py as requested)
# --------------------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --ink:#0f1e2e;          /* deep navy */
  --ink-2:#18304a;
  --mist:#e9f0f0;         /* page background */
  --card:#ffffff;
  --line:#d5e0e0;
  --text:#14212e;
  --muted:#5b6b78;
  --teal:#0f766e;
  --teal-soft:#d7efec;
  --amber:#f5b544;
  --coral:#ef6a4c;
  --mint:#34d3bd;
  --on-ink:#eaf2f4;
  --on-ink-muted:#9db2c2;
  --display:"Bricolage Grotesque","Trebuchet MS",system-ui,sans-serif;
  --body:"Instrument Sans",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{
  margin:0;background:var(--mist);color:var(--text);
  font:400 16px/1.55 var(--body);
  padding:clamp(20px,4vw,48px) clamp(16px,4vw,40px) 40px;
}
.wrap{max-width:1120px;margin:0 auto}

/* ---------- header ---------- */
header{display:flex;gap:18px;align-items:flex-start;margin-bottom:32px}
.mark{flex:none;width:52px;height:52px;border-radius:16px;background:var(--ink);display:grid;place-items:center}
h1{
  margin:0 0 6px;font:700 clamp(30px,4.6vw,46px)/1.05 var(--display);
  letter-spacing:-.02em;color:var(--ink);
}
header p{margin:0;color:var(--muted);max-width:52ch}

/* ---------- layout ---------- */
main{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:28px;align-items:start}

/* ---------- form ---------- */
form{display:grid;gap:20px}
.group{background:var(--card);border-radius:20px;padding:26px 28px 28px;border:1px solid var(--line)}
.group h2{margin:0 0 20px;font:700 20px/1.2 var(--display);color:var(--ink);letter-spacing:-.01em}
.fields{display:grid;gap:24px}
.field{border:0;margin:0;padding:0;min-width:0}
.field-head{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:10px}
label,legend{font-weight:600;font-size:15px;color:var(--text);padding:0}
legend{margin-bottom:10px;float:left;width:100%}
legend + *{clear:both}

/* number box */
.num{display:inline-flex;align-items:center;gap:6px;background:var(--mist);border:1.5px solid transparent;border-radius:10px;padding:4px 10px}
.num:focus-within{border-color:var(--teal);background:#fff}
.num input{
  width:7.5ch;border:0;background:transparent;font:600 15px var(--body);color:var(--ink);
  text-align:right;outline:0;-moz-appearance:textfield;appearance:textfield;padding:2px 0;
}
.num input::-webkit-outer-spin-button,.num input::-webkit-inner-spin-button{-webkit-appearance:none;margin:0}
.num small{color:var(--muted);font-size:13px}

/* slider */
input[type=range]{
  -webkit-appearance:none;appearance:none;width:100%;height:8px;border-radius:999px;margin:6px 0;
  background:linear-gradient(to right,var(--teal) var(--pct,50%),var(--line) var(--pct,50%));
  outline:0;cursor:pointer;
}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;width:22px;height:22px;border-radius:50%;background:#fff;
  border:5px solid var(--teal);box-shadow:0 1px 4px rgba(15,30,46,.3);
}
input[type=range]::-moz-range-thumb{
  width:12px;height:12px;border-radius:50%;background:#fff;border:5px solid var(--teal);
}
input[type=range]:focus-visible::-webkit-slider-thumb{outline:3px solid var(--amber);outline-offset:2px}
input[type=range]:focus-visible::-moz-range-thumb{outline:3px solid var(--amber);outline-offset:2px}
.scale{display:flex;justify-content:space-between;color:var(--muted);font-size:12.5px;margin-top:2px}

/* pills */
.seg{display:flex;flex-wrap:wrap;gap:8px}
.seg label{position:relative;cursor:pointer;font-weight:500}
.seg input{position:absolute;opacity:0;inset:0;margin:0;cursor:pointer}
.seg span{
  display:inline-block;min-width:64px;text-align:center;padding:9px 18px;border-radius:999px;
  border:1.5px solid var(--line);background:#fff;color:var(--text);font-size:15px;
  transition:background .15s,border-color .15s,color .15s;
}
.seg label:hover span{border-color:var(--teal)}
.seg input:checked + span{background:var(--teal);border-color:var(--teal);color:#fff;font-weight:600}
.seg input:focus-visible + span{outline:3px solid var(--amber);outline-offset:2px}

/* actions */
.actions{display:flex;gap:12px;flex-wrap:wrap}
button{font:600 16px var(--body);border-radius:14px;padding:15px 26px;cursor:pointer;border:0}
button:focus-visible{outline:3px solid var(--amber);outline-offset:3px}
.primary{background:var(--ink);color:#fff;flex:1 1 220px;transition:background .15s}
.primary:hover{background:var(--ink-2)}
.primary[disabled]{opacity:.7;cursor:progress}
.ghost{background:transparent;color:var(--ink);border:1.5px solid var(--ink)}
.ghost:hover{background:rgba(15,30,46,.06)}

/* ---------- result panel ---------- */
aside{
  position:sticky;top:24px;background:var(--ink);color:var(--on-ink);
  border-radius:28px;padding:30px 28px 28px;overflow:hidden;
}
aside h2{margin:0 0 4px;font:700 18px/1.2 var(--display);color:var(--on-ink-muted);letter-spacing:0}
.gauge{display:block;width:100%;height:auto;margin:6px 0 0}
.track{stroke:rgba(255,255,255,.12)}
.arc{transition:stroke-dashoffset 1.1s cubic-bezier(.2,.8,.2,1)}
.pct{font:700 36px var(--display);fill:#fff;letter-spacing:-.02em}
.pct-sub{font:500 12.5px var(--body);fill:var(--on-ink-muted)}
.verdict{margin:14px 0 6px;font:700 28px/1.1 var(--display);letter-spacing:-.015em;color:#fff}
.note{margin:0 0 20px;color:var(--on-ink-muted);font-size:15px}
.chip{
  display:inline-block;padding:4px 12px;border-radius:999px;font-size:13px;font-weight:600;
  margin-bottom:10px;background:rgba(255,255,255,.1);color:var(--on-ink);
}
.chip.low{background:rgba(52,211,189,.18);color:var(--mint)}
.chip.medium{background:rgba(245,181,68,.18);color:var(--amber)}
.chip.high{background:rgba(239,106,76,.2);color:#ff9d85}
dl{margin:0;padding-top:16px;border-top:1px solid rgba(255,255,255,.12);display:grid;grid-template-columns:auto auto;gap:6px 12px;font-size:13.5px}
dt{color:var(--on-ink-muted)}
dd{margin:0;text-align:right;font-weight:600;font-variant-numeric:tabular-nums}
.error{
  margin:14px 0 0;padding:12px 14px;border-radius:12px;background:rgba(239,106,76,.16);color:#ffb7a6;font-size:14.5px
}
.warn{
  margin:18px 0 0;padding:12px 14px;border-radius:12px;background:rgba(245,181,68,.12);color:#f3d28f;font-size:13.5px
}
[hidden]{display:none !important}

/* ---------- responsive ---------- */
@media (max-width:900px){
  main{grid-template-columns:1fr}
  aside{position:static}
}
@media (max-width:520px){
  .group{padding:22px 18px}
  header{flex-direction:column;gap:14px}
  .actions button{flex:1 1 100%}
}
@media (prefers-reduced-motion:reduce){
  .arc,.seg span,.primary{transition:none}
}
</style>
</head>
<body>
<div class="wrap">

  <header>
    <div class="mark" aria-hidden="true">
      <svg width="28" height="28" viewBox="0 0 28 28" fill="none">
        <path d="M4 20a10 10 0 0 1 20 0" stroke="#34d3bd" stroke-width="3" stroke-linecap="round"/>
        <path d="M14 20l5-7" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
        <circle cx="14" cy="20" r="2.4" fill="#fff"/>
      </svg>
    </div>
    <div>
      <h1>{{ title }}</h1>
      <p>{{ subtitle }}</p>
    </div>
  </header>

  <main>
    <form id="form" autocomplete="off" novalidate>
      {% for gname, feats in groups %}
      <section class="group">
        <h2>{{ gname }}</h2>
        <div class="fields">
          {% for f in feats %}
            {% if f.type == 'number' %}
            <div class="field">
              <div class="field-head">
                <label for="n-{{ f.name }}">{{ f.label }}</label>
                <span class="num">
                  <input type="number" id="n-{{ f.name }}" name="{{ f.name }}" inputmode="decimal"
                         min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}" value="{{ f.default }}">
                  {% if f.suffix %}<small>{{ f.suffix }}</small>{% endif %}
                </span>
              </div>
              <input type="range" data-for="n-{{ f.name }}" aria-label="{{ f.label }} slider"
                     min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}" value="{{ f.default }}">
              <div class="scale"><span>{{ '{:,}'.format(f.min) }}</span><span>{{ '{:,}'.format(f.max) }}</span></div>
            </div>
            {% else %}
            <fieldset class="field">
              <legend>{{ f.label }}</legend>
              <div class="seg">
                {% for o in f.options %}
                <label>
                  <input type="radio" name="{{ f.name }}" value="{{ o.value }}" {% if o.value == f.default %}checked{% endif %}>
                  <span>{{ o.label }}</span>
                </label>
                {% endfor %}
              </div>
            </fieldset>
            {% endif %}
          {% endfor %}
        </div>
      </section>
      {% endfor %}

      <div class="actions">
        <button type="submit" class="primary" id="go">Predict churn risk</button>
        <button type="reset" class="ghost">Reset form</button>
      </div>
    </form>

    <aside aria-labelledby="res-h">
      <h2 id="res-h">Churn risk</h2>

      <svg class="gauge" viewBox="0 0 240 142" role="img" aria-label="Churn probability gauge">
        <defs>
          <linearGradient id="grad" gradientUnits="userSpaceOnUse" x1="20" y1="0" x2="220" y2="0">
            <stop offset="0" stop-color="#34d3bd"/>
            <stop offset=".55" stop-color="#f5b544"/>
            <stop offset="1" stop-color="#ef6a4c"/>
          </linearGradient>
        </defs>
        <path class="track" d="M20 120 A100 100 0 0 1 220 120" fill="none" stroke-width="18" stroke-linecap="round" pathLength="100"/>
        <path id="arc" class="arc" d="M20 120 A100 100 0 0 1 220 120" fill="none" stroke="url(#grad)"
              stroke-width="18" stroke-linecap="round" pathLength="100" stroke-dasharray="100" stroke-dashoffset="100" style="opacity:0"/>
        <text id="pct" class="pct" x="120" y="108" text-anchor="middle">--</text>
        <text class="pct-sub" x="120" y="130" text-anchor="middle">chance of leaving</text>
      </svg>

      <div aria-live="polite">
        <div id="empty">
          <p class="verdict">No prediction yet</p>
          <p class="note">Fill in the customer profile and choose Predict churn risk.</p>
        </div>
        <div id="out" hidden>
          <span class="chip" id="chip"></span>
          <p class="verdict" id="verdict"></p>
          <p class="note" id="note"></p>
          <dl>
            <dt>Model output</dt><dd id="raw">-</dd>
            <dt>Decision threshold</dt><dd>{{ '%.2f'|format(threshold) }}</dd>
          </dl>
        </div>
        <p class="error" id="err" hidden role="alert"></p>
      </div>

      {% if not scaled %}
      <p class="warn">No scaler.pkl found, so inputs go to the model as typed. If you scaled the data when training, upload that scaler next to app.py.</p>
      {% endif %}
    </aside>
  </main>
</div>

<script>
(function () {
  var form = document.getElementById('form');
  var go = document.getElementById('go');
  var arc = document.getElementById('arc');
  var pctEl = document.getElementById('pct');
  var out = document.getElementById('out');
  var empty = document.getElementById('empty');
  var err = document.getElementById('err');

  /* keep sliders and number boxes in sync */
  function paint(r) {
    var min = +r.min, max = +r.max;
    r.style.setProperty('--pct', ((r.value - min) / (max - min) * 100) + '%');
  }
  document.querySelectorAll('input[type=range]').forEach(function (r) {
    var box = document.getElementById(r.dataset.for);
    paint(r);
    r.addEventListener('input', function () { box.value = r.value; paint(r); });
    box.addEventListener('input', function () {
      if (box.value !== '') { r.value = box.value; paint(r); }
    });
    box.addEventListener('change', function () {
      var v = parseFloat(box.value);
      if (isNaN(v)) v = +r.value;
      v = Math.min(+box.max, Math.max(+box.min, v));
      box.value = v; r.value = v; paint(r);
    });
  });

  form.addEventListener('reset', function () {
    setTimeout(function () {
      document.querySelectorAll('input[type=range]').forEach(function (r) {
        var box = document.getElementById(r.dataset.for);
        r.value = box.value; paint(r);
      });
      arc.style.strokeDashoffset = 100; arc.style.opacity = 0;
      pctEl.textContent = '--';
      out.hidden = true; empty.hidden = false; err.hidden = true;
    }, 0);
  });

  function showError(msg) {
    err.textContent = msg; err.hidden = false;
  }

  form.addEventListener('submit', function (e) {
    e.preventDefault();
    err.hidden = true;
    var payload = {};
    new FormData(form).forEach(function (v, k) { payload[k] = v; });

    go.disabled = true; go.textContent = 'Predicting...';
    fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    })
    .then(function (res) { return res.json().then(function (d) { return { ok: res.ok, d: d }; }); })
    .then(function (r) {
      if (!r.ok) { showError(r.d.error || 'Something went wrong.'); return; }
      var d = r.d;
      empty.hidden = true; out.hidden = false;
      arc.style.opacity = 1;
      arc.style.strokeDashoffset = 100 - Math.max(0, Math.min(100, d.percent));
      pctEl.textContent = d.percent.toFixed(1) + '%';
      document.getElementById('verdict').textContent = d.label;
      document.getElementById('raw').textContent = d.probability.toFixed(4);
      var chip = document.getElementById('chip');
      chip.className = 'chip ' + d.tier;
      chip.textContent = { low: 'Low risk', medium: 'Moderate risk', high: 'High risk' }[d.tier];
      document.getElementById('note').textContent = {
        low: 'This customer looks settled. No action needed right now.',
        medium: 'Signals are mixed. This customer is worth keeping an eye on.',
        high: 'This customer shows strong signs of leaving. Consider reaching out soon.'
      }[d.tier];
      if (window.matchMedia('(max-width:900px)').matches) {
        document.getElementById('res-h').scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    })
    .catch(function () { showError('Could not reach the server. Check your connection and try again.'); })
    .finally(function () { go.disabled = false; go.textContent = 'Predict churn risk'; });
  });
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
