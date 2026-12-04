"""
ANN Predictor - Flask app (single file, HTML included)
Model: Keras Sequential (10 -> 8 -> 10 -> 1 sigmoid), stored in a pickle.

NO TensorFlow needed: the weights are read straight out of the pickle (safely,
without executing it) and the network runs in plain NumPy. This avoids version
mismatch errors and out-of-memory crashes on Render.

Run locally :  python app.py
On Render   :  gunicorn app:app --workers 1 --threads 2 --timeout 120 --bind 0.0.0.0:$PORT
"""
import io
import json
import os
import pickle
import pickletools
import zipfile

import h5py
import numpy as np
from flask import Flask, Response, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# 1. CONFIG  ->  edit this section if your features differ
# --------------------------------------------------------------------------
MODEL_FILE = os.environ.get("MODEL_FILE", "ANN_Pickle_file")   # your pickle file name
SCALER_FILE = os.environ.get("SCALER_FILE", "scaler.pkl")      # optional (StandardScaler etc.)
THRESHOLD = 0.5

# The model expects 10 inputs, in THIS exact order (must match your training data).
FEATURES = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure",
    "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]
GEOGRAPHY_MAP = {"France": 0, "Germany": 1, "Spain": 2}   # LabelEncoder (alphabetical)
GENDER_MAP = {"Female": 0, "Male": 1}


# --------------------------------------------------------------------------
# 2. LOAD MODEL (pure NumPy - no TensorFlow)
# --------------------------------------------------------------------------
def _find_file(name):
    """Look for the file next to app.py, then in the working directory."""
    for folder in (BASE_DIR, os.getcwd()):
        path = name if os.path.isabs(name) else os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return None


def _extract_keras_archive(pickle_path):
    """Find the embedded .keras zip inside the pickle WITHOUT unpickling it."""
    with open(pickle_path, "rb") as f:
        data = f.read()
    for opcode, arg, _ in pickletools.genops(data):
        if isinstance(arg, (bytes, bytearray)) and bytes(arg[:4]) == b"PK\x03\x04":
            return bytes(arg)
    raise ValueError("No Keras model archive found inside the pickle file")


def _dense_order(name):
    # h5 group names: dense, dense_1, dense_2 ...  -> sort by creation order
    tail = name.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def load_numpy_model(pickle_path):
    archive = zipfile.ZipFile(io.BytesIO(_extract_keras_archive(pickle_path)))
    config = json.loads(archive.read("config.json"))
    activations = [
        layer["config"].get("activation", "linear")
        for layer in config["config"]["layers"]
        if layer["class_name"] == "Dense"
    ]
    layers = []
    with h5py.File(io.BytesIO(archive.read("model.weights.h5")), "r") as h5:
        groups = sorted(h5["layers"].keys(), key=_dense_order)
        groups = [g for g in groups if "vars" in h5["layers"][g] and len(h5["layers"][g]["vars"]) >= 2]
        if len(groups) != len(activations):
            raise ValueError(f"Layer mismatch: {len(groups)} weight groups vs {len(activations)} Dense layers")
        for g, act in zip(groups, activations):
            v = h5["layers"][g]["vars"]
            layers.append((np.array(v["0"], dtype="float64"), np.array(v["1"], dtype="float64"), act))
    return layers


def _activate(z, name):
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    if name == "tanh":
        return np.tanh(z)
    if name == "softmax":
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    return z  # linear


def forward(layers, x):
    for w, b, act in layers:
        x = _activate(x @ w + b, act)
    return x


LOAD_ERROR = None
layers = None
scaler = None

try:
    model_path = _find_file(MODEL_FILE)
    if model_path is None:
        raise FileNotFoundError(
            f"'{MODEL_FILE}' not found. Put it in the same folder as app.py. "
            f"Files here: {sorted(os.listdir(BASE_DIR))}"
        )
    layers = load_numpy_model(model_path)
    print(f"[info] model loaded from {model_path}")
except Exception as exc:
    LOAD_ERROR = f"{type(exc).__name__}: {exc}"
    print("[error] model load failed ->", LOAD_ERROR)

try:
    scaler_path = _find_file(SCALER_FILE)
    if scaler_path:
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        print("[info] scaler loaded")
except Exception as exc:  # e.g. scikit-learn missing
    print(f"[warn] could not load scaler: {exc}")

app = Flask(__name__)


# --------------------------------------------------------------------------
# 3. ROUTES
# --------------------------------------------------------------------------
@app.route("/")
def home():
    return Response(HTML_PAGE, mimetype="text/html")


@app.route("/health")
def health():
    return jsonify(status="ok" if layers else "error", model_loaded=layers is not None,
                   scaler_loaded=scaler is not None, error=LOAD_ERROR)


@app.route("/predict", methods=["POST"])
def predict():
    if layers is None:
        return jsonify(error=f"Model not loaded - {LOAD_ERROR}"), 500
    try:
        d = request.get_json(force=True)
        row = [
            float(d["CreditScore"]),
            GEOGRAPHY_MAP[d["Geography"]],
            GENDER_MAP[d["Gender"]],
            float(d["Age"]),
            float(d["Tenure"]),
            float(d["Balance"]),
            float(d["NumOfProducts"]),
            1.0 if d["HasCrCard"] else 0.0,
            1.0 if d["IsActiveMember"] else 0.0,
            float(d["EstimatedSalary"]),
        ]
        x = np.array([row], dtype="float64")
        if scaler is not None:
            x = np.asarray(scaler.transform(x), dtype="float64")

        prob = float(forward(layers, x)[0][0])
        positive = prob >= THRESHOLD
        return jsonify(
            probability=round(prob, 4),
            percent=round(prob * 100, 1),
            positive=positive,
            label="High risk of leaving" if positive else "Likely to stay",
            scaled=scaler is not None,
        )
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify(error=f"Invalid input: {exc}"), 400
    except Exception as exc:
        return jsonify(error=f"Prediction failed: {exc}"), 500


# --------------------------------------------------------------------------
# 4. FRONT-END (plain string, so CSS/JS braces never clash with Jinja)
# --------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neural Insight · ANN Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#070914; --card:rgba(255,255,255,.055); --stroke:rgba(255,255,255,.11);
  --text:#eef0ff; --muted:#9aa0c3; --a:#7c5cff; --b:#22d3ee; --good:#34d399; --bad:#fb7185;
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{
  font-family:'Inter',system-ui,sans-serif;color:var(--text);background:var(--bg);
  min-height:100vh;overflow-x:hidden;line-height:1.5;
}
/* animated background */
.orb{position:fixed;border-radius:50%;filter:blur(90px);opacity:.5;z-index:0;animation:float 18s ease-in-out infinite}
.o1{width:480px;height:480px;background:#5b3df5;top:-140px;left:-120px}
.o2{width:420px;height:420px;background:#0891b2;bottom:-120px;right:-100px;animation-delay:-6s}
.o3{width:300px;height:300px;background:#c026d3;top:45%;left:55%;opacity:.28;animation-delay:-11s}
@keyframes float{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(40px,-50px) scale(1.12)}}
body::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
  background-image:radial-gradient(rgba(255,255,255,.07) 1px,transparent 1px);background-size:28px 28px;
  mask-image:radial-gradient(ellipse at center,#000 30%,transparent 75%)}

.wrap{position:relative;z-index:1;max-width:1120px;margin:0 auto;padding:44px 22px 60px}
header{text-align:center;margin-bottom:38px}
.badge{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:99px;
  background:var(--card);border:1px solid var(--stroke);font-size:.78rem;color:var(--muted);backdrop-filter:blur(10px)}
.badge i{width:8px;height:8px;border-radius:50%;background:var(--good);box-shadow:0 0 10px var(--good);animation:pulse 2s infinite}
@keyframes pulse{50%{opacity:.35}}
h1{font-family:'Space Grotesk',sans-serif;font-size:clamp(2.2rem,5vw,3.6rem);font-weight:700;letter-spacing:-.03em;margin:18px 0 10px;line-height:1.08}
h1 span{background:linear-gradient(100deg,var(--a),var(--b));-webkit-background-clip:text;background-clip:text;color:transparent}
header p{color:var(--muted);max-width:560px;margin:0 auto}

.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:24px;align-items:start}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--stroke);border-radius:24px;padding:28px;
  backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);box-shadow:0 20px 60px rgba(0,0,0,.35)}
.card h2{font-family:'Space Grotesk',sans-serif;font-size:1.15rem;margin-bottom:20px;display:flex;align-items:center;gap:10px}
.card h2 .dot{width:30px;height:30px;border-radius:10px;display:grid;place-items:center;font-size:.95rem;
  background:linear-gradient(135deg,var(--a),var(--b))}

.fields{display:grid;grid-template-columns:1fr 1fr;gap:18px 20px}
@media(max-width:560px){.fields{grid-template-columns:1fr}}
.full{grid-column:1/-1}
label{display:flex;justify-content:space-between;font-size:.8rem;font-weight:500;color:var(--muted);margin-bottom:8px;letter-spacing:.02em}
label b{color:var(--text);font-family:'Space Grotesk',sans-serif;font-size:.95rem}
input[type=number],select{
  width:100%;padding:13px 15px;border-radius:14px;border:1px solid var(--stroke);background:rgba(255,255,255,.045);
  color:var(--text);font:inherit;outline:none;transition:.2s;appearance:none;-webkit-appearance:none}
select{background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8' fill='none' stroke='%239aa0c3' stroke-width='2'%3E%3Cpath d='M1 1l5 5 5-5'/%3E%3C/svg%3E");
  background-repeat:no-repeat;background-position:right 15px center;padding-right:38px}
select option{background:#14172b;color:var(--text)}
input:focus,select:focus{border-color:var(--a);box-shadow:0 0 0 4px rgba(124,92,255,.2);background:rgba(255,255,255,.07)}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:6px;border-radius:9px;outline:none;
  background:linear-gradient(90deg,var(--a) var(--p,50%),rgba(255,255,255,.12) var(--p,50%))}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:#fff;
  border:4px solid var(--a);cursor:pointer;box-shadow:0 2px 10px rgba(0,0,0,.4);transition:.15s}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.18)}
input[type=range]::-moz-range-thumb{width:14px;height:14px;border-radius:50%;background:#fff;border:4px solid var(--a);cursor:pointer}

.switch{display:flex;align-items:center;justify-content:space-between;padding:13px 15px;border-radius:14px;
  border:1px solid var(--stroke);background:rgba(255,255,255,.045);cursor:pointer;user-select:none;font-size:.9rem}
.switch input{display:none}
.track{width:44px;height:25px;border-radius:99px;background:rgba(255,255,255,.14);position:relative;transition:.25s;flex:none}
.track::after{content:"";position:absolute;top:3px;left:3px;width:19px;height:19px;border-radius:50%;background:#fff;transition:.25s}
.switch input:checked + .track{background:linear-gradient(90deg,var(--a),var(--b))}
.switch input:checked + .track::after{transform:translateX(19px)}

button.go{
  margin-top:26px;width:100%;padding:16px;border:0;border-radius:16px;cursor:pointer;color:#fff;
  font:600 1rem 'Space Grotesk',sans-serif;letter-spacing:.02em;
  background:linear-gradient(100deg,var(--a),#4f46e5 45%,var(--b));background-size:200% 100%;
  box-shadow:0 12px 30px rgba(124,92,255,.4);transition:.3s}
button.go:hover{background-position:100% 0;transform:translateY(-2px);box-shadow:0 16px 38px rgba(34,211,238,.35)}
button.go:disabled{opacity:.6;cursor:wait;transform:none}

/* result */
.result{position:sticky;top:20px;text-align:center}
.gauge{position:relative;width:230px;height:230px;margin:6px auto 18px}
.gauge svg{transform:rotate(-90deg);width:100%;height:100%}
.gauge .bg{stroke:rgba(255,255,255,.09)}
.gauge .fg{stroke:url(#g);stroke-linecap:round;transition:stroke-dashoffset 1.2s cubic-bezier(.2,.8,.2,1),stroke .4s}
.gauge .num{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.num strong{font-family:'Space Grotesk',sans-serif;font-size:3rem;letter-spacing:-.03em;line-height:1}
.num small{color:var(--muted);font-size:.78rem;margin-top:6px}
.verdict{display:inline-block;padding:9px 20px;border-radius:99px;font-weight:600;font-size:.95rem;
  background:rgba(255,255,255,.07);border:1px solid var(--stroke);transition:.4s}
.verdict.good{background:rgba(52,211,153,.14);border-color:rgba(52,211,153,.5);color:var(--good)}
.verdict.bad{background:rgba(251,113,133,.14);border-color:rgba(251,113,133,.5);color:var(--bad)}
.hint{color:var(--muted);font-size:.85rem;margin-top:16px;min-height:42px}
.err{color:var(--bad)}
.meta{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:22px}
.meta div{background:rgba(255,255,255,.04);border:1px solid var(--stroke);border-radius:14px;padding:12px 6px}
.meta b{display:block;font-family:'Space Grotesk',sans-serif;font-size:1.15rem}
.meta span{font-size:.7rem;color:var(--muted)}
footer{text-align:center;color:var(--muted);font-size:.78rem;margin-top:36px}
.pop{animation:pop .6s cubic-bezier(.2,.9,.3,1.3)}
@keyframes pop{0%{transform:scale(.9);opacity:.4}100%{transform:scale(1);opacity:1}}
</style>
</head>
<body>
<div class="orb o1"></div><div class="orb o2"></div><div class="orb o3"></div>

<div class="wrap">
  <header>
    <span class="badge"><i></i> Neural network online · Keras Sequential</span>
    <h1>Neural <span>Insight</span></h1>
    <p>Enter the details below and our artificial neural network will estimate the probability instantly.</p>
  </header>

  <div class="grid">
    <!-- FORM -->
    <form class="card" id="form" autocomplete="off">
      <h2><span class="dot">✦</span> Input features</h2>
      <div class="fields">

        <div class="full">
          <label for="CreditScore">Credit score <b id="v_CreditScore">650</b></label>
          <input type="range" id="CreditScore" min="300" max="900" value="650">
        </div>

        <div>
          <label for="Geography">Geography</label>
          <select id="Geography"><option>France</option><option>Germany</option><option>Spain</option></select>
        </div>
        <div>
          <label for="Gender">Gender</label>
          <select id="Gender"><option>Female</option><option>Male</option></select>
        </div>

        <div class="full">
          <label for="Age">Age <b id="v_Age">40</b></label>
          <input type="range" id="Age" min="18" max="92" value="40">
        </div>
        <div>
          <label for="Tenure">Tenure (years) <b id="v_Tenure">5</b></label>
          <input type="range" id="Tenure" min="0" max="10" value="5">
        </div>
        <div>
          <label for="NumOfProducts">Number of products <b id="v_NumOfProducts">1</b></label>
          <input type="range" id="NumOfProducts" min="1" max="4" value="1">
        </div>

        <div>
          <label for="Balance">Balance</label>
          <input type="number" id="Balance" min="0" step="0.01" value="60000">
        </div>
        <div>
          <label for="EstimatedSalary">Estimated salary</label>
          <input type="number" id="EstimatedSalary" min="0" step="0.01" value="50000">
        </div>

        <label class="switch"><span>Has credit card</span>
          <input type="checkbox" id="HasCrCard" checked><span class="track"></span></label>
        <label class="switch"><span>Active member</span>
          <input type="checkbox" id="IsActiveMember" checked><span class="track"></span></label>
      </div>
      <button class="go" id="btn" type="submit">Run prediction →</button>
    </form>

    <!-- RESULT -->
    <aside class="card result">
      <h2><span class="dot">◎</span> Prediction</h2>
      <div class="gauge">
        <svg viewBox="0 0 200 200">
          <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stop-color="#7c5cff"/><stop offset="1" stop-color="#22d3ee"/></linearGradient></defs>
          <circle class="bg" cx="100" cy="100" r="84" fill="none" stroke-width="14"/>
          <circle class="fg" id="ring" cx="100" cy="100" r="84" fill="none" stroke-width="14"
                  stroke-dasharray="527.8" stroke-dashoffset="527.8"/>
        </svg>
        <div class="num"><strong id="pct">--</strong><small>probability</small></div>
      </div>
      <span class="verdict" id="verdict">Awaiting input</span>
      <p class="hint" id="hint">Adjust the sliders and press <b>Run prediction</b>.</p>
      <div class="meta">
        <div><b>10</b><span>Inputs</span></div>
        <div><b>2</b><span>Hidden layers</span></div>
        <div><b>569</b><span>Parameters</span></div>
      </div>
    </aside>
  </div>
  <footer>Built with Flask · TensorFlow / Keras · Deployed on Render</footer>
</div>

<script>
const $ = id => document.getElementById(id);
const CIRC = 527.8;

// live slider labels + filled track
document.querySelectorAll('input[type=range]').forEach(r => {
  const paint = () => {
    $('v_' + r.id).textContent = r.value;
    r.style.setProperty('--p', ((r.value - r.min) / (r.max - r.min) * 100) + '%');
  };
  r.addEventListener('input', paint); paint();
});

function countUp(el, to) {
  const t0 = performance.now(), dur = 1100;
  (function step(t) {
    const k = Math.min((t - t0) / dur, 1), e = 1 - Math.pow(1 - k, 3);
    el.textContent = (to * e).toFixed(1) + '%';
    if (k < 1) requestAnimationFrame(step);
  })(t0);
}

$('form').addEventListener('submit', async e => {
  e.preventDefault();
  const btn = $('btn'); btn.disabled = true; btn.textContent = 'Analysing…';
  const body = {
    CreditScore: $('CreditScore').value, Geography: $('Geography').value, Gender: $('Gender').value,
    Age: $('Age').value, Tenure: $('Tenure').value, Balance: $('Balance').value || 0,
    NumOfProducts: $('NumOfProducts').value, HasCrCard: $('HasCrCard').checked,
    IsActiveMember: $('IsActiveMember').checked, EstimatedSalary: $('EstimatedSalary').value || 0
  };
  try {
    const res = await fetch('/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || 'Request failed');

    $('ring').style.strokeDashoffset = CIRC * (1 - d.probability);
    countUp($('pct'), d.percent);
    const v = $('verdict');
    v.textContent = d.label;
    v.className = 'verdict pop ' + (d.positive ? 'bad' : 'good');
    $('hint').className = 'hint';
    $('hint').textContent = d.positive
      ? 'The model sees a probability above 50%.'
      : 'The model sees a probability below 50%.';
    if (!d.scaled) $('hint').textContent += ' (No scaler loaded – inputs were sent unscaled.)';
  } catch (err) {
    $('hint').className = 'hint err';
    $('hint').textContent = err.message;
  } finally {
    btn.disabled = false; btn.textContent = 'Run prediction →';
  }
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
