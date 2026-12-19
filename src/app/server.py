from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Route

from src.config import CHECKPOINTS_DIR, PLOTS_DIR, RESULTS_DIR
from src.inference.predictor import PhishingInferencePipeline
from src.security.attachments import MAX_FILE_BYTES, MAX_FILES, extract_attachment_text

_PIPELINE_CACHE: dict[bool, PhishingInferencePipeline] = {}


def get_pipeline(use_int8: bool = False) -> PhishingInferencePipeline:
    if use_int8 not in _PIPELINE_CACHE:
        ckpt_path = CHECKPOINTS_DIR / "hybrid_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        _PIPELINE_CACHE[use_int8] = PhishingInferencePipeline(
            checkpoint_path=str(ckpt_path),
            quantized_int8=use_int8,
        )
    return _PIPELINE_CACHE[use_int8]


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PhishGuard Hybrid AI — Message &amp; URL Phishing Detector</title>
<style>
  :root {
    --bg: #080d18;
    --card: #111b2f;
    --card2: #121f35;
    --border: rgba(139, 167, 211, .2);
    --text: #edf4ff;
    --muted: #a8b8d0;
    --accent: #7867ff;
    --accent2: #42d8d0;
    --danger: #ef4444;
    --warn: #f59e0b;
    --safe: #10b981;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: Inter, Segoe UI, system-ui, -apple-system, sans-serif;
    background: radial-gradient(ellipse at 50% -15%, #25316a 0%, #10182b 38%, var(--bg) 75%);
    color: var(--text); min-height: 100vh;
  }
  .container { max-width: 980px; margin: 0 auto; padding: 40px 24px 64px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 16px; margin-bottom: 24px; border-bottom: 1px solid var(--border); padding-bottom: 18px;
  }
  .title h1 { margin: 0; font-size: clamp(1.9rem, 4vw, 2.6rem); letter-spacing: -0.04em; }
  .title p { margin: 8px 0 0; color: var(--muted); font-size: 1rem; line-height:1.55; max-width:680px; }
  .badge-pill {
    background: rgba(124, 92, 255, 0.16); border: 1px solid rgba(124, 92, 255, 0.45);
    color: #cbbdff; padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
  }
  .grid { display: grid; grid-template-columns: 1fr; gap: 20px; max-width:780px; margin:auto; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: linear-gradient(155deg, rgba(20,32,55,.98), rgba(13,21,37,.98)); border: 1px solid var(--border); border-radius: 20px;
    padding: clamp(20px, 4vw, 32px); box-shadow: 0 24px 70px rgba(0, 0, 0, .32);
  }
  .card h2 { margin: 0 0 14px; font-size: 1.35rem; color: #f3f6fc; letter-spacing:-.02em; }
  label { display: block; font-size: 0.83rem; color: var(--muted); margin: 12px 0 6px; font-weight: 600; }
  textarea, input[type="text"], input[type="number"] {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 11px 12px; font-size: 0.92rem; font-family: inherit;
    outline: none; transition: border-color 0.15s;
  }
  textarea:focus, input:focus { border-color: var(--accent); }
  input[type="file"] { width: 100%; color: var(--muted); margin-top: 6px; }
  .upload-box { margin-top: 22px; padding: 24px; border: 1px dashed rgba(66,216,208,.58); border-radius: 16px; background: linear-gradient(140deg, rgba(66,216,208,.07), rgba(120,103,255,.06)); }
  .upload-box label { margin-top: 0; color: var(--text); font-size:1rem; }
  .upload-help { margin-top: 6px; color: var(--muted); font-size: 0.78rem; }
  textarea { min-height: 135px; resize: vertical; line-height: 1.45; }
  .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-top: 14px; }
  .btn {
    background: linear-gradient(135deg, var(--accent), #5b3df5); color: #fff;
    border: none; border-radius: 10px; padding: 11px 20px; font-weight: 600;
    cursor: pointer; font-size: 0.92rem; transition: opacity 0.15s;
  }
  .btn:hover { opacity: 0.92; }
  .btn { border-radius:12px; padding:13px 21px; box-shadow:0 8px 22px rgba(92,80,230,.23); }
  .brand-mark { display:inline-grid; place-items:center; width:42px; height:42px; border-radius:13px; background:linear-gradient(135deg,#7567ff,#39c8cb); color:white; font-weight:900; margin-right:12px; vertical-align:middle; }
  @media(max-width:600px) { .container{padding:24px 14px 40px}.upload-box{padding:18px} }
  .btn:disabled { opacity: 0.5; cursor: wait; }
  .preset-btn {
    background: var(--card2); color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 0.78rem; cursor: pointer;
  }
  .preset-btn:hover { color: var(--text); border-color: var(--accent2); }
  .decision-box {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 16px; border-radius: 12px; background: var(--card2); border: 1px solid var(--border);
    margin-bottom: 16px;
  }
  .decision-tag {
    font-size: 1.2rem; font-weight: 800; padding: 6px 14px; border-radius: 8px;
  }
  .BLOCK { background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.5); }
  .WARNING { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.5); }
  .SAFE { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.5); }
  .meter { height: 12px; background: var(--bg); border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .meter-fill { height: 100%; transition: width 0.3s ease; }
  .gate-bar { display: flex; height: 12px; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); margin-top: 6px; }
  .gate-url { background: var(--accent2); }
  .gate-msg { background: var(--accent); }
  ul.signals { margin: 10px 0 0; padding-left: 18px; color: var(--muted); font-size: 0.87rem; line-height: 1.55; }
  .metrics-section { margin-top: 24px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 10px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  tr.highlight { background: rgba(124, 92, 255, 0.10); font-weight: 600; }
  .plots { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-top: 16px; }
  .plots img { width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #fff; }
  .online-report { margin-top: 16px; padding-top: 12px; border-top: 1px solid var(--border); }
  .online-item { padding: 9px 0; border-bottom: 1px solid var(--border); font-size: 0.84rem; }
  .online-item strong { color: var(--text); }
  .online-item span { color: var(--muted); }
  .verdict { padding:15px 16px; border-radius:12px; margin:14px 0 10px; border:1px solid var(--border); background:var(--card2); }
  .verdict-title { font-size:1.35rem; font-weight:850; letter-spacing:.02em; }
  .verdict-spam { color:#fca5a5; border-color:rgba(239,68,68,.55); background:rgba(127,29,29,.18); }
  .verdict-safe { color:#6ee7b7; border-color:rgba(16,185,129,.5); background:rgba(6,78,59,.18); }
  .verdict-review { color:#fcd34d; border-color:rgba(245,158,11,.5); background:rgba(120,53,15,.18); }
  .why-title { margin:12px 0 5px; font-weight:700; color:var(--text); }
  .why-list { margin:0; padding-left:20px; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="title">
      <h1><span class="brand-mark">M</span>MailShield</h1>
      <p>Check an email for scams and phishing. Upload a PDF or screenshot to get a clear verdict and the reasons behind it.</p>
    </div>
    <div class="badge-pill" id="modelStatus">Loading model status...</div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Email spam check</h2>
      <p style="margin:0;color:var(--muted);font-size:0.88rem;line-height:1.5;">Upload an email as a PDF or screenshot. We extract its text and links, then check it for spam and phishing signs.</p>
      <div class="upload-box">
        <label for="attachmentInput">Email file (PDF or image)</label>
        <input id="attachmentInput" type="file" accept=".pdf,application/pdf,.png,.jpg,.jpeg,.webp,image/*" />
        <div class="upload-help">PDF, PNG, JPG, or WEBP. Maximum 10 MB.</div>
        <div id="attachmentStatus" style="color:var(--muted);font-size:0.8rem;margin-top:7px;">No file selected</div>
      </div>
      <button class="btn" id="analyzeBtn" style="margin-top:14px;" onclick="analyzeEmail()">Check email</button>
      <div id="emailResult" style="margin-top:14px;white-space:pre-wrap;color:var(--muted);"></div>
    </div>

    <div class="card" style="display:none">
      <div class="decision-box">
        <div>
          <div style="font-size:0.8rem; color:var(--muted);">Phishing Probability</div>
          <div style="font-size:1.85rem; font-weight:800;" id="probVal">—</div>
        </div>
        <div class="decision-tag SAFE" id="decisionTag">READY</div>
      </div>

      <div class="meter"><div class="meter-fill" id="probFill" style="width:0%; background: var(--safe);"></div></div>

      <div style="margin-top: 16px;">
        <div style="display:flex; justify-content:space-between; font-size:0.82rem; color:var(--muted);">
          <span>URL Branch Gate: <strong id="urlWeight">—</strong></span>
          <span>Message Branch Gate: <strong id="msgWeight">—</strong></span>
        </div>
        <div class="gate-bar">
          <div class="gate-url" id="gateUrlBar" style="width:50%;"></div>
          <div class="gate-msg" id="gateMsgBar" style="width:50%;"></div>
        </div>
      </div>

      <label style="margin-top: 16px;">Extracted URLs &amp; Signals</label>
      <ul class="signals" id="signalsList">
        <li>Submit a message or URL to view branch attribution and risk indicators.</li>
      </ul>
      <div class="online-report">
        <label>Online Reputation Verification</label>
        <div id="onlineList" style="color:var(--muted); font-size:0.84rem;">URLs are checked against public threat-intelligence sources during analysis.</div>
      </div>
    </div>
  </div>

  <div class="card metrics-section" id="benchSection" style="display:none;">
    <h2>Benchmark &amp; Ablation Evaluation</h2>
    <div id="quantSummary" style="font-size:0.88rem; color:var(--muted); margin-bottom:10px;"></div>
    <div style="overflow-x:auto;">
      <table id="benchTable">
        <thead>
          <tr><th>Model</th><th>In-Dist Acc</th><th>Macro Prec</th><th>Macro Recall</th><th>Macro F1</th><th>AUC</th><th>Unseen Campaigns Acc</th></tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="plots" id="plotsRow"></div>
  </div>
</div>

<script>
document.getElementById('attachmentInput').addEventListener('change', (event) => {
  const files = Array.from(event.target.files || []);
  document.getElementById('attachmentStatus').textContent = files.length
    ? files.map(file => `${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`).join(' · ')
    : 'No files selected';
});

async function analyzeEmail() {
  const file = document.getElementById('attachmentInput').files[0];
  if (!file) { alert('Choose an email PDF or screenshot first.'); return; }
  const btn = document.getElementById('analyzeBtn');
  btn.disabled = true;
  try {
    const payload = new FormData();
    payload.append('message', '');
    payload.append('url', '');
    payload.append('files', file);
    const res = await fetch('/api/predict', { method: 'POST', body: payload });
    const data = await res.json();
    renderResult('emailResult', data);
  } finally {
    btn.disabled = false;
  }
}

async function analyzeUrl() {
  const url = document.getElementById('urlInput').value.trim();
  if (!url) { alert('Enter a link to check.'); return; }
  const res = await fetch('/api/predict', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url})});
  renderResult('urlResult', await res.json());
}

function renderResult(id, data) {
  const el = document.getElementById(id);
  if (data.error) { el.textContent = data.error; return; }
  el.replaceChildren();
  const verdict = data.classification === 'SPAM' ? 'LIKELY SPAM' : data.classification === 'NOT_SPAM' ? 'LIKELY NOT SPAM' : 'NEEDS REVIEW';
  const tone = data.classification === 'SPAM' ? 'verdict-spam' : data.classification === 'NOT_SPAM' ? 'verdict-safe' : 'verdict-review';
  const box = document.createElement('div'); box.className = `verdict ${tone}`;
  const title = document.createElement('div'); title.className = 'verdict-title'; title.textContent = verdict; box.appendChild(title);
  const score = document.createElement('div'); score.textContent = `Model risk score: ${((data.phishing_probability || 0) * 100).toFixed(1)}%`; box.appendChild(score); el.appendChild(box);
  const reasons = [...(data.risk_summary || [])];
  const online = (data.online_verification || []).flatMap(x => x.evidence || []);
  const files = (data.attachments || []).map(x => x.error ? `${x.filename}: ${x.error}` : `${x.filename}: text extracted successfully (${x.extracted_characters} characters).`);
  if (!reasons.length && !online.length) reasons.push(data.classification === 'NOT_SPAM' ? 'No strong spam indicators were found in the analyzed content.' : 'The available evidence is inconclusive.');
  const heading = document.createElement('div'); heading.className = 'why-title'; heading.textContent = `Why ${verdict.toLowerCase()}?`; el.appendChild(heading);
  const list = document.createElement('ul'); list.className = 'why-list';
  [...reasons, ...online.map(x => `Online check: ${x}`), ...files].forEach(reason => { const li = document.createElement('li'); li.textContent = reason; list.appendChild(li); });
  el.appendChild(list);
  const note = document.createElement('div'); note.style.marginTop = '10px'; note.textContent = 'Automated assessment based on readable email content and available online reputation evidence.'; el.appendChild(note);
}

async function loadMeta() {
  try {
    const h = await (await fetch('/health')).json();
    document.getElementById('modelStatus').textContent = h.ready ? 'Model Ready (FP32 + INT8)' : 'Checkpoint Pending';
  } catch (e) {}

  try {
    const b = await (await fetch('/api/benchmarks')).json();
    if (b.hybrid_summary && b.hybrid_summary.quantization) {
      const q = b.hybrid_summary.quantization;
      document.getElementById('quantSummary').textContent =
        `INT8 Model Size: ${q.int8_size_mb.toFixed(2)} MB (FP32: ${q.fp32_size_mb.toFixed(2)} MB) | ` +
        `CPU Inference Latency: ${q.int8_latency_ms.toFixed(2)} ms INT8 (${q.fp32_latency_ms.toFixed(2)} ms FP32)`;
    }
    if (b.benchmark_results && b.benchmark_results.main_results) {
      document.getElementById('benchSection').style.display = 'block';
      const tbody = document.querySelector('#benchTable tbody');
      tbody.innerHTML = '';
      const main = b.benchmark_results.main_results;
      const cross = b.benchmark_results.cross_dataset || {};
      for (const [name, m] of Object.entries(main)) {
        const tr = document.createElement('tr');
        if (name.includes('Proposed')) tr.className = 'highlight';
        const c = cross[name] ? (cross[name].cross_dataset_acc * 100).toFixed(2) + '%' : '—';
        tr.innerHTML = `<td>${name}</td><td>${(m.accuracy*100).toFixed(2)}%</td><td>${m.macro_precision.toFixed(4)}</td><td>${m.macro_recall.toFixed(4)}</td><td>${m.macro_f1.toFixed(4)}</td><td>${m.auc.toFixed(4)}</td><td>${c}</td>`;
        tbody.appendChild(tr);
      }
      const plotsRow = document.getElementById('plotsRow');
      plotsRow.innerHTML = '';
      for (const fname of (b.plots || [])) {
        const img = document.createElement('img');
        img.src = '/plots/' + fname;
        img.alt = fname;
        plotsRow.appendChild(img);
      }
    }
  } catch (e) {}
}
loadMeta();
</script>
</body>
</html>
"""


async def homepage(request: Request) -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)


async def health(request: Request) -> JSONResponse:
    ready = (CHECKPOINTS_DIR / "hybrid_best.pt").exists()
    int8_ready = (CHECKPOINTS_DIR / "hybrid_int8.pt").exists()
    return JSONResponse({"status": "ok", "ready": ready, "int8_ready": int8_ready})


async def api_predict(request: Request) -> JSONResponse:
    try:
        content_type = request.headers.get("content-type", "")
        attachments = []
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            message = str(form.get("message", "") or "")
            url = form.get("url")
            threshold = form.get("threshold")
            use_int8 = str(form.get("int8", "false")).lower() == "true"
            files = [v for _, v in form.multi_items() if hasattr(v, "read")]
            if len(files) > MAX_FILES:
                return JSONResponse({"error": f"Upload no more than {MAX_FILES} files."}, status_code=400)
            extracted_text = []
            for upload in files:
                data = await upload.read(MAX_FILE_BYTES + 1)
                item = extract_attachment_text(upload.filename or "attachment", upload.content_type or "", data)
                attachments.append(item)
                if item.text:
                    extracted_text.append(f"[Attachment: {item.filename}]\n{item.text}")
            if extracted_text:
                message = (message + "\n\n" + "\n\n".join(extracted_text)).strip()
        else:
            payload: dict[str, Any] = await request.json()
            message = str(payload.get("message", "") or "")
            url = payload.get("url")
            threshold = payload.get("threshold")
            use_int8 = bool(payload.get("int8", False))

        if not message.strip() and not (url and str(url).strip()):
            if attachments:
                issues = "; ".join(a.error or "No text extracted" for a in attachments)
                return JSONResponse({"error": f"Could not read email content from the uploaded file. {issues}"}, status_code=400)
            return JSONResponse({"error": "Upload an email PDF/image or enter a URL to check."}, status_code=400)

        pipe = get_pipeline(use_int8=use_int8)
        if threshold is not None:
            pipe.threshold = float(threshold)
        res = pipe.predict(message=message, url=url)
        result = res.to_dict()
        result["attachments"] = [
            {"filename": a.filename, "kind": a.kind, "extracted_characters": len(a.text), "error": a.error}
            for a in attachments
        ]
        return JSONResponse(result)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


async def api_batch(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        items = payload.get("items", [])
        use_int8 = bool(payload.get("int8", False))
        pipe = get_pipeline(use_int8=use_int8)
        results = [
            pipe.predict(message=str(it.get("message", "")), url=it.get("url")).to_dict()
            for it in items
        ]
        return JSONResponse({"results": results})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


async def api_benchmarks(request: Request) -> JSONResponse:
    out: dict[str, Any] = {"plots": []}
    hs = RESULTS_DIR / "hybrid_summary.json"
    br = RESULTS_DIR / "benchmark_results.json"
    if hs.exists():
        out["hybrid_summary"] = json.loads(hs.read_text(encoding="utf-8"))
    if br.exists():
        out["benchmark_results"] = json.loads(br.read_text(encoding="utf-8"))
    if PLOTS_DIR.exists():
        out["plots"] = sorted([p.name for p in PLOTS_DIR.glob("*.png")])
    return JSONResponse(out)


async def get_plot(request: Request):
    fname = os.path.basename(request.path_params["filename"])
    fpath = PLOTS_DIR / fname
    if not fpath.exists():
        return JSONResponse({"error": "Not found"}, status_code=404)
    return FileResponse(fpath)


app = Starlette(
    routes=[
        Route("/", homepage),
        Route("/health", health),
        Route("/api/predict", api_predict, methods=["POST"]),
        Route("/api/batch", api_batch, methods=["POST"]),
        Route("/api/benchmarks", api_benchmarks),
        Route("/plots/{filename:str}", get_plot),
    ]
)
