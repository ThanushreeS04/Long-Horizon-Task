"""Simple dashboard for the Long-Horizon Agent project.

Run from the long_horizon_agent project folder:
    python frontend.py
Open http://127.0.0.1:8000
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from agents.memory import memory_lab
import json
import os
import re
import subprocess
from agents.memory.memory_view import render
import sys
import threading

ROOT = Path(__file__).resolve().parent
SOLVE = ROOT / "solve.py"
DATA = ROOT / "data"
RUN_LOCK = threading.Lock()
CHARTS = DATA / "results" / "charts"
CURRENT = {"proc": None, "stopped": False}      # the running solve.py, so Stop can end it
AGENTS = {"all": "all", "baseline+memory": "both", "memory": "memory", "mea": "mea", "baseline": "baseline"}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Long-Horizon Agent | Memory Lab</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light;--bg:#f6f7fb;--card:#fff;--ink:#172033;--mut:#69728a;--line:#e9ecf3;--acc:#6658df;--soft:#f0efff;--Baseline:#c9503d;--Memory:#16845b;--MEA:#6658df;--warn:#b7791f}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111522;--card:#191e2e;--ink:#eef0f8;--mut:#a2aac0;--line:#2b3247;--acc:#8d80ff;--soft:#26264a;--Baseline:#ee7b69;--Memory:#3cc08e;--MEA:#8d80ff}}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 'DM Sans',system-ui,sans-serif}a{color:var(--acc)}
aside{position:fixed;inset:0 auto 0 0;width:232px;background:var(--card);border-right:1px solid var(--line);padding:26px 16px}
.brand{display:block;font:800 18px Manrope,sans-serif;padding:0 12px 28px}
aside a{display:block;padding:11px 12px;border-radius:10px;color:var(--mut);text-decoration:none;font-weight:600}aside a:hover{background:var(--soft);color:var(--acc)}
main{margin-left:232px;max-width:1140px;padding:8px 36px 40px}
h1{font:800 clamp(26px,3.4vw,36px)/1.15 Manrope,sans-serif;letter-spacing:-1px;margin:28px 0 8px}
h2{font:700 17px Manrope,sans-serif;margin:0 0 12px}.sub{color:var(--mut);max-width:65ch;margin:0}
section{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px;margin-top:18px;min-width:0;box-shadow:0 8px 28px #1a233e0b}
label{display:block;font-weight:700;font-size:13px;margin-bottom:6px}
textarea,input,select{width:100%;font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:9px;padding:10px 12px}
textarea{min-height:100px;resize:vertical}:focus-visible{outline:3px solid var(--acc);outline-offset:2px}
.set{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}
button{font:700 13px 'DM Sans',sans-serif;border:0;border-radius:9px;padding:11px 18px;cursor:pointer;background:var(--acc);color:#fff}button:disabled{opacity:.5;cursor:wait}
.chip{background:var(--soft);color:var(--acc);padding:7px 12px;margin:8px 6px 0 0}
#stopBtn{display:none;background:#b93849;margin-left:8px}.status{display:none;margin-top:12px}.status.error{color:var(--Baseline);white-space:pre-wrap}
#results{display:none}
.lane{display:grid;grid-template-columns:90px 1fr;gap:12px;align-items:center;margin:14px 0}.lane b{color:var(--c)}
.cells{display:flex;gap:3px;flex-wrap:wrap}.cells i{width:18px;height:26px;border-radius:5px;background:var(--line)}
.cells i.ok{background:var(--c)}.cells i.re{background:repeating-linear-gradient(45deg,var(--warn) 0 3px,transparent 3px 6px);border:1px solid var(--warn)}
.track{background:var(--bg);border-radius:6px}.fill{background:var(--c);height:14px;border-radius:6px;min-width:4px;transition:width .7s}
.scroll{overflow:auto;margin-top:12px}table{width:100%;border-collapse:collapse;min-width:520px;font-size:13px}th,td{text-align:left;padding:10px;border-bottom:1px solid var(--line)}th{color:var(--mut)}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:320px;overflow:auto;font-size:12px;background:var(--bg);border-radius:9px;padding:12px}summary{cursor:pointer;font-weight:700;margin-top:14px}
img{display:block;max-width:100%;margin:10px 0;border-radius:10px;background:#fff}footer{color:var(--mut);font-size:12px;text-align:center;margin-top:24px}
@media(max-width:800px){aside{position:static;width:auto;border-right:0;border-bottom:1px solid var(--line);padding:12px;display:flex;flex-wrap:wrap}.brand{width:100%;padding:0 12px 6px}main{margin:0;padding:0 14px 30px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}.fill{transition:none}}
</style></head><body>
<aside aria-label="Sections"><span class="brand">MemoryOS</span><a href="#taskForm">New run</a><a href="#savedCharts">Saved charts</a><a href="/lab">Memory lab</a><a href="/memory">Memory view</a></aside>
<main>

<h1>What does your agent remember after a crash?</h1>
<p class="sub">Run one task with three agents and compare what each one redoes, and how large its prompts get.</p>
<section><form id="taskForm"><label for="task">Task description</label><textarea id="task" required placeholder="e.g. Plan a student attendance management system"></textarea>
<div id="chips"></div>
<div class="set"><div><label for="steps">Number of steps</label><input id="steps" type="number" min="3" max="30" value="8"></div>
<div><label for="backend">Backend</label><select id="backend"><option value="mock">Mock</option><option value="ollama">Ollama</option></select></div>
<div><label for="model">Model name</label><input id="model" value="qwen2.5:3b" disabled></div>
<div><label for="agents">Agents to run</label><select id="agents"><option value="all">All three</option><option value="baseline+memory">Baseline + Memory</option><option value="memory">Memory only</option><option value="mea">MEA only</option><option value="baseline">Baseline only</option></select></div></div>
<p><label><input type="checkbox" id="conflict" style="width:auto"> Conflict check (MEA agent)</label><label><input type="checkbox" id="decay" style="width:auto"> Memory decay (MEA agent)</label></p>
<button id="runBtn">Run comparison</button><button type="button" id="stopBtn">Stop run</button><div class="status" id="status" role="status"></div></form></section>
<div id="results">
<section><h2>Step memory</h2><p class="sub">Solid blocks are verified steps. Striped blocks are work repeated after the crash.</p><div id="lanes"></div></section>
<section><h2>Largest prompt sent</h2><p class="sub">Peak tokens in one prompt. Shorter is better.</p><div id="tapes"></div></section>
<section><h2>Prompt size per call</h2><p class="sub">Input tokens of each model call, in order.</p><div id="graph"></div></section>
<section><h2>Full comparison</h2><p class="sub" id="runMeta"></p><div class="scroll"><table id="table"></table></div>
<details><summary>Cost by role (MEA)</summary><div class="scroll"><table id="roles"></table></div></details>
<details><summary>Final report</summary><pre id="finalOutput"></pre></details>
<details><summary>Step execution details</summary><pre id="stepOutput"></pre></details>
<details><summary>Raw experiment data</summary><pre id="rawOutput"></pre></details></section></div>
<section><h2>Saved benchmark charts</h2><div id="savedCharts">Loading…</div></section>
<footer>Long-Horizon Agent: Memory Management Module</footer></main>
<script>
const $=id=>document.getElementById(id),backend=$('backend');
const esc=s=>String(s).replace(/[&<>"]/g,c=>'&#'+c.charCodeAt(0)+';');
const fmt=n=>typeof n==='number'?n.toLocaleString(undefined,{maximumFractionDigits:2}):esc(n??'—');
['Plan a product launch','Plan a simple calculator program','Design a library management system'].forEach(t=>{const b=document.createElement('button');b.type='button';b.className='chip';b.textContent=t;b.onclick=()=>$('task').value=t;$('chips').appendChild(b)});
backend.onchange=()=>$('model').disabled=backend.value!=='ollama';
const row=r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>';
function render(data){const r=data.results||{},A=[['Baseline',r.baseline],['Memory',r.memory],['MEA',r.mea]].filter(a=>a[1]);
const lane=(n,body)=>`<div class="lane" style="--c:var(--${n})"><b>${n}</b>${body}</div>`;
$('lanes').innerHTML=A.map(([n,x])=>lane(n,`<div class="cells" role="img" aria-label="${fmt(x.verified_steps)} of ${data.steps} verified, ${fmt(x.repeated_steps||0)} repeated">`+Array.from({length:data.steps},(_,i)=>`<i class="${i<(x.verified_steps||0)?'ok':''}"></i>`).join('')+'<i class="re"></i>'.repeat(x.repeated_steps||0)+'</div>')).join('');
const max=Math.max(1,...A.map(a=>a[1].peak_prompt_tokens||0));
$('tapes').innerHTML=A.map(([n,x])=>lane(n,`<div><div class="track"><div class="fill" style="width:${(x.peak_prompt_tokens||0)/max*100}%"></div></div>${fmt(x.peak_prompt_tokens)} tokens</div>`)).join('');
const top=Math.max(1,...A.flatMap(a=>a[1].prompt_series||[])),len=Math.max(2,...A.map(a=>(a[1].prompt_series||[]).length));
$('graph').innerHTML='<svg viewBox="-4 -4 608 188" width="100%" role="img" aria-label="Prompt tokens per call">'+A.map(([n,x])=>`<polyline fill="none" stroke="var(--${n})" stroke-width="3" points="${(x.prompt_series||[]).map((v,i)=>i*600/(len-1)+','+(180-v/top*180)).join(' ')}"/>`).join('')+'</svg>'+A.map(a=>`<b style="color:var(--${a[0]});margin-right:14px">${a[0]}</b>`).join('')+`Highest: ${fmt(top)} tokens`;
const M=[['Completed','completed'],['Verified steps','verified_steps'],['LLM calls','llm_calls'],['Rejected attempts','rejected_attempts'],['Replans','replans'],['Repeated steps','repeated_steps'],['Input tokens','input_tokens'],['Output tokens','output_tokens'],['Facts recalled','facts_recalled'],['Facts total','facts_total'],['Memory overhead (s)','memory_seconds'],['Execution time (s)','elapsed_seconds']];
$('table').innerHTML='<tr><th>Metric</th>'+A.map(a=>`<th>${a[0]}</th>`).join('')+'</tr>'+M.map(([l,k])=>row([l,...A.map(a=>k==='completed'?(a[1][k]?'Yes':'No'):fmt(a[1][k]))])).join('');
const led=(r.mea||{}).ledger;$('roles').innerHTML=led?row(['Role','Calls','In tokens','Out tokens','Share','Seconds','Model'])+Object.entries(led).map(([k,x])=>row([esc(k),fmt(x.calls),fmt(x.input_tokens),fmt(x.output_tokens),(100*(x.token_share||0)).toFixed(1)+'%',fmt(x.seconds),esc(x.model||'rule-based')])).join(''):row(['Run MEA to see its cost by role.']);
const p=r.memory||r.mea||r.baseline||{};$('runMeta').textContent=`${data.backend} backend, ${data.model?data.model+', ':''}${data.steps} steps`;
$('finalOutput').textContent=p.final_output||'No final report was returned.';$('stepOutput').textContent=JSON.stringify(p.step_outputs||{},null,2);$('rawOutput').textContent=JSON.stringify(data,null,2)}
$('taskForm').onsubmit=async e=>{e.preventDefault();const b=$('runBtn'),s=$('status');b.disabled=true;b.textContent='Running…';$('stopBtn').style.display='inline-block';s.style.display='block';s.className='status';s.textContent='Running the agents. Ollama may take a few minutes.';$('results').style.display='none';
try{const res=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task:$('task').value,steps:Number($('steps').value),backend:backend.value,agents:$('agents').value,conflict:$('conflict').checked,decay:$('decay').checked,model:$('model').value.trim()})});const d=await res.json();if(!res.ok)throw Error(d.error||'Run failed');$('results').style.display='block';render(d);s.textContent='Run finished. Results are below.';$('results').scrollIntoView({behavior:'smooth'})}
catch(err){s.className='status error';s.textContent=err.message}finally{b.disabled=false;b.textContent='Run comparison';$('stopBtn').style.display='none'}};
$('stopBtn').onclick=()=>fetch('/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}).catch(()=>{});
fetch('/charts-list').then(r=>r.json()).then(l=>{const box=$('savedCharts');box.textContent=l.length?'':'No charts yet. Run: python -m benchmarks.make_charts';l.forEach(n=>{const im=document.createElement('img');im.src='/charts/'+encodeURIComponent(n);im.alt=n;box.appendChild(im)})}).catch(()=>$('savedCharts').textContent='Charts unavailable.');
</script></body></html>"""

class Handler(BaseHTTPRequestHandler):
    def send_data(self, status, payload, content_type="application/json; charset=utf-8"):
        body = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
        self.send_response(status); self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path in ("/", "/index.html"):
            return self.send_data(200, PAGE, "text/html; charset=utf-8")
        path = urlparse(self.path).path
        if path == "/memory":
            return self.send_data(200, render(DATA), "text/html; charset=utf-8")
        if path == "/lab":
            return self.send_data(200, memory_lab.PAGE, "text/html; charset=utf-8")
        if path == "/lab-data":
            q = parse_qs(urlparse(self.path).query)
            try: budget = min(4000, max(100, int(q.get("budget", ["2000"])[0])))
            except ValueError: budget = 2000
            return self.send_data(200, memory_lab.view(DATA, q.get("file", [""])[0], budget))
        if path == "/charts-list":
            return self.send_data(200, sorted(p.name for p in CHARTS.glob("*.svg")) if CHARTS.is_dir() else [])
        m = re.fullmatch(r"/charts/([A-Za-z0-9_.-]+\.svg)", path)
        if m and (CHARTS / m.group(1)).is_file():
            return self.send_data(200, (CHARTS / m.group(1)).read_text(encoding="utf-8"), "image/svg+xml")
        self.send_data(404, {"error": "Not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try: length = max(0, int(self.headers.get("Content-Length") or 0))
        except ValueError: length = 0
        raw_body = self.rfile.read(min(length, 65536))      # read first: replying with an unread body can reset the connection
        if path not in ("/run", "/stop", "/forget"): return self.send_data(404, {"error": "Not found"})
        # Only this page may start a run. A request from another website (CSRF) or through a
        # rebound DNS name is refused; JSON is required so browsers must send a preflight first.
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if (self.headers.get("Host") or "").lower() not in hosts:
            return self.send_data(403, {"error": "Forbidden host."})
        origin = self.headers.get("Origin")
        if origin and origin.lower() not in {f"http://{h}" for h in hosts}:
            return self.send_data(403, {"error": "Forbidden origin."})
        if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
            return self.send_data(415, {"error": "Send JSON."})
        if path == "/forget":
            if not RUN_LOCK.acquire(blocking=False): return self.send_data(409, {"error": "A task is running."})
            try:
                req = json.loads(raw_body)
                done = memory_lab.forget(DATA, str(req.get("file")), str(req.get("id")))
                return self.send_data(200, {"forgotten": done})
            except (ValueError, AttributeError):
                return self.send_data(400, {"error": "Bad request."})
            finally: RUN_LOCK.release()
        if path == "/stop":
            p = CURRENT["proc"]
            if p is None or p.poll() is not None: return self.send_data(200, {"stopped": False})
            CURRENT["stopped"] = True
            p.kill()
            return self.send_data(200, {"stopped": True})
        if not SOLVE.exists(): return self.send_data(500, {"error": "Place frontend.py beside solve.py in your project root."})
        try:
            req = json.loads(raw_body)
            task = str(req.get("task", "")).strip(); steps = int(req.get("steps", 8))
            backend = req.get("backend", "mock"); model = str(req.get("model", "qwen2.5:3b")).strip()
            if not task: return self.send_data(400, {"error": "Please enter a task."})
            if task.startswith("-") or len(task) > 500:
                return self.send_data(400, {"error": "Task must be under 500 characters and not start with '-'."})
            if not 3 <= steps <= 30: return self.send_data(400, {"error": "Choose between 3 and 30 steps."})
            if backend not in ("mock", "ollama"): return self.send_data(400, {"error": "Unsupported backend."})
            agents = str(req.get("agents", "all"))
            if agents not in AGENTS: return self.send_data(400, {"error": "Unsupported agent choice."})
            if backend == "ollama" and not model: return self.send_data(400, {"error": "Enter an Ollama model name."})
            if not RUN_LOCK.acquire(blocking=False): return self.send_data(409, {"error": "A task is already running. Please wait."})
            try:
                DATA.mkdir(exist_ok=True)
                before = set(DATA.glob("*_comparison.json"))
                cmd = [sys.executable, str(SOLVE), task, "--steps", str(steps), "--only", AGENTS[agents], "--llm", backend]
                if backend == "ollama": cmd += ["--model", model]
                extra = ["--conflict-check"] if req.get("conflict") is True else []
                if req.get("decay") is True: extra += ["--decay", "4"]
                if "--memory" in sys.argv:          # python frontend.py --memory
                    cmd += ["--memory-hook", "open", "--track-decisions"]
                elif extra:
                    cmd += ["--memory-hook", "open"]
                cmd += extra
                env = dict(os.environ)
                env.setdefault("LH_TIMEOUT", "300")        # one stuck model call cannot block the run for 15 minutes
                CURRENT["stopped"] = False
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                        encoding="utf-8", errors="replace", env=env)
                CURRENT["proc"] = proc
                try:
                    out, err = proc.communicate(timeout=900)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.communicate()
                    raise
                finally:
                    CURRENT["proc"] = None
                if CURRENT["stopped"]: return self.send_data(400, {"error": "Run stopped."})
                if proc.returncode != 0:
                    return self.send_data(500, {"error": (err or out or "Agent execution failed")[-5000:]})
                candidates = [p for p in DATA.glob("*_comparison.json") if p not in before]
                if not candidates: return self.send_data(500, {"error": "Run finished, but the comparison JSON was not found."})
                result_path = max(candidates, key=lambda p: p.stat().st_mtime)
                raw = json.loads(result_path.read_text(encoding="utf-8"))
                payload = {"task": raw.get("task", {}).get("goal", task), "steps": len(raw.get("task", {}).get("steps", [])),
                           "backend": raw.get("backend", backend), "model": raw.get("model"),
                           "results": {k: raw[k] for k in ("baseline", "memory", "mea") if k in raw},
                           "result_file": str(result_path.relative_to(ROOT))}
                return self.send_data(200, payload)
            finally: RUN_LOCK.release()
        except subprocess.TimeoutExpired:
            return self.send_data(504, {"error": "The run exceeded 15 minutes. Try fewer steps or Mock."})
        except Exception as exc:
            return self.send_data(500, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args): print("[frontend] " + fmt % args)

if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Dashboard running at http://127.0.0.1:8000")
    print("Press Ctrl+C to stop.")
    try: server.serve_forever()
    except KeyboardInterrupt: print("\nStopping dashboard."); server.server_close()
