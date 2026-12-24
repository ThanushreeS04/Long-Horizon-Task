"""Memory lab page: value history, timeline, forget button and budget slider."""
from agents.memory.memory_items import ItemStore, Retriever, find_conflicts, value_history


def files(data):
    folder = data / "memory_items"
    found = sorted(folder.glob("*.items.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.name for p in found[:50]]


def view(data, name, budget):
    names = files(data)
    name = name if name in names else (names[0] if names else "")
    if not name:
        return {"files": [], "items": [], "history": {}}
    store = ItemStore(data / "memory_items" / name)
    act = store.active()
    hidden = {old.id for old, _, _ in find_conflicts(act)}
    kept = Retriever(check_conflicts=True).build_context(store, "", budget_chars=budget)
    shown = {line["id"] for line in kept["key_facts"]}       # nothing is saved here
    items = [{"id": i.id, "seq": i.seq, "kind": i.kind, "step": i.step_id, "text": i.text[:300],
              "uses": i.uses, "last_used": i.last_used, "shown": i.id in shown,
              "state": "outdated" if i.id in hidden else i.status}
             for i in sorted(store.items.values(), key=lambda i: i.seq)]
    return {"files": names, "file": name, "items": items,
            "history": value_history(store.items.values()), "shown": len(shown), "active": len(act)}


def forget(data, name, item_id):
    if name not in files(data):
        return False
    store = ItemStore(data / "memory_items" / name)
    done = store.retire([item_id])
    store.save()
    return bool(done)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Memory lab</title><style>
:root{color-scheme:light dark;--bg:#eef0f8;--card:#fff;--ink:#1c1740;--line:#dcdcef;--acc:#5b3fe0}
@media(prefers-color-scheme:dark){:root{--bg:#120f26;--card:#1c1838;--ink:#eeecff;--line:#332d5c;--acc:#8b73ff}}
body{margin:0 auto;max-width:860px;padding:24px 16px;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
a{color:var(--acc)}select,input{max-width:100%}.i{background:var(--card);border:1px solid var(--line);border-left:5px solid var(--acc);border-radius:10px;padding:10px 14px;margin:10px 0;overflow-wrap:anywhere}
.off{opacity:.55;border-left-color:var(--line)}button{float:right;background:var(--acc);color:#fff;border:0;border-radius:8px;padding:5px 12px;cursor:pointer}</style></head><body>
<a href="/">Back to dashboard</a><h1>Memory lab</h1>
<p><label>Run <select id="file"></select></label></p>
<p><label>Prompt budget <input type="range" id="budget" min="100" max="4000" step="100" value="2000"></label> <b id="info"></b></p>
<h2>Value history</h2><div id="history"></div><h2>Timeline</h2><div id="items"></div>
<script>
const $=id=>document.getElementById(id);
const el=(tag,text,cls)=>{const e=document.createElement(tag);e.textContent=text;if(cls)e.className=cls;return e};
async function load(){const d=await(await fetch('/lab-data?budget='+$('budget').value+'&file='+encodeURIComponent($('file').value))).json();
$('file').replaceChildren(...d.files.map(f=>el('option',f)));if(d.file)$('file').value=d.file;
$('info').textContent=d.file?$('budget').value+' characters: '+d.shown+' of '+d.active+' memories fit':'No runs with memory yet.';
const h=Object.entries(d.history);$('history').replaceChildren(...(h.length?h.map(([k,v])=>el('p',k+': '+v.join(' -> '))):[el('p','No named values in this run.')]));
$('items').replaceChildren(...d.items.map(i=>{const live=i.state==='active';const box=el('div','','i'+(live&&i.shown?'':' off'));
if(i.state!=='superseded'){const b=el('button','Forget');b.onclick=async()=>{await fetch('/forget',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({file:d.file,id:i.id})});load()};box.append(b)}
box.append(el('b','#'+i.seq+' '+i.kind+' '+i.step),el('div',i.text),el('small',(live?(i.shown?'in prompt':'does not fit'):i.state)+', used '+i.uses+' times'));return box}))}
$('file').onchange=$('budget').onchange=load;load();
</script></body></html>"""
