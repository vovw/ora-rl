"""Build a local video playlist with the recorded prompt and score for each trial."""

import json
import sys
from html import escape
from pathlib import Path


def build(root):
    summary = json.loads((root / "suite.json").read_text())
    context = "Fresh 32K per episode" if summary["fresh_context"] else "Shared 256K"
    buttons = []
    for ep in sorted(root.glob("ep-*")):
        result = json.loads((ep / "result.json").read_text())
        reason = result.get("stop_reason", "success" if result["success"] else "time_limit")
        label = f"{result['sim_seconds']:.1f}s · {reason} · {result['prompt']}"
        buttons.append(
            f'<button data-video="{ep.name}/ora.mp4" data-prompt="{escape(label)}">'
            f"Episode {result['episode']} · {result['score']:g} / 1</button>"
        )
    (root / "index.html").write_text(f"""<!doctype html>
<html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Ora | Bottle trials</title>
<style>
body{{background:#101419;color:#eef3f5;font:16px system-ui;margin:3vh auto;width:min(96%,1150px)}}
header,nav{{display:flex;align-items:center;gap:10px;flex-wrap:wrap}}
header{{justify-content:space-between}} h1{{font-size:24px;margin:0}} small{{color:#84e4cd}}
nav{{margin:18px 0}} p{{line-height:1.5}}
button{{background:#222b36;color:inherit;border:none;padding:10px 16px;border-radius:8px;font:inherit;cursor:pointer}}
button[aria-pressed=true]{{background:#84e4cd;color:#0a2724}}
video{{width:100%;max-height:66vh;background:black;border-radius:10px}}
</style>
<header><h1>Ora / Bottle placement</h1><small>{context} · Mean score {summary["mean_score"]:.2f}</small></header>
<nav>{"".join(buttons)}</nav><p></p><video controls muted playsinline></video>
<script>
const v=document.querySelector('video'), buttons=[...document.querySelectorAll('button')];
let current=0;
function show(i,play){{
 current=i;
 v.src=buttons[i].dataset.video;
 document.querySelector('p').textContent=buttons[i].dataset.prompt;
 buttons.forEach((b,n)=>b.setAttribute('aria-pressed',n===i));
 if(play)v.play().catch(()=>{{}});
}}
buttons.forEach((b,i)=>b.onclick=()=>show(i,true));
v.onended=()=>{{if(current+1<buttons.length)show(current+1,true)}};
show(0,false);
</script></html>""")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
