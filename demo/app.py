"""Navigate demo: type a Hyderabad address, the model finds it on the map and says how sure it is.

Runs on a free CPU Space. Start-up: about two minutes to index 978,416 addresses, plus the model download.
Set NAVIGATE_STUB=1 to run the interface without the model (for checking the layout only: it then answers with the
point most past addresses agree on, and the confidence numbers do not apply).
"""
import html
import json
import os
import re
import threading
import time

import gradio as gr
import numpy as np

import engine as E
from navigate_core.geo import haversine_m

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "assets")
REPO = "https://github.com/SiddharthaRaja/Navigate"
SITE = "https://siddhartharaja.github.io/Navigate/"
MAX_CHARS = 300
CITY = (17.39, 78.47)
COLOURS = {"high": "#0e7c6b", "medium": "#c77700", "low": "#b8235a"}
LEVEL_WORD = {"high": "High confidence", "medium": "Medium confidence", "low": "Low confidence"}

with open(f"{A}/leaflet.js") as f:
    LEAFLET_JS = f.read()
with open(f"{A}/leaflet.css") as f:
    LEAFLET_CSS = f.read()
with open(f"{A}/examples.json") as f:
    EXAMPLES = json.load(f)
CONF = E.Confidence()


# ------------------------------------------------------------------ start-up
class Stub:
    """Interface testing only: answers with the point most past addresses agree on."""

    def answer(self, h):
        return "(stub)", h["vote"][:2] if h["vote"] else None, .5


HINTS = E.Hints()
STUB = os.environ.get("NAVIGATE_STUB") == "1"
MODEL = Stub() if STUB else E.Navigate()
LOCK = threading.Lock()


def self_check():
    """Re-answer 12 exam addresses and compare with the answers saved by the exam run on Kaggle (written to the log only)."""
    if STUB:
        return
    with open(f"{A}/selfcheck.json") as f:
        rows = json.load(f)
    d, t0 = [], time.time()
    for r, h in zip(rows, HINTS.build([r["text"] for r in rows])):
        with LOCK:
            _, p, _ = MODEL.answer(h)
        d.append(haversine_m(r["lat"], r["lon"], p[0], p[1]) if p else np.inf)
    print(f"self-check: {sum(x <= 50 for x in d)}/{len(rows)} answers within 50 m of the saved exam answers "
          f"(distances m: {[round(x) if np.isfinite(x) else None for x in d]}), {(time.time() - t0) / len(rows):.1f} s each", flush=True)


threading.Thread(target=self_check, daemon=True).start()


# ------------------------------------------------------------------ map
def map_html(answer=None, level=None, radius=None, pts=()):
    """A self-contained Leaflet map (library inlined, OpenStreetMap tiles) in an iframe."""
    data = json.dumps(dict(answer=answer, level=level, radius=radius, colour=COLOURS.get(level, "#1b2a49"), centre=CITY,
                           pts=[dict(kind=p["kind"], label=p["label"][:80], lat=p["lat"], lon=p["lon"], n=p.get("n")) for p in pts])).replace("</", "<\\/")
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>{LEAFLET_CSS}
html,body,#m{{height:100%;margin:0;background:#eef1ec}}
.leaflet-container{{font:13px/1.35 system-ui,-apple-system,"Segoe UI",sans-serif}}
.hint{{display:flex;align-items:center;justify-content:center;width:20px;height:20px;border-radius:50%;background:#fff;border:2px solid #55627d;
      color:#1b2a49;font-weight:700;font-size:11px;box-shadow:0 1px 3px rgba(0,0,0,.3)}}
.hint.similar{{border-style:dashed}} .hint.pincode{{border-radius:4px}}
.ans{{width:16px;height:16px;border-radius:50%;border:3px solid #fff;box-shadow:0 0 0 2px rgba(27,42,73,.55),0 2px 6px rgba(0,0,0,.35)}}
.empty{{position:absolute;inset:auto 12px 12px 12px;z-index:500;background:rgba(251,252,250,.95);border:1px solid #c9d2cc;border-radius:8px;
       padding:10px 12px;color:#1b2a49;text-align:center}}
</style></head><body><div id="m"></div><script>{LEAFLET_JS}</script><script>
var D={data};
var map=L.map('m',{{zoomControl:true,attributionControl:true}});
L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,
  attribution:'&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> contributors'}}).addTo(map);
var b=L.latLngBounds([]);
D.pts.forEach(function(p){{
  var ic=L.divIcon({{className:'',html:'<div class="hint '+p.kind+'">'+p.n+'</div>',iconSize:[20,20],iconAnchor:[10,10]}});
  var mk=L.marker([p.lat,p.lon],{{icon:ic,zIndexOffset:-100}}).addTo(map).bindTooltip(p.n+'. '+p.label.replace(/</g,'&lt;'));
}});
if(D.answer){{
  if(D.radius){{L.circle(D.answer,{{radius:D.radius,color:D.colour,weight:2,fillColor:D.colour,fillOpacity:.10}}).addTo(map);b.extend(L.latLng(D.answer).toBounds(2*D.radius));}}
  var ai=L.divIcon({{className:'',html:'<div class="ans" style="background:'+D.colour+'"></div>',iconSize:[22,22],iconAnchor:[11,11]}});
  L.marker(D.answer,{{icon:ai,zIndexOffset:1000}}).addTo(map).bindTooltip("Navigate's answer");
  b.extend(D.answer);
  map.fitBounds(b.pad(0.15),{{maxZoom:16}});
}} else {{
  map.setView(D.centre,11);
  var e=document.createElement('div');e.className='empty';
  e.textContent=D.pts.length?'Navigate did not give an answer for this text.':'Type an address and press "Find on map".';
  document.body.appendChild(e);
}}
</script></body></html>"""
    return (f'<iframe title="Map" srcdoc="{html.escape(doc, quote=True)}" '
            f'style="width:100%;height:440px;border:1px solid var(--border-color-primary);border-radius:10px;display:block"></iframe>')


# ------------------------------------------------------------------ result card
def km(m):
    return f"{m / 1000:.1f} km" if m >= 1000 else f"{int(round(m, -1))} m"


def card(msg_only=None, answer=None, level=None, chance=0., pts=(), took=None):
    if msg_only:
        return f'<div class="nv-card"><p class="nv-muted">{msg_only}</p></div>'
    lv = CONF.levels[level]
    lat, lon = answer
    osm = f"https://www.openstreetmap.org/?mlat={lat:.5f}&mlon={lon:.5f}#map=17/{lat:.5f}/{lon:.5f}"
    def row(p, d):
        kind = {"place": "Place on the map", "pincode": "Pincode centre", "similar": "Similar known address"}[p["kind"]]
        return (f'<tr><td class="nv-n">{p["n"]}</td><td>{html.escape(p["label"])}<div class="nv-muted nv-small">{kind}</div></td>'
                f'<td class="nv-r">{km(d)}</td></tr>')
    near, far, pin_line = [], [], ""
    for p in pts:
        d = haversine_m(lat, lon, p["lat"], p["lon"])
        if p["kind"] == "pincode":
            pin_line = (f"<p class='nv-small'><b>{p['n']}.</b> {html.escape(p['label'])}: {km(d)} from the answer "
                        f"<span class='nv-muted'>(a rough guide)</span></p>")
        else:
            (near if d <= E.AGREE_M else far).append(row(p, d))
    head = "<tr><th></th><th>{}</th><th class='nv-r'>From answer</th></tr>"
    table = ""
    if near:
        table += f"<div class='nv-sub'>Hints close to the answer ({len(near)})</div><table class='nv-t'>{head.format('Hint')}{''.join(near)}</table>"
    else:
        table += "<div class='nv-sub'>Hints close to the answer</div><p class='nv-muted'>None. The answer is the model's own estimate.</p>"
    table += pin_line
    if far:
        table += (f"<details class='nv-more'><summary>Other hints it was given, further away ({len(far)})</summary>"
                  f"<table class='nv-t'>{head.format('Hint')}{''.join(far)}</table></details>")
    if not pts:
        table = "<p class='nv-muted'>It found nothing it recognised in the text, so this is mostly a guess.</p>"
    return f"""<div class="nv-card">
<div class="nv-label">Navigate's answer</div>
<div class="nv-coords">{lat:.5f}, {lon:.5f}</div>
<a class="nv-link" href="{osm}" target="_blank" rel="noopener">Open in OpenStreetMap ↗</a>
<div class="nv-conf" style="border-color:{COLOURS[level]}">
  <span class="nv-pill" style="background:{COLOURS[level]}">{LEVEL_WORD[level]}</span>
  <p>Navigate's own estimate: a <b>{chance:.0%}</b> chance of being within 500 m. In the exam on 4,498 real listings, answers at this level
  were within 500 m <b>{lv['within_500']:.0%}</b> of the time, and the true place was inside the shaded circle ({km(lv['radius80_m'])}) 8 times out of 10.</p>
  {"<p><b>Treat this as a rough area, not a location.</b></p>" if level == "low" else ""}
</div>
{table}
<p class="nv-muted nv-small">The numbers on the map match these lists. Took {took:.1f} s.</p>{"<p><b>Layout test mode: no model loaded.</b></p>" if STUB else ""}
</div>"""


# ------------------------------------------------------------------ the one action
def find(text):
    text = (text or "").strip()
    if not text:
        return map_html(), card("Type an address first, or pick one of the examples.")
    if not re.search(r"[A-Za-z]", text):
        return map_html(), card("Navigate reads addresses typed in English letters for now (Telugu, Hindi or Urdu script isn't supported yet).")
    note = ""
    if len(text) > MAX_CHARS:
        text, note = text[:MAX_CHARS], f" (only the first {MAX_CHARS} characters were used)"
    t0 = time.time()
    h = HINTS.build([text])[0]
    pts = E.hint_points(h)
    for i, p in enumerate(pts, 1):
        p["n"] = i
    with LOCK:
        raw, a, sure = MODEL.answer(h)
    if a is None and (f := E.search_answer(h)):
        lat, lon, name = f
        osm = f"https://www.openstreetmap.org/?mlat={lat:.5f}&mlon={lon:.5f}#map=17/{lat:.5f}/{lon:.5f}"
        return map_html(answer=[lat, lon], pts=pts), (
            f'<div class="nv-card"><div class="nv-label">Best match from the map</div><div class="nv-coords">{lat:.5f}, {lon:.5f}</div>'
            f'<a class="nv-link" href="{osm}" target="_blank" rel="noopener">Open in OpenStreetMap ↗</a>'
            f'<p><b>{html.escape(name)}</b>, found by name. The model learned full addresses and gave no answer for this short text, so this comes from '
            f'search alone and has no confidence score. If there are several places with this name, add a road, colony or pincode.</p></div>')
    if a is None:
        return map_html(pts=pts), card("Navigate did not recognise this as a Hyderabad address. Try adding a colony, a landmark or a pincode."
                                       + note)
    chance = CONF.chance(h, a[0], a[1], sure)
    level = E.level_of(chance)
    lv = CONF.levels[level]
    out_card = card(answer=a, level=level, chance=chance, pts=pts, took=time.time() - t0)
    if note:
        out_card = out_card.replace("Took ", f"Address shortened{note}. Took ")
    return map_html(answer=list(a), level=level, radius=lv["radius80_m"], pts=pts), out_card


# ------------------------------------------------------------------ page
CSS = """
.gradio-container{max-width:860px !important;margin:0 auto !important}
#nv-head h1{margin:0 0 4px;font-size:28px;letter-spacing:-.01em}
#nv-head p{margin:0;color:var(--body-text-color);opacity:.8;font-size:15px;max-width:720px}
#nv-head .nv-links{margin-top:8px;font-size:14px}
#nv-head .nv-links a{margin:0 16px 0 0 !important;padding:0 !important}
.nv-card a.nv-link{padding:0 !important}
.nv-card{padding:4px 2px;font-size:15px;line-height:1.45}
.nv-label{font-size:13px;color:var(--body-text-color-subdued);text-transform:uppercase;letter-spacing:.04em}
.nv-coords{font-size:24px;font-weight:700;font-variant-numeric:tabular-nums;margin:2px 0}
.nv-link{font-size:14px}
.nv-conf{border-left:4px solid;padding:6px 0 6px 12px;margin:14px 0}
.nv-conf p{margin:6px 0 0}
.nv-pill{display:inline-block;color:#fff;font-weight:700;font-size:13px;padding:2px 10px;border-radius:999px}
.nv-card table.nv-t{width:100%;border-collapse:collapse;font-size:14px;margin:4px 0 0;border:none !important}
.nv-card table.nv-t th,.nv-card table.nv-t td{border:none !important;border-bottom:1px solid var(--border-color-primary) !important;
  padding:6px !important;vertical-align:top;background:transparent !important}
.nv-card table.nv-t th{text-align:left;font-weight:600;color:var(--body-text-color-subdued)}
.nv-card table.nv-t td{word-break:break-word}
.nv-card table.nv-t tr,.nv-card table.nv-t thead,.nv-card table.nv-t tbody{border:none !important;box-shadow:none !important;background:transparent !important}
.nv-card .nv-n{width:30px;white-space:nowrap;font-weight:700;color:var(--body-text-color-subdued)}
.nv-sub{font-weight:600;margin-top:12px}
.nv-more{margin-top:12px}
.nv-more summary{cursor:pointer;color:var(--body-text-color-subdued)}
.nv-r{text-align:right;white-space:nowrap}
.nv-muted{color:var(--body-text-color-subdued)}
.nv-small{font-size:12.5px}
#nv-foot{font-size:13px;color:var(--body-text-color-subdued);margin-top:6px}
"""

HOW = f"""
**How it works.** Three steps, all on this server:
1. **Look up** places named in your text (landmarks, colonies, streets) among 88,547 on a public map of Hyderabad, forgiving typos and short forms like *ngr* or *opp*.
2. **Recall** ten similar addresses out of 978,416 known ones, and the centre of the pincode if you wrote one. A small ranking model picks which ten.
3. **Answer**: a small language model (Qwen2.5, 0.5 billion parameters, fine-tuned on 1.17 million examples) reads your text and those hints and writes coordinates.

**Confidence** is a separate small model that checks how well the hints support the answer. It was fixed before the exam.

**How good is it.** In an exam on 4,498 real business listings it never trained on, half the answers were within 358 m: 57% within 500 m and 73% within 1 km.
It finds the area, not the door: 22% were within 100 m.

**Limits.** Hyderabad only, English or Roman-script text. The exam used business listings; home addresses as customers type them are untested at scale.
The examples come from Navigate's validation set, which the model never trained on. [How it was built and tested]({SITE})
"""

with gr.Blocks(title="Navigate: find a Hyderabad address", analytics_enabled=False) as demo:
    gr.HTML(f"""<div id="nv-head"><h1>Navigate</h1>
<p>Type a Hyderabad address the way you'd type it into a delivery app. A small AI model finds it on the map and tells you how sure it is.</p>
<div class="nv-links"><a href="{SITE}" target="_blank" rel="noopener">Results</a><a href="{REPO}" target="_blank" rel="noopener">Code and method</a></div></div>""")
    box = gr.Textbox(label="Address", lines=2, max_lines=6, max_length=1000, autofocus=True,
                     placeholder="e.g. H No 16-3-166, Raghavendra Colony, near Dominos, Hyderabad 500079")
    with gr.Row():
        clear = gr.Button("Clear", variant="secondary", scale=1, min_width=90)
        go = gr.Button("Find on map", variant="primary", scale=3, min_width=160)
    gr.Examples(examples=[[e] for e in EXAMPLES], inputs=[box], label="Or try one of these")
    mapbox = gr.HTML(map_html())
    result = gr.HTML(card("Your result will appear here."))
    with gr.Accordion("How it works, and its limits", open=False):
        gr.Markdown(HOW)
    gr.HTML('<div id="nv-foot">Map © OpenStreetMap contributors. Places and addresses from OpenStreetMap, Overture Maps, '
            'GHMC and Telangana government data (OpenCity), TGSRTC and Hyderabad Urban Lab. '
            'Addresses you type are not stored.</div>')
    go.click(find, inputs=box, outputs=[mapbox, result], concurrency_limit=1)
    box.submit(find, inputs=box, outputs=[mapbox, result], concurrency_limit=1)
    clear.click(lambda: ("", map_html(), card("Your result will appear here.")), outputs=[box, mapbox, result])

if __name__ == "__main__":
    demo.queue(max_size=20).launch(css=CSS, theme=gr.themes.Default(primary_hue="teal", font=["system-ui", "sans-serif"]),
                                    server_name="0.0.0.0", footer_links=[])
