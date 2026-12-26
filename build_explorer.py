#!/usr/bin/env python3
"""Make index.html, the interactive explorer of the paper's tables, and test its first state against the paper.

    python3 build_explorer.py        reads the CSV tables beside it, writes index.html; exit 1 if a figure differs

Python 3 and its standard library only. The page holds its data and code; it loads nothing from any other address.
Estimators, as in the paper: for every group of crawls, each crawl's kept and cut pages set to their exact counts, with
the shares within them from one file per crawl in 2013 to 2023 and from the stratified estimate of the row groups in 2024
and 2025. The test compares the page's first state, and the paper's figures for the two groups of crawls, with the text.
"""
# Written with assistance from Claude, a model of Anthropic.
import csv, json, math, pathlib, sys

H = pathlib.Path(__file__).resolve().parent
R = lambda n: list(csv.DictReader(open(H / n, encoding="utf-8")))
year = lambda c: int(c.split("-")[2])
P = {r["crawl"]: (int(r["score2_pages"]), int(r["fineweb_edu_pages"])) for r in R("pages_by_crawl.csv")}
OLD = sorted(c for c in P if year(c) <= 2023); NEW = sorted(c for c in P if year(c) >= 2024)
N = {(r["crawl"], r["stratum"]): int(r["pages"]) for r in R("newer_crawls_strata.csv")}
half_even = lambda v: round(min(max(v, 0.0), 5.0))
half_up = lambda v: math.floor(min(max(v, 0.0), 5.0) + 0.5)
kept = lambda v: half_even(v) >= 3          # the published int_score; it agrees for every row read

cnt = {}
for r in R("score_counts.csv"): cnt.setdefault((r["crawl"], r["part"]), {})[float(r["score"])] = int(r["pages_read"])
GRID = sorted({v for d in cnt.values() for v in d})


def stratified(c):
    E = {}
    for (cc, part), d in cnt.items():
        if cc == c:
            f = N[(c, part)] / sum(d.values())
            for v, k in d.items(): E[v] = E.get(v, 0.0) + k * f
    return E


def to_counts(E, c):
    s2, edu = P[c]; k = sum(x for v, x in E.items() if kept(v)); u = sum(x for v, x in E.items() if not kept(v))
    return {v: x * (edu / k if kept(v) else (s2 - edu) / u) for v, x in E.items()}


def add(into, E):
    for v, x in E.items(): into[v] = into.get(v, 0.0) + x


dist = {"old": {}, "new": {}, "all": {}}
for c in OLD:
    E = to_counts({v: float(x) for v, x in cnt[(c, "file")].items()}, c); add(dist["old"], E); add(dist["all"], E)
for c in NEW:
    E = to_counts(stratified(c), c); add(dist["new"], E); add(dist["all"], E)

# lengths: per score value, the weighted pages, those longer than 510 tokens, the tokens read and all tokens, and a histogram
EDGES = [128, 256, 384, 510, 768, 1024, 1536, 2048, 3072, 4096]
bin_of = lambda L: next((i for i, e in enumerate(EDGES) if L <= e), len(EDGES))
old_rows = [(r["crawl"], float(r["score"]), int(r["int_score"]), int(r["text_tokens"]), "file") for r in R("older_crawls_lengths.csv")]
new_rows = [(r["crawl"], float(r["score"]), int(r["int_score"]), int(r["text_tokens"]), r["stratum"]) for r in R("newer_crawls_lengths.csv")]
nk, nc = {}, {}
for r in old_rows + new_rows: (nk if r[2] >= 3 else nc)[r[0]] = (nk if r[2] >= 3 else nc).get(r[0], 0) + 1
by_crawl = lambda r: P[r[0]][1] / nk[r[0]] if r[2] >= 3 else (P[r[0]][0] - P[r[0]][1]) / nc[r[0]]
weight = {"old": by_crawl, "new": by_crawl, "all": by_crawl}
LEN = {}
for p, rows in (("old", old_rows), ("new", new_rows), ("all", old_rows + new_rows)):
    acc = {}
    for r in rows:
        w = weight[p](r); a = acc.setdefault(r[1], [0.0, 0.0, 0.0, 0.0] + [0.0] * (len(EDGES) + 1)); L = r[3]
        a[0] += w; a[1] += w * (L > 510); a[2] += w * min(L, 510); a[3] += w * L; a[4 + bin_of(L)] += w
    LEN[p] = acc


def state(t, mode, p):
    Rf = {"even": half_even, "up": half_up, "none": lambda v: v}[mode]
    stays = lambda v: Rf(v) >= t
    D = dist[p]; total = sum(D.values()); stay = sum(x for v, x in D.items() if stays(v))
    through = sum(x for v, x in D.items() if stays(v) and v < t)
    mid = math.ceil(t) - 0.5; tie = D.get(mid, 0.0) if mode != "none" else 0.0
    A = [a for v, a in LEN[p].items() if stays(v)]
    W = sum(a[0] for a in A); long_ = sum(a[1] for a in A) / W * 100 if W else 0; read = sum(a[2] for a in A) / sum(a[3] for a in A) * 100 if W else 0
    return dict(total=total, stay=stay, go=total - stay, through=through, tie=tie, tie_stays=stays(mid), long=long_, read=read)


def pages(x):
    if x >= 1e9: return f"{x / 1e9:.2f} billion"
    if x >= 1e8: return f"{x / 1e6:.0f} million"
    if x >= 1e6: return f"{x / 1e6:.1f} million"
    return f"{x:,.0f}"


# ---------------------------------------------------------------- the test: the paper's figures
fails = []
def want(label, got, printed):
    if got != printed: fails.append(f"{label}: the page would show {got}, the paper prints {printed}")
s = state(3.0, "even", "all")
want("stay", pages(s["stay"]), "1.53 billion"); want("stay only through the rounding", pages(s["through"]), "869 million")
want("share of those that stay", f"{s['through'] / s['stay'] * 100:.1f}%", "57.0%"); want("pages at exactly 2.5", pages(s["tie"]), "38.3 million")
want("kept pages longer than 510 tokens", f"about {s['long']:.0f}%", "about 60%"); want("share of their text read", f"about {s['read']:.0f}%", "about 42%")
want("all pages in FineWeb-Edu-score-2", pages(s["total"]), "6.95 billion"); want("pages that go", pages(s["go"]), "5.42 billion")
for p, cut, band, above, bk, lg, rd in (("old", "78.4%", "12.4%", "9.2%", "57.2%", "58.4%", "42.0%"), ("new", "76.3%", "13.2%", "10.5%", "55.8%", "66.5%", "42.6%")):
    s = state(3.0, "even", p)
    want(f"{p}: cut", f"{s['go'] / s['total'] * 100:.1f}%", cut); want(f"{p}: kept only by rounding", f"{s['through'] / s['total'] * 100:.1f}%", band)
    want(f"{p}: 3.0 or more", f"{(s['stay'] - s['through']) / s['total'] * 100:.1f}%", above); want(f"{p}: below 3 among kept", f"{s['through'] / s['stay'] * 100:.1f}%", bk)
    want(f"{p}: longer than 510", f"{s['long']:.1f}%", lg); want(f"{p}: text read", f"{s['read']:.1f}%", rd)
want("new: pages at 2.5", pages(state(3.0, "even", "new")["tie"]), "6.3 million")
if fails:
    print("build_explorer.py: the first state does not show the paper's figures:"); [print("  " + f) for f in fails]; sys.exit(1)

# ---------------------------------------------------------------- the page
data = {"grid": GRID, "dist": {p: [round(dist[p].get(v, 0.0), 1) for v in GRID] for p in dist},
        "len": {p: [[round(x, 3) for x in LEN[p].get(v, [0.0] * (4 + len(EDGES) + 1))] for v in GRID] for p in LEN}, "edges": EDGES}
first = state(3.0, "even", "all")
TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FineWeb-Edu Threshold Explorer</title>
<link rel="icon" href="data:,">
<style>
html[data-theme="light"]{--bg:#fbfcfd;--card:#fff;--alt:#f3f6f9;--line:#dde3ea;--text:#2d3748;--muted:#5a6778;--head:#1f3a5f;--accent:#2f6aa3;--go:#d5dce5;--stay:#3d6b99;--band:#93b4d6;--tie:#c0504d;--note:#fff8e6;--notel:#e8d7a6}
html[data-theme="dark"]{--bg:#12171f;--card:#19202b;--alt:#1d2531;--line:#2c3746;--text:#e3e8ef;--muted:#a3aebc;--head:#dbe6f3;--accent:#7fb2e5;--go:#3a4555;--stay:#7aa7d6;--band:#3f6a94;--tie:#e07b78;--note:#2a2617;--notel:#4d4425}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;line-height:1.5}
.wrap{max-width:1040px;margin:0 auto;padding:22px 16px 48px}
header{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:flex-start}
h1{font-size:1.45rem;color:var(--head);margin:0 0 4px}
h2{font-size:1.1rem;color:var(--head);margin:30px 0 6px;padding-top:12px;border-top:2px solid var(--line)}
p{margin:6px 0}
.muted{color:var(--muted);font-size:.92rem}
a{color:var(--accent)}
button{font:inherit}
.theme{border:1px solid var(--line);background:var(--card);color:var(--text);border-radius:6px;padding:6px 10px;cursor:pointer;font-size:.85rem}
.controls{display:flex;flex-wrap:wrap;gap:18px;margin:14px 0 8px;padding:14px;background:var(--alt);border:1px solid var(--line);border-radius:10px}
.ctl{min-width:220px;flex:1}
.ctl .lab{display:block;font-size:.78rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:600;margin-bottom:6px}
.seg{display:inline-flex;flex-wrap:wrap;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.seg button{border:0;background:var(--card);color:var(--text);padding:8px 12px;cursor:pointer;font-size:.9rem}
.seg button+button{border-left:1px solid var(--line)}
.seg button[aria-pressed="true"]{background:var(--accent);color:#fff}
input[type=range]{width:100%;accent-color:var(--accent)}
.cutval{font-variant-numeric:tabular-nums;font-weight:600}
.state{margin:10px 0;padding:9px 12px;border-radius:8px;border:1px solid var(--notel);background:var(--note);font-size:.92rem}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;margin:12px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.card .k{font-size:.78rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
.card .v{font-size:1.35rem;font-weight:650;color:var(--head);font-variant-numeric:tabular-nums}
.card .s{font-size:.85rem;color:var(--muted)}
.chart{width:100%;height:auto;display:block;background:var(--card);border:1px solid var(--line);border-radius:10px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:.85rem;color:var(--muted);margin:8px 0}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
footer{margin-top:34px;font-size:.85rem;color:var(--muted)}
@media (max-width:560px){h1{font-size:1.2rem}.card .v{font-size:1.15rem}.seg button{padding:7px 9px;font-size:.85rem}}
@media (prefers-reduced-motion:no-preference){.seg button,.theme{transition:background .15s}}
</style>
</head>
<body>
<div class="wrap">
<header>
<div>
<h1>FineWeb-Edu Threshold Explorer</h1>
<p class="muted">Which pages of FineWeb-Edu-score-2 a threshold on the educational score keeps, worked out from the tables of the paper <a href="https://doi.org/10.5281/zenodo.21740081">Admission to FineWeb-Edu</a> (version 1.2; the link is the DOI of all versions). Page counts and newer crawls: 24 December 2026. Scores of the crawls of 2013 to 2023: a sample of August 2026.</p>
</div>
<button class="theme" id="theme" type="button" aria-label="Switch between light and dark">Light or dark</button>
</header>

<p>A small classifier gives every page a score for educational value from 0 to 5. FineWeb-Edu keeps a page when its score, rounded to a whole number, is 3 or more. The page below lets a reader move the cutoff, change the rounding and choose the crawls.</p>

<div class="controls">
<div class="ctl"><span class="lab" id="lab-cut">Cutoff: <span class="cutval" id="cutval">3</span></span>
<input type="range" id="cut" min="0" max="1" step="1" value="0" aria-labelledby="lab-cut"></div>
<div class="ctl"><span class="lab">Rounding</span><div class="seg" id="mode">
<button type="button" data-v="even" aria-pressed="true">As the filter does it</button><button type="button" data-v="up" aria-pressed="false">Ties up</button><button type="button" data-v="none" aria-pressed="false">None</button></div></div>
<div class="ctl"><span class="lab">Crawls</span><div class="seg" id="crawls">
<button type="button" data-v="all" aria-pressed="true">All</button><button type="button" data-v="old" aria-pressed="false">2013 to 2023</button><button type="button" data-v="new" aria-pressed="false">2024 and 2025</button></div></div>
</div>

<div class="state" id="state">__STATE__</div>

<h2>What stays and what goes</h2>
<div class="cards">
<div class="card"><div class="k">Stay</div><div class="v" id="v-stay">__STAY__</div><div class="s" id="s-stay">__STAYS__</div></div>
<div class="card"><div class="k">Go</div><div class="v" id="v-go">__GO__</div><div class="s" id="s-go">__GOS__</div></div>
<div class="card"><div class="k">Stay only through the rounding</div><div class="v" id="v-through">__THROUGH__</div><div class="s" id="s-through">__THROUGHS__</div></div>
<div class="card"><div class="k">At the tie</div><div class="v" id="v-tie">__TIE__</div><div class="s" id="s-tie">__TIES__</div></div>
</div>
<svg class="chart" id="chart" viewBox="0 0 1000 320" role="img" aria-label="Pages by score: those that go, those that stay only through the rounding, those that stay with a score at or above the cutoff, and the tie"></svg>
<div class="legend"><span><span class="sw" style="background:var(--go)"></span>Go</span><span><span class="sw" style="background:var(--band)"></span>Stay only through the rounding</span><span><span class="sw" style="background:var(--stay)"></span>Stay, score at or above the cutoff</span><span><span class="sw" style="background:var(--tie)"></span>The tie</span></div>
<p class="muted">One bar for each score that occurs; the scores lie on a grid, because the classifier computed them in bfloat16, and the grid is finer below 2 and coarser above 4. Heights are pages per unit of score, estimated from the samples.</p>

<h2>Long pages: the first 510 tokens against the length</h2>
<p>The classifier reads only the first 510 tokens of a page. Of the pages that stay:</p>
<div class="cards">
<div class="card"><div class="k">Longer than 510 tokens</div><div class="v" id="v-long">__LONG__</div><div class="s">of the pages that stay (estimate)</div></div>
<div class="card"><div class="k">Text the classifier reads</div><div class="v" id="v-read">__READ__</div><div class="s">of all their text (estimate)</div></div>
</div>
<svg class="chart" id="lchart" viewBox="0 0 1000 280" role="img" aria-label="Pages that stay, by length in tokens, with the 510-token limit marked"></svg>
<div class="legend"><span><span class="sw" style="background:var(--stay)"></span>Read in full</span><span><span class="sw" style="background:var(--band)"></span>Cut short after 510 tokens</span></div>
<p class="muted">Lengths in the classifier's own tokens, from the length samples of the paper (188,000 pages of the older crawls and 30,720 of the newer).</p>

<footer>
<p>Made by build_explorer.py from the CSV tables of the paper's record; the page loads nothing from any other address. Page counts of all crawls are exact; everything else comes from samples and is an estimate. Licence: CC BY 4.0.</p>
<p>The page was written with the assistance of Claude, a model of Anthropic; the paper names every model that helped and the interests of their makers.</p>
</footer>
</div>
<script>
const D = __DATA__;
const G = D.grid, EDGES = D.edges;
const st = {i: G.indexOf(3), mode: "even", p: "all"};
const $ = id => document.getElementById(id);
function rEven(x){x=Math.min(Math.max(x,0),5);const f=Math.floor(x),d=x-f;if(d>0.5)return f+1;if(d<0.5)return f;return f%2===0?f:f+1;}
function rUp(x){x=Math.min(Math.max(x,0),5);return Math.floor(x+0.5);}
const RF = {even:rEven, up:rUp, none:x=>x};
function pages(x){if(x>=1e9)return (x/1e9).toFixed(2)+" billion";if(x>=1e8)return Math.round(x/1e6)+" million";if(x>=1e6)return (x/1e6).toFixed(1)+" million";return Math.round(x).toLocaleString("en-GB");}
function pc(x,dec){return x.toFixed(dec)+"%";}
function compute(){
  const t=G[st.i], R=RF[st.mode], dist=D.dist[st.p], L=D.len[st.p];
  let total=0,stay=0,through=0,W=0,Wl=0,Rd=0,Tt=0;const hist=new Array(EDGES.length+1).fill(0);
  const cls=[];
  for(let j=0;j<G.length;j++){const v=G[j],x=dist[j];total+=x;const s=R(v)>=t;
    let c="go";if(s){stay+=x;if(v<t){through+=x;c="band";}else c="stay";}
    if(st.mode!=="none"&&v===Math.ceil(t)-0.5)c="tie";cls.push(c);
    if(s){const a=L[j];W+=a[0];Wl+=a[1];Rd+=a[2];Tt+=a[3];for(let b=0;b<hist.length;b++)hist[b]+=a[4+b];}}
  const mid=Math.ceil(t)-0.5,mj=G.indexOf(mid),tie=(st.mode!=="none"&&mj>=0)?dist[mj]:0,tieStays=(st.mode!=="none")&&R(mid)>=t;
  return {t,total,stay,go:total-stay,through,tie,tieStays,mid,long:W?Wl/W*100:0,read:Tt?Rd/Tt*100:0,hist,cls};
}
const PERIOD={all:"all 110 crawls",old:"the 94 crawls of 2013 to 2023",new:"the 16 crawls of 2024 and 2025"};
function render(){
  const r=compute(), paper=(r.t===3&&st.mode==="even"), first=paper&&st.p==="all";
  $("cutval").textContent=String(r.t);
  $("state").textContent= first ? "This first state shows the paper's figures for all 110 crawls: cutoff 3, rounded as the filter does it. Counts of the pages that stay and go are exact; the others are estimates."
    : paper ? "At cutoff 3 with the filter's rounding the paper gives these shares for "+PERIOD[st.p]+". Page counts are estimates."
    : "Worked out from the same tables, not discussed in the paper. Page counts are estimates.";
  const share=(x)=>first?"":pc(x/r.total*100,1)+" ";
  $("v-stay").textContent=pages(r.stay); $("s-stay").textContent=first?"of the "+pages(r.total)+" pages of FineWeb-Edu-score-2 in all 110 crawls (exact count)":share(r.stay)+"of the "+pages(r.total)+" pages of FineWeb-Edu-score-2 in "+PERIOD[st.p];
  $("v-go").textContent=pages(r.go); $("s-go").textContent=first?"the other pages of FineWeb-Edu-score-2 (exact count)":share(r.go)+"of those pages";
  $("v-through").textContent=(st.mode==="none"||r.stay===0)?"none":pages(r.through); $("s-through").textContent=st.mode==="none"?"without rounding no page passes below the cutoff":r.stay===0?"no page stays at this cutoff":pc(r.through/r.stay*100,1)+" of the pages that stay; their score lies below the cutoff";
  if(st.mode==="none"||r.tie===0){$("v-tie").textContent="none";$("s-tie").textContent=st.mode==="none"?"without rounding there is no tie":"no page has the score "+r.mid;}
  else{$("v-tie").textContent=pages(r.tie);$("s-tie").textContent="pages at exactly "+r.mid+"; "+(r.tieStays?"this rounding keeps them":"this rounding sends them down")+" (estimate)";}
  if(r.stay===0){$("v-long").textContent="none";$("v-read").textContent="none";}
  else{$("v-long").textContent=st.p==="all"?"about "+r.long.toFixed(0)+"%":pc(r.long,1); $("v-read").textContent=st.p==="all"?"about "+r.read.toFixed(0)+"%":pc(r.read,1);}
  drawScores(r); drawLengths(r, first);
}
function fk(s){const w=s.getBoundingClientRect().width||1000;return Math.min(2.6,Math.max(1,1000/w*0.75));}
function svg(tag,attrs,parent){const e=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const k in attrs)e.setAttribute(k,attrs[k]);parent.appendChild(e);return e;}
function drawScores(r){
  const s=$("chart");s.textContent="";const W=1000,H=320,L=50,B=36,T=12,raw=D.dist[st.p];
  const dist=raw.map((x,j)=>{const lo=j>0?(G[j]-G[j-1])/2:(G[1]-G[0])/2,hi=j<G.length-1?(G[j+1]-G[j])/2:(G[j]-G[j-1])/2;return x/(lo+hi);});const mx=Math.max(...dist);
  const x0=G[0],x1=G[G.length-1],X=v=>L+(v-x0)/(x1-x0)*(W-L-12),bw=Math.max(1.2,(W-L-12)/G.length*0.9);
  const col={go:"var(--go)",band:"var(--band)",stay:"var(--stay)",tie:"var(--tie)"};
  for(let j=0;j<G.length;j++){const h=dist[j]/mx*(H-B-T);svg("rect",{x:X(G[j])-bw/2,y:H-B-h,width:bw,height:Math.max(h,0),fill:col[r.cls[j]]},s);}
  svg("line",{x1:L,y1:H-B,x2:W-12,y2:H-B,stroke:"var(--line)"},s);
  const k=fk(s);
  for(let v=2;v<=5;v++){if(v<x0||v>x1)continue;svg("line",{x1:X(v),y1:H-B,x2:X(v),y2:H-B+5,stroke:"var(--muted)"},s);const tx=svg("text",{x:X(v),y:H-B+8+12*k,"text-anchor":"middle","font-size":String(14*k),fill:"var(--muted)"},s);tx.textContent=String(v);}
  const cx=X(r.t);svg("line",{x1:cx,y1:T,x2:cx,y2:H-B,stroke:"var(--accent)","stroke-dasharray":"5 4","stroke-width":"2"},s);
  const lt=svg("text",{x:Math.min(cx+6,W-150*k),y:T+14*k,"font-size":String(14*k),fill:"var(--accent)"},s);lt.textContent="cutoff "+r.t;
  const yl=svg("text",{x:8,y:T+10*k,"font-size":String(13*k),fill:"var(--muted)"},s);yl.textContent="pages";
}
function drawLengths(r, first){
  const s=$("lchart");s.textContent="";const W=1000,H=280,L=20,B=44,T=34,n=r.hist.length,tot=r.hist.reduce((a,b)=>a+b,0)||1;
  const bw=(W-2*L)/n,mx=Math.max(...r.hist)/tot||1;
  const k=fk(s),narrow=k>1.3;
  const lab=narrow?["128","256","384","510","768","1k","1.5k","2k","3k","4k","more"]:["up to 128","129 to 256","257 to 384","385 to 510","511 to 768","769 to 1,024","1,025 to 1,536","1,537 to 2,048","2,049 to 3,072","3,073 to 4,096","more"];
  for(let b=0;b<n;b++){const h=r.hist[b]/tot/mx*(H-B-T-14);const x=L+b*bw+4;svg("rect",{x:x,y:H-B-h,width:bw-8,height:Math.max(h,0),fill:b<4?"var(--stay)":"var(--band)"},s);
    const tx=svg("text",{x:x+(bw-8)/2,y:H-B+6+11*k,"text-anchor":"middle","font-size":String(11*k),fill:"var(--muted)"},s);tx.textContent=lab[b];
    if(!first&&r.stay>0&&!narrow){const pv=svg("text",{x:x+(bw-8)/2,y:H-B-h-4,"text-anchor":"middle","font-size":String(11*k),fill:"var(--muted)"},s);pv.textContent=(r.hist[b]/tot*100).toFixed(0)+"%";}}
  const cx=L+4*bw;svg("line",{x1:cx,y1:T,x2:cx,y2:H-B,stroke:"var(--accent)","stroke-dasharray":"5 4","stroke-width":"2"},s);
  const t2=svg("text",{x:narrow?W-8:cx+6,y:6+13*k,"text-anchor":narrow?"end":"start","font-size":String(13*k),fill:"var(--accent)"},s);t2.textContent=narrow?"510 tokens":"510 tokens: the classifier reads up to here";
  if(!narrow){const t3=svg("text",{x:W/2,y:H-6,"text-anchor":"middle","font-size":String(12*k),fill:"var(--muted)"},s);t3.textContent="length in tokens; share of the pages that stay";}
}
function seg(id,key){$(id).addEventListener("click",e=>{const b=e.target.closest("button");if(!b)return;st[key]=b.dataset.v;for(const x of $(id).querySelectorAll("button"))x.setAttribute("aria-pressed",String(x===b));render();});}
seg("mode","mode");seg("crawls","p");
const cut=$("cut");cut.max=String(G.length-1);cut.value=String(st.i);cut.addEventListener("input",()=>{st.i=Number(cut.value);render();});
window.addEventListener("resize",()=>{clearTimeout(window.rzTimer);window.rzTimer=setTimeout(render,150);});
function setTheme(t){document.documentElement.setAttribute("data-theme",t);}
const mq=window.matchMedia?window.matchMedia("(prefers-color-scheme: dark)"):null;setTheme(mq&&mq.matches?"dark":"light");
$("theme").addEventListener("click",()=>setTheme(document.documentElement.getAttribute("data-theme")==="dark"?"light":"dark"));
render();
</script>
</body>
</html>
"""
fill = {"__STATE__": "This first state shows the paper's figures for all 110 crawls: cutoff 3, rounded as the filter does it. Counts of the pages that stay and go are exact; the others are estimates.",
        "__STAY__": pages(first["stay"]), "__STAYS__": f"of the {pages(first['total'])} pages of FineWeb-Edu-score-2 in all 110 crawls (exact count)",
        "__GO__": pages(first["go"]), "__GOS__": "the other pages of FineWeb-Edu-score-2 (exact count)",
        "__THROUGH__": pages(first["through"]), "__THROUGHS__": f"{first['through'] / first['stay'] * 100:.1f}% of the pages that stay; their score lies below the cutoff",
        "__TIE__": pages(first["tie"]), "__TIES__": "pages at exactly 2.5; this rounding sends them down (estimate)",
        "__LONG__": f"about {first['long']:.0f}%", "__READ__": f"about {first['read']:.0f}%", "__DATA__": json.dumps(data, separators=(",", ":"))}
out = TEMPLATE
for k, v in fill.items(): out = out.replace(k, v)
assert "__" not in out.replace("__DATA__", ""), "a placeholder was left"
(H / "index.html").write_text(out, encoding="utf-8")
print(f"build_explorer.py: index.html written ({len(out.encode()):,} bytes); its first state shows the paper's figures (1.53 billion stay, 869 million or 57.0% only through the rounding, 38.3 million at 2.5).")
