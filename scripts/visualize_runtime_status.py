#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import socket
import webbrowser
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def to_number(value):
    if value == "" or value is None:
        return None
    try:
        x = float(value)
    except ValueError:
        return value
    if not math.isfinite(x):
        return None
    if abs(x - round(x)) < 1e-12:
        return int(round(x))
    return x


def load_rows(path):
    with path.open() as f:
        return [{k: to_number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def finite_values(rows, key, record=None):
    values = []
    for row in rows:
        if record is not None and row.get("record") != record:
            continue
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            values.append(float(value))
    return values


def mean(values):
    return sum(values) / len(values) if values else None


def percentile(values, q):
    if not values:
        return None
    xs = sorted(values)
    i = (len(xs) - 1) * q
    lo = math.floor(i)
    hi = math.ceil(i)
    if lo == hi:
        return xs[int(i)]
    return xs[lo] * (hi - i) + xs[hi] * (i - lo)


def fmt(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def path_length(rows, x_key, y_key, z_key=None):
    points = []
    for row in rows:
        x, y = row.get(x_key), row.get(y_key)
        z = row.get(z_key) if z_key else 0.0
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and isinstance(z, (int, float)):
            points.append((float(x), float(y), float(z)))
    total = 0.0
    for a, b in zip(points, points[1:]):
        total += math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2)
    return total if points else None


def gap_stats(rows):
    times = sorted(finite_values(rows, "tr"))
    if len(times) < 2:
        return {"rate": None, "max_gap": None, "median_gap": None}
    gaps = [b - a for a, b in zip(times, times[1:]) if b >= a]
    duration = times[-1] - times[0]
    return {
        "rate": (len(times) - 1) / duration if duration > 0 else None,
        "max_gap": max(gaps) if gaps else None,
        "median_gap": percentile(gaps, 0.5),
    }


def make_relative_time(rows):
    times = [r.get("t") for r in rows if isinstance(r.get("t"), (int, float))]
    if not times:
        return rows
    t0 = min(times)
    for row in rows:
        if isinstance(row.get("t"), (int, float)):
            row["tr"] = float(row["t"]) - t0
    return rows


def build_stats(rows):
    rtk = [r for r in rows if r.get("record") == "rtk_raw"]
    frames = [r for r in rows if r.get("record") == "frame"]
    updates = [r for r in rows if str(r.get("record", "")).startswith("gnss_update")]
    compass = [r for r in rows if r.get("record") == "compass_raw"]
    align = [r for r in rows if r.get("record") == "gnss_align"]
    waits = [r for r in rows if str(r.get("record", "")).startswith("gnss_init_wait")]
    accepted = [r for r in updates if r.get("accepted") == 1]
    rejected = [r for r in updates if r.get("accepted") == 0]
    times = finite_values(rows, "tr")
    duration = max(times) - min(times) if times else None
    residual_h = finite_values(updates, "residual_h")
    pos_dx = finite_values(updates, "pos_dx_norm")
    gnss_age = finite_values(updates, "gnss_age")
    process_time = finite_values(frames, "process_time")
    icp_time = finite_values(frames, "icp_time")
    feats_down = finite_values(frames, "feats_down_size")
    map_points = finite_values(frames, "map_points")
    state_yaw = finite_values(frames, "yaw_state_deg")
    compass_yaw = finite_values(compass, "yaw_deg")
    rtk_h_std = []
    raw_h_std = []
    for r in rtk:
        ux, uy = r.get("used_cov_x"), r.get("used_cov_y")
        rx, ry = r.get("raw_cov_x"), r.get("raw_cov_y")
        if isinstance(ux, (int, float)) and isinstance(uy, (int, float)) and ux >= 0 and uy >= 0:
            rtk_h_std.append(math.sqrt(float(ux) + float(uy)))
        if isinstance(rx, (int, float)) and isinstance(ry, (int, float)) and rx >= 0 and ry >= 0:
            raw_h_std.append(math.sqrt(float(rx) + float(ry)))
    rtk_gap = gap_stats(rtk)
    frame_gap = gap_stats(frames)
    compass_gap = gap_stats(compass)
    status_counts = Counter(r.get("status") for r in rtk)
    cov_type_counts = Counter(r.get("cov_type") for r in rtk)
    record_counts = Counter(r.get("record") for r in rows)
    metrics = [
        {"label": "Duration", "value": fmt(duration, 1) + " s", "sub": "log time span"},
        {"label": "RTK Samples", "value": fmt(len(rtk), 0), "sub": f"rate {fmt(rtk_gap['rate'], 2)} Hz"},
        {"label": "Frames", "value": fmt(len(frames), 0), "sub": f"rate {fmt(frame_gap['rate'], 2)} Hz"},
        {"label": "GNSS Updates", "value": fmt(len(accepted), 0), "sub": f"rejected {len(rejected)}"},
        {"label": "Residual P95", "value": fmt(percentile(residual_h, 0.95), 2) + " m", "sub": f"max {fmt(max(residual_h) if residual_h else None, 2)} m"},
        {"label": "RTK H Std Mean", "value": fmt(mean(rtk_h_std), 2) + " m", "sub": f"max {fmt(max(rtk_h_std) if rtk_h_std else None, 2)} m"},
        {"label": "Process P95", "value": fmt(percentile(process_time, 0.95), 4) + " s", "sub": f"ICP p95 {fmt(percentile(icp_time, 0.95), 4)} s"},
        {"label": "Compass Samples", "value": fmt(len(compass), 0), "sub": f"rate {fmt(compass_gap['rate'], 2)} Hz"},
    ]
    table = [
        ["RTK status counts", dict(sorted(status_counts.items()))],
        ["RTK covariance type counts", dict(sorted(cov_type_counts.items()))],
        ["record counts", dict(sorted(record_counts.items()))],
        ["GNSS init wait rows", len(waits)],
        ["GNSS align rows", len(align)],
        ["RTK max gap", fmt(rtk_gap["max_gap"], 3) + " s"],
        ["Frame max gap", fmt(frame_gap["max_gap"], 3) + " s"],
        ["Compass max gap", fmt(compass_gap["max_gap"], 3) + " s"],
        ["GNSS age mean / max", f"{fmt(mean(gnss_age), 3)} / {fmt(max(gnss_age) if gnss_age else None, 3)} s"],
        ["EKF correction mean / p95", f"{fmt(mean(pos_dx), 4)} / {fmt(percentile(pos_dx, 0.95), 4)} m"],
        ["Raw RTK antenna path length", fmt(path_length(rtk, "raw_e", "raw_n", "raw_u"), 3) + " m"],
        ["LIO path length", fmt(path_length(frames, "state_x", "state_y", "state_z"), 3) + " m"],
        ["RTK used horizontal std mean / p95", f"{fmt(mean(rtk_h_std), 3)} / {fmt(percentile(rtk_h_std, 0.95), 3)} m"],
        ["RTK raw horizontal std mean / p95", f"{fmt(mean(raw_h_std), 3)} / {fmt(percentile(raw_h_std, 0.95), 3)} m"],
        ["Features downsampled mean / max", f"{fmt(mean(feats_down), 1)} / {fmt(max(feats_down) if feats_down else None, 0)}"],
        ["Map points final / max", f"{fmt(map_points[-1] if map_points else None, 0)} / {fmt(max(map_points) if map_points else None, 0)}"],
        ["State yaw min / max", f"{fmt(min(state_yaw) if state_yaw else None, 2)} / {fmt(max(state_yaw) if state_yaw else None, 2)} deg"],
        ["Compass yaw min / max", f"{fmt(min(compass_yaw) if compass_yaw else None, 2)} / {fmt(max(compass_yaw) if compass_yaw else None, 2)} deg"],
    ]
    summary_lines = [
        f"rows: {len(rows)}",
        f"record_counts: {dict(record_counts)}",
        f"rtk_status_counts: {dict(status_counts)}",
        f"frame_count: {len(frames)}",
        f"gnss_update: accepted={len(accepted)}, rejected={len(rejected)}",
    ]
    if duration is not None:
        summary_lines.append(f"duration_s: {duration:.3f}")
    if rtk_h_std:
        summary_lines.append(f"rtk_horizontal_std_m: mean={mean(rtk_h_std):.3f}, max={max(rtk_h_std):.3f}")
    if residual_h:
        summary_lines.append(f"gnss_residual_h_m: mean={mean(residual_h):.3f}, p95={percentile(residual_h, 0.95):.3f}, max={max(residual_h):.3f}")
    return {"metrics": metrics, "table": table, "summary": "\n".join(summary_lines)}


def write_dashboard(path, rows, stats):
    payload = {"rows": rows, "stats": stats}
    html = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>FAST-LIO Runtime Sensor Dashboard</title>
  <style>
    :root{
      --bg:#f5f7fa;--panel:#fff;--ink:#1f2937;--muted:#667085;--line:#d7dde7;
      --blue:#1769aa;--green:#1c7c54;--orange:#c76e00;--red:#b42318;--violet:#6d3fbf;--cyan:#087d8f;
    }
    *{box-sizing:border-box}
    body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
    header{padding:18px 24px 12px;background:var(--panel);border-bottom:1px solid var(--line)}
    h1{margin:0 0 4px;font-size:22px;font-weight:750;letter-spacing:0}.sub{color:var(--muted)}
    main{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:14px;padding:16px 24px 28px}
    .card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px;min-width:0}
    .span-3{grid-column:span 3}.span-4{grid-column:span 4}.span-6{grid-column:span 6}.span-8{grid-column:span 8}.span-12{grid-column:span 12}
    .metric .label{font-size:12px;color:var(--muted)}.metric .value{font-size:23px;font-weight:760;margin-top:4px;white-space:nowrap}.metric .subv{font-size:12px;color:var(--muted);margin-top:2px}
    .title{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:8px;font-weight:720}
    svg{width:100%;height:310px;display:block}.small svg{height:238px}.tall svg{height:360px}
    .legend{display:flex;gap:12px;flex-wrap:wrap;align-items:center;color:var(--muted);font-size:12px;margin-top:8px}
    .legend label{display:inline-flex;align-items:center;gap:5px;cursor:pointer}.legend input{margin:0}
    .sw{display:inline-block;width:10px;height:10px;border-radius:2px}
    .toolbar{display:grid;grid-template-columns:1.2fr 1fr 1fr;gap:12px;align-items:end}
    .field label{display:block;font-size:12px;color:var(--muted);margin-bottom:4px}
    input[type=range]{width:100%} input[type=number],select{width:100%;border:1px solid var(--line);border-radius:6px;padding:7px 8px;background:#fff;color:var(--ink)}
    .range-row{display:grid;grid-template-columns:1fr 1fr;gap:10px}.checks{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;color:var(--muted);font-size:12px}
    .checks label{display:inline-flex;align-items:center;gap:5px;cursor:pointer}
    table{width:100%;border-collapse:collapse;font-size:12px}td,th{border-bottom:1px solid var(--line);padding:7px 6px;text-align:left;vertical-align:top}th{color:var(--muted);font-weight:650}
    pre{margin:0;white-space:pre-wrap;color:#344054;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
    .tip{position:fixed;pointer-events:none;background:#111827;color:white;padding:7px 9px;border-radius:6px;font-size:12px;opacity:0;z-index:20;max-width:360px;box-shadow:0 6px 18px rgba(0,0,0,.18)}
    .axis-text{fill:var(--muted);font-size:11px}.grid{stroke:var(--line);stroke-width:1}.cross{stroke:#667085;stroke-width:1;stroke-dasharray:4 4}
    @media(max-width:1000px){main{grid-template-columns:repeat(6,minmax(0,1fr));padding:12px}.span-3,.span-4{grid-column:span 3}.span-6,.span-8,.span-12{grid-column:span 6}.toolbar{grid-template-columns:1fr}}
    @media(max-width:620px){main{grid-template-columns:1fr}.span-3,.span-4,.span-6,.span-8,.span-12{grid-column:span 1}svg{height:260px}.range-row{grid-template-columns:1fr}.metric .value{font-size:20px}}
  </style>
</head>
<body>
<header>
  <h1>FAST-LIO Runtime Sensor Dashboard</h1>
  <div class="sub">runtime_status.csv</div>
</header>
<main>
  <section class="card span-12 toolbar">
    <div>
      <div class="field"><label>Time window</label><input id="startRange" type="range"><input id="endRange" type="range"></div>
      <div class="range-row"><input id="startInput" type="number" step="0.1"><input id="endInput" type="number" step="0.1"></div>
    </div>
    <div class="field"><label>Detail record</label><select id="recordSelect"></select></div>
    <div class="field"><label>Detail metrics</label><div class="checks" id="metricChecks"></div></div>
  </section>
  <section id="metrics" class="span-12" style="display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:14px"></section>
  <section class="card tall span-8"><div class="title">Trajectory</div><svg id="traj"></svg><div class="legend" id="trajLegend"></div></section>
  <section class="card span-4"><div class="title">Detailed Statistics</div><table id="detailTable"></table></section>
  <section class="card small span-6"><div class="title">RTK Status and Covariance</div><svg id="rtk"></svg><div class="legend" id="rtkLegend"></div></section>
  <section class="card small span-6"><div class="title">GNSS Residual and EKF Correction</div><svg id="residual"></svg><div class="legend" id="residualLegend"></div></section>
  <section class="card small span-6"><div class="title">EKF Position/Rotation Covariance</div><svg id="cov"></svg><div class="legend" id="covLegend"></div></section>
  <section class="card small span-6"><div class="title">Sensor Buffers and Feature Count</div><svg id="buffers"></svg><div class="legend" id="buffersLegend"></div></section>
  <section class="card small span-6"><div class="title">Compass and State Yaw</div><svg id="compass"></svg><div class="legend" id="compassLegend"></div></section>
  <section class="card small span-6"><div class="title">Processing Time</div><svg id="time"></svg><div class="legend" id="timeLegend"></div></section>
  <section class="card small span-8"><div class="title">Interactive Metric Explorer</div><svg id="explorer"></svg><div class="legend" id="explorerLegend"></div></section>
  <section class="card span-4"><div class="title">Summary</div><pre id="summary"></pre></section>
</main>
<div class="tip" id="tip"></div>
<script>
const payload = __PAYLOAD__;
const rows = payload.rows, stats = payload.stats;
const C = getComputedStyle(document.documentElement);
const colors = {
  blue:C.getPropertyValue('--blue').trim(), green:C.getPropertyValue('--green').trim(), orange:C.getPropertyValue('--orange').trim(),
  red:C.getPropertyValue('--red').trim(), violet:C.getPropertyValue('--violet').trim(), cyan:C.getPropertyValue('--cyan').trim(),
  line:C.getPropertyValue('--line').trim(), muted:C.getPropertyValue('--muted').trim()
};
const colorCycle = [colors.blue,colors.green,colors.orange,colors.red,colors.violet,colors.cyan];
const finite = v => Number.isFinite(v);
const fmt = (v,n=2) => finite(v) ? v.toFixed(n) : '';
const times = rows.map(r=>r.tr).filter(finite);
let tMin = times.length ? Math.min(...times) : 0, tMax = times.length ? Math.max(...times) : 1;
let windowStart = tMin, windowEnd = tMax;
let active = {};
const records = [...new Set(rows.map(r=>r.record).filter(Boolean))].sort();
const metricKeysByRecord = {};
records.forEach(rec => {
  const keys = new Set();
  rows.filter(r=>r.record===rec).forEach(r => Object.entries(r).forEach(([k,v]) => {
    if(k !== 'record' && k !== 't' && k !== 'tr' && finite(v)) keys.add(k);
  }));
  metricKeysByRecord[rec] = [...keys].sort();
});
const defaultMetricKeys = {
  frame:['state_x','state_y','state_z','feats_down_size'],
  rtk_raw:['status','used_cov_x','used_cov_y','raw_cov_x'],
  compass_raw:['raw_yaw_deg','yaw_deg'],
  gnss_update:['residual_h','pos_dx_norm','gnss_age']
};
const tip = document.getElementById('tip');
function byRecord(name){return rows.filter(r=>r.record===name && inWindow(r))}
function startsWith(prefix){return rows.filter(r=>String(r.record||'').startsWith(prefix) && inWindow(r))}
function inWindow(r){return !finite(r.tr) || (r.tr >= windowStart && r.tr <= windowEnd)}
function valueList(data,key){return data.map(d=>d[key]).filter(finite)}
function ext(a){return [Math.min(...a), Math.max(...a)]}
function pad(e,p=0.08){if(!finite(e[0])||!finite(e[1]))return[0,1]; if(e[0]===e[1])return[e[0]-1,e[1]+1]; const m=(e[1]-e[0])*p; return[e[0]-m,e[1]+m]}
function svgCtx(id){const svg=document.getElementById(id); svg.innerHTML=''; const w=svg.clientWidth||640,h=svg.clientHeight||280; svg.setAttribute('viewBox',`0 0 ${w} ${h}`); return {svg,w,h,m:{l:54,r:18,t:16,b:38}, overlays:[]}}
function add(parent,tag,attrs){const e=document.createElementNS('http://www.w3.org/2000/svg',tag); for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v); parent.appendChild(e); return e}
function path(points){return points.map((p,i)=>`${i?'L':'M'}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(' ')}
function axes(ctx,xd,yd,xlab,ylab){
  const{svg,w,h,m}=ctx, iw=w-m.l-m.r, ih=h-m.t-m.b;
  const sx=x=>m.l+(x-xd[0])/(xd[1]-xd[0])*iw, sy=y=>h-m.b-(y-yd[0])/(yd[1]-yd[0])*ih;
  for(let i=0;i<=4;i++){let x=xd[0]+(xd[1]-xd[0])*i/4,px=sx(x); add(svg,'line',{x1:px,y1:m.t,x2:px,y2:h-m.b,class:'grid'}); add(svg,'text',{x:px,y:h-11,'text-anchor':'middle',class:'axis-text'}).textContent=fmt(x,0);
    let y=yd[0]+(yd[1]-yd[0])*i/4,py=sy(y); add(svg,'line',{x1:m.l,y1:py,x2:w-m.r,y2:py,class:'grid'}); add(svg,'text',{x:m.l-8,y:py+4,'text-anchor':'end',class:'axis-text'}).textContent=fmt(y,1);}
  add(svg,'line',{x1:m.l,y1:h-m.b,x2:w-m.r,y2:h-m.b,stroke:colors.muted}); add(svg,'line',{x1:m.l,y1:m.t,x2:m.l,y2:h-m.b,stroke:colors.muted});
  add(svg,'text',{x:w/2,y:h-1,'text-anchor':'middle',class:'axis-text'}).textContent=xlab;
  add(svg,'text',{x:12,y:h/2,transform:`rotate(-90 12 ${h/2})`,'text-anchor':'middle',class:'axis-text'}).textContent=ylab;
  return{sx,sy,xd,yd};
}
function keyFor(id,label){return id + ':' + label}
function ensureActive(id, series){series.forEach(s=>{const k=keyFor(id,s.label); if(active[k] === undefined) active[k] = true})}
function setLegend(id, chartId, series){
  ensureActive(chartId, series);
  const el=document.getElementById(id); if(!el)return;
  el.innerHTML = series.map(s => {
    const k = keyFor(chartId,s.label), checked = active[k] ? 'checked' : '';
    return `<label><input type="checkbox" data-chart="${chartId}" data-label="${s.label}" ${checked}><span class="sw" style="background:${s.color}"></span>${s.label}</label>`;
  }).join('');
  el.querySelectorAll('input').forEach(box => box.onchange = e => {active[keyFor(e.target.dataset.chart,e.target.dataset.label)] = e.target.checked; redraw();});
}
function attachHover(ctx, points, ylab){
  if(!points.length)return;
  const cross=add(ctx.svg,'line',{x1:0,y1:ctx.m.t,x2:0,y2:ctx.h-ctx.m.b,class:'cross',opacity:0});
  const dots=points.slice(0,8).map(p=>add(ctx.svg,'circle',{r:3,fill:p.color,opacity:0}));
  const rect=add(ctx.svg,'rect',{x:ctx.m.l,y:ctx.m.t,width:ctx.w-ctx.m.l-ctx.m.r,height:ctx.h-ctx.m.t-ctx.m.b,fill:'transparent'});
  rect.addEventListener('mousemove',ev=>{
    const box=ctx.svg.getBoundingClientRect(), mx=(ev.clientX-box.left)*ctx.w/box.width;
    let best=null, bd=Infinity;
    points.forEach(p=>{const d=Math.abs(p.x-mx); if(d<bd){bd=d; best=p;}});
    if(!best)return;
    const nearby = points.filter(p=>Math.abs(p.x-best.x)<7).slice(0,8);
    cross.setAttribute('x1',best.x); cross.setAttribute('x2',best.x); cross.setAttribute('opacity',1);
    dots.forEach((d,i)=>{const p=nearby[i]; if(p){d.setAttribute('cx',p.x); d.setAttribute('cy',p.y); d.setAttribute('fill',p.color); d.setAttribute('opacity',1)} else d.setAttribute('opacity',0)});
    tip.innerHTML = `<b>${fmt(best.t,2)} s</b><br>` + nearby.map(p=>`<span style="color:${p.color}">●</span> ${p.label}: ${fmt(p.value,4)} ${ylab}`).join('<br>');
    tip.style.left = Math.min(ev.clientX+12, window.innerWidth-260) + 'px'; tip.style.top = (ev.clientY+12) + 'px'; tip.style.opacity = 1;
  });
  rect.addEventListener('mouseleave',()=>{cross.setAttribute('opacity',0); dots.forEach(d=>d.setAttribute('opacity',0)); tip.style.opacity=0;});
}
function linePlot(id, series, ylab, legendId){
  setLegend(legendId, id, series);
  const visible = series.filter(s=>active[keyFor(id,s.label)]);
  const ctx=svgCtx(id), xs=visible.flatMap(s=>valueList(s.data,'tr')), ys=visible.flatMap(s=>valueList(s.data,s.key));
  if(!xs.length || !ys.length)return;
  const sc=axes(ctx,pad(ext(xs),.02),pad(ext(ys),.12),'time (s)',ylab), hover=[];
  visible.forEach(s=>{
    const pts=s.data.filter(d=>finite(d.tr)&&finite(d[s.key])).map(d=>({x:sc.sx(d.tr),y:sc.sy(d[s.key]),t:d.tr,value:d[s.key],label:s.label,color:s.color}));
    if(pts.length){add(ctx.svg,'path',{d:path(pts.map(p=>[p.x,p.y])),fill:'none',stroke:s.color,'stroke-width':1.7}); hover.push(...pts);}
  });
  attachHover(ctx, hover, ylab);
}
function trajectory(){
  const rtk=byRecord('rtk_raw'), frames=byRecord('frame'), updates=startsWith('gnss_update');
  const series=[
    {label:'raw RTK antenna ENU',data:rtk,x:'raw_e',y:'raw_n',color:colors.blue},
    {label:'LIO state',data:frames,x:'state_x',y:'state_y',color:colors.green},
    {label:'RTK body odometry',data:updates,x:'meas_x',y:'meas_y',color:colors.orange}
  ];
  setLegend('trajLegend','traj',series);
  const visible=series.filter(s=>active[keyFor('traj',s.label)]);
  const xs=visible.flatMap(s=>valueList(s.data,s.x)), ys=visible.flatMap(s=>valueList(s.data,s.y));
  const ctx=svgCtx('traj'); if(!xs.length||!ys.length)return;
  const sc=axes(ctx,pad(ext(xs)),pad(ext(ys)),'x / East (m)','y / North (m)'), hover=[];
  visible.forEach(s=>{
    const pts=s.data.filter(d=>finite(d[s.x])&&finite(d[s.y])).map(d=>({x:sc.sx(d[s.x]),y:sc.sy(d[s.y]),t:d.tr,value:d[s.x],label:s.label,color:s.color}));
    if(pts.length){add(ctx.svg,'path',{d:path(pts.map(p=>[p.x,p.y])),fill:'none',stroke:s.color,'stroke-width':1.7}); hover.push(...pts);}
  });
  attachHover(ctx, hover, 'x');
}
function drawMetrics(){
  const el=document.getElementById('metrics');
  el.innerHTML = stats.metrics.map(m=>`<section class="card metric"><div class="label">${m.label}</div><div class="value">${m.value}</div><div class="subv">${m.sub}</div></section>`).join('');
}
function drawTable(){
  const rowsHtml = stats.table.map(([k,v]) => `<tr><td>${k}</td><td>${typeof v === 'object' ? JSON.stringify(v) : v}</td></tr>`).join('');
  document.getElementById('detailTable').innerHTML = `<thead><tr><th>Item</th><th>Value</th></tr></thead><tbody>${rowsHtml}</tbody>`;
  document.getElementById('summary').textContent = stats.summary;
}
function initControls(){
  const sr=document.getElementById('startRange'), er=document.getElementById('endRange'), si=document.getElementById('startInput'), ei=document.getElementById('endInput');
  [sr,er].forEach(el=>{el.min=tMin; el.max=tMax; el.step=Math.max((tMax-tMin)/1000,0.01)});
  sr.value=windowStart; er.value=windowEnd; si.value=fmt(windowStart,1); ei.value=fmt(windowEnd,1);
  function sync(){
    windowStart=Math.min(parseFloat(sr.value), parseFloat(er.value)); windowEnd=Math.max(parseFloat(sr.value), parseFloat(er.value));
    si.value=fmt(windowStart,1); ei.value=fmt(windowEnd,1); redraw();
  }
  sr.oninput=sync; er.oninput=sync;
  si.onchange=()=>{sr.value=Math.max(tMin,Math.min(tMax,parseFloat(si.value)||tMin)); sync()};
  ei.onchange=()=>{er.value=Math.max(tMin,Math.min(tMax,parseFloat(ei.value)||tMax)); sync()};
  const select=document.getElementById('recordSelect');
  select.innerHTML = records.map(r=>`<option value="${r}">${r}</option>`).join('');
  select.value = records.includes('frame') ? 'frame' : records[0];
  select.onchange = () => buildMetricChecks();
  buildMetricChecks();
}
function buildMetricChecks(){
  const rec=document.getElementById('recordSelect').value, keys=metricKeysByRecord[rec] || [], defaults=defaultMetricKeys[rec] || keys.slice(0,4);
  const picked=keys.filter(k=>defaults.includes(k)).slice(0,5);
  document.getElementById('metricChecks').innerHTML = keys.slice(0,28).map(k=>`<label><input type="checkbox" value="${k}" ${picked.includes(k)?'checked':''}>${k}</label>`).join('');
  document.querySelectorAll('#metricChecks input').forEach(b=>b.onchange=redraw);
  redraw();
}
function explorer(){
  const rec=document.getElementById('recordSelect').value;
  const keys=[...document.querySelectorAll('#metricChecks input:checked')].map(b=>b.value).slice(0,6);
  const data=byRecord(rec);
  const series=keys.map((k,i)=>({data,key:k,label:k,color:colorCycle[i%colorCycle.length]}));
  linePlot('explorer',series,'value','explorerLegend');
}
function redraw(){
  trajectory();
  const rtk=byRecord('rtk_raw'), frames=byRecord('frame'), updates=startsWith('gnss_update'), compass=byRecord('compass_raw');
  linePlot('rtk',[
    {data:rtk,key:'status',color:colors.blue,label:'NavSatFix status'},
    {data:rtk,key:'used_cov_x',color:colors.orange,label:'used cov X'},
    {data:rtk,key:'used_cov_y',color:colors.red,label:'used cov Y'},
    {data:rtk,key:'raw_cov_x',color:colors.violet,label:'raw cov X'}
  ], 'status / cov', 'rtkLegend');
  linePlot('residual',[
    {data:updates,key:'residual_h',color:colors.red,label:'horizontal residual'},
    {data:updates,key:'residual_z',color:colors.orange,label:'vertical residual'},
    {data:updates,key:'pos_dx_norm',color:colors.green,label:'EKF position correction'},
    {data:updates,key:'gnss_age',color:colors.blue,label:'GNSS age'}
  ], 'm / s', 'residualLegend');
  linePlot('cov',[
    {data:frames,key:'p_pos_x',color:colors.blue,label:'P position X'},
    {data:frames,key:'p_pos_y',color:colors.green,label:'P position Y'},
    {data:frames,key:'p_pos_z',color:colors.orange,label:'P position Z'},
    {data:frames,key:'p_rot_x',color:colors.violet,label:'P rotation X'},
    {data:frames,key:'p_rot_y',color:colors.cyan,label:'P rotation Y'},
    {data:frames,key:'p_rot_z',color:colors.red,label:'P rotation Z'}
  ], 'cov', 'covLegend');
  linePlot('buffers',[
    {data:frames,key:'imu_buffer_size',color:colors.blue,label:'IMU buffer'},
    {data:frames,key:'gnss_buffer_size',color:colors.orange,label:'GNSS buffer'},
    {data:frames,key:'compass_buffer_size',color:colors.violet,label:'compass buffer'},
    {data:frames,key:'feats_undistort_size',color:colors.cyan,label:'undistorted features'},
    {data:frames,key:'feats_down_size',color:colors.green,label:'downsampled features'}
  ], 'count', 'buffersLegend');
  linePlot('compass',[
    {data:compass,key:'raw_yaw_deg',color:colors.orange,label:'raw compass yaw'},
    {data:compass,key:'yaw_deg',color:colors.blue,label:'corrected yaw'},
    {data:frames,key:'yaw_state_deg',color:colors.green,label:'LIO state yaw'}
  ], 'deg', 'compassLegend');
  linePlot('time',[
    {data:frames,key:'process_time',color:colors.blue,label:'frame process time'},
    {data:frames,key:'icp_time',color:colors.green,label:'ICP time'}
  ], 's', 'timeLegend');
  explorer();
}
drawMetrics(); drawTable(); initControls();
window.addEventListener('resize', redraw);
</script>
</body>
</html>
"""
    path.write_text(html.replace("__PAYLOAD__", json.dumps(payload, allow_nan=False)))


def main():
    parser = argparse.ArgumentParser(description="Visualize FAST-LIO runtime sensor status CSV.")
    parser.add_argument("log", nargs="?", default="src/FAST_LIO/Log/runtime_status.csv", help="runtime_status.csv path")
    parser.add_argument("--out-dir", default="runtime_log_results", help="output directory")
    parser.add_argument("--show", action="store_true", help="open generated dashboard")
    parser.add_argument("--serve", action="store_true", help="serve dashboard on localhost")
    parser.add_argument("--port", type=int, default=8766, help="HTTP port for --serve")
    args = parser.parse_args()

    log_path = Path(args.log).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = make_relative_time(load_rows(log_path))
    stats = build_stats(rows)
    html_path = out_dir / (log_path.stem + "_dashboard.html")
    summary_path = out_dir / (log_path.stem + "_summary.txt")
    write_dashboard(html_path, rows, stats)
    summary_path.write_text(stats["summary"] + "\n")
    print(stats["summary"])
    print(f"wrote: {html_path}")
    print(f"wrote: {summary_path}")

    if args.serve:
        os.chdir(out_dir)
        host = "127.0.0.1"
        try:
            server = ThreadingHTTPServer((host, args.port), SimpleHTTPRequestHandler)
        except OSError:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind((host, 0))
                args.port = sock.getsockname()[1]
            server = ThreadingHTTPServer((host, args.port), SimpleHTTPRequestHandler)
        url = f"http://{host}:{args.port}/{html_path.name}"
        print(f"serving: {url}")
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nserver stopped")
    elif args.show:
        webbrowser.open(html_path.as_uri())


if __name__ == "__main__":
    main()
