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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rosbag


WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def llh_to_ecef(lat_deg, lon_deg, alt):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat) ** 2)
    return np.array(
        [
            (n + alt) * math.cos(lat) * math.cos(lon),
            (n + alt) * math.cos(lat) * math.sin(lon),
            (n * (1.0 - WGS84_E2) + alt) * math.sin(lat),
        ]
    )


def ecef_to_enu(ecef, ref_lat_deg, ref_lon_deg, ref_ecef):
    lat = math.radians(ref_lat_deg)
    lon = math.radians(ref_lon_deg)
    d = ecef - ref_ecef
    slat, clat = math.sin(lat), math.cos(lat)
    slon, clon = math.sin(lon), math.cos(lon)
    return np.array(
        [
            -slon * d[0] + clon * d[1],
            -slat * clon * d[0] - slat * slon * d[1] + clat * d[2],
            clat * clon * d[0] + clat * slon * d[1] + slat * d[2],
        ]
    )


def safe_std_from_cov(cov):
    if cov is None or cov < 0 or not math.isfinite(cov):
        return float("nan")
    return math.sqrt(cov)


def read_bag(bag_path, fix_topic, gpgga_topic, vel_topic):
    fixes = []
    gpgga_by_time = []
    vel = []

    with rosbag.Bag(str(bag_path)) as bag:
        for topic, msg, _ in bag.read_messages(topics=[fix_topic, gpgga_topic, vel_topic]):
            if topic == fix_topic:
                fixes.append(
                    {
                        "t": msg.header.stamp.to_sec(),
                        "status": int(msg.status.status),
                        "lat": float(msg.latitude),
                        "lon": float(msg.longitude),
                        "alt": float(msg.altitude),
                        "cov_x": float(msg.position_covariance[0]),
                        "cov_y": float(msg.position_covariance[4]),
                        "cov_z": float(msg.position_covariance[8]),
                        "cov_type": int(msg.position_covariance_type),
                    }
                )
            elif topic == gpgga_topic:
                gpgga_by_time.append(
                    {
                        "t": msg.header.stamp.to_sec(),
                        "gps_qual": int(msg.gps_qual),
                        "num_sats": int(msg.num_sats),
                        "hdop": float(msg.hdop),
                        "alt": float(msg.alt),
                    }
                )
            elif topic == vel_topic:
                vx = float(msg.twist.linear.x)
                vy = float(msg.twist.linear.y)
                vz = float(msg.twist.linear.z)
                vel.append(
                    {
                        "t": msg.header.stamp.to_sec(),
                        "vx": vx,
                        "vy": vy,
                        "vz": vz,
                        "valid": math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz),
                    }
                )

    return fixes, gpgga_by_time, vel


def attach_nearest_gpgga(fixes, gpgga):
    if not fixes or not gpgga:
        return
    gpgga_times = np.array([g["t"] for g in gpgga])
    for f in fixes:
        j = int(np.argmin(np.abs(gpgga_times - f["t"])))
        if abs(gpgga[j]["t"] - f["t"]) <= 0.2:
            f.update(gpgga[j])
        else:
            f.update({"gps_qual": None, "num_sats": None, "hdop": None, "gpgga_alt": None})


def compute_enu_and_motion(fixes):
    if not fixes:
        return
    ref = fixes[0]
    ref_ecef = llh_to_ecef(ref["lat"], ref["lon"], ref["alt"])
    last = None
    dist_acc = 0.0
    for f in fixes:
        enu = ecef_to_enu(llh_to_ecef(f["lat"], f["lon"], f["alt"]), ref["lat"], ref["lon"], ref_ecef)
        f["e"], f["n"], f["u"] = [float(v) for v in enu]
        f["std_x"] = safe_std_from_cov(f["cov_x"])
        f["std_y"] = safe_std_from_cov(f["cov_y"])
        f["std_z"] = safe_std_from_cov(f["cov_z"])
        f["std_h"] = math.sqrt(max(f["cov_x"], 0.0) + max(f["cov_y"], 0.0))
        if last is None:
            f["dt"] = float("nan")
            f["step_h"] = 0.0
            f["speed_h"] = float("nan")
        else:
            f["dt"] = f["t"] - last["t"]
            f["step_h"] = math.hypot(f["e"] - last["e"], f["n"] - last["n"])
            f["speed_h"] = f["step_h"] / f["dt"] if f["dt"] > 0 else float("nan")
            dist_acc += f["step_h"]
        f["distance_h"] = dist_acc
        last = f


def write_csv(path, fixes):
    fields = [
        "t",
        "status",
        "gps_qual",
        "num_sats",
        "hdop",
        "lat",
        "lon",
        "alt",
        "e",
        "n",
        "u",
        "std_x",
        "std_y",
        "std_z",
        "std_h",
        "dt",
        "step_h",
        "speed_h",
        "distance_h",
        "cov_type",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in fixes:
            writer.writerow({k: row.get(k, "") for k in fields})


def summarize(fixes, vel):
    status = Counter(f["status"] for f in fixes)
    qual = Counter(f.get("gps_qual") for f in fixes if f.get("gps_qual") is not None)
    finite_speed = [f["speed_h"] for f in fixes if math.isfinite(f.get("speed_h", float("nan")))]
    dt = [f["dt"] for f in fixes if math.isfinite(f.get("dt", float("nan")))]
    std_h = [f["std_h"] for f in fixes if math.isfinite(f.get("std_h", float("nan")))]
    hdop = [f["hdop"] for f in fixes if f.get("hdop") is not None and math.isfinite(f["hdop"])]
    sats = [f["num_sats"] for f in fixes if f.get("num_sats") is not None]
    vel_nan = sum(1 for v in vel if not v["valid"])

    lines = []
    lines.append(f"fix_count: {len(fixes)}")
    lines.append(f"status_counts: {dict(status)}")
    lines.append(f"gpgga_quality_counts: {dict(qual)}")
    if fixes:
        lines.append(f"duration_s: {fixes[-1]['t'] - fixes[0]['t']:.3f}")
        lines.append(f"path_length_xy_m: {fixes[-1]['distance_h']:.3f}")
        span_e = max(f["e"] for f in fixes) - min(f["e"] for f in fixes)
        span_n = max(f["n"] for f in fixes) - min(f["n"] for f in fixes)
        lines.append(f"span_xy_m: E={span_e:.3f}, N={span_n:.3f}")
    if dt:
        lines.append(f"dt_s: mean={np.mean(dt):.3f}, min={np.min(dt):.3f}, max={np.max(dt):.3f}")
    if std_h:
        lines.append(f"horizontal_std_m: mean={np.mean(std_h):.3f}, p95={np.percentile(std_h, 95):.3f}, max={np.max(std_h):.3f}")
    if finite_speed:
        lines.append(f"step_speed_xy_mps: mean={np.mean(finite_speed):.3f}, p95={np.percentile(finite_speed, 95):.3f}, max={np.max(finite_speed):.3f}")
    if hdop:
        lines.append(f"hdop: mean={np.mean(hdop):.3f}, min={np.min(hdop):.3f}, max={np.max(hdop):.3f}")
    if sats:
        lines.append(f"num_sats: min={min(sats)}, max={max(sats)}")
    lines.append(f"gps_vel_nan: {vel_nan}/{len(vel)}")
    return "\n".join(lines) + "\n"


def scatter_by_status(ax, fixes):
    statuses = sorted(set(f["status"] for f in fixes))
    for s in statuses:
        xs = [f["e"] for f in fixes if f["status"] == s]
        ys = [f["n"] for f in fixes if f["status"] == s]
        ax.scatter(xs, ys, s=20, label=f"status {s}")
    ax.plot([f["e"] for f in fixes], [f["n"] for f in fixes], color="0.7", linewidth=1.0, zorder=0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title("Raw RTK ENU trajectory")
    ax.legend(loc="best")
    ax.grid(True)


def plot_quality(path, fixes, summary_text):
    t0 = fixes[0]["t"] if fixes else 0.0
    ts = np.array([f["t"] - t0 for f in fixes])

    fig, axes = plt.subplots(3, 2, figsize=(15, 12), constrained_layout=True)
    fig.suptitle("RTK Quality Analysis", fontsize=15)

    scatter_by_status(axes[0, 0], fixes)

    axes[0, 1].plot(ts, [f["status"] for f in fixes], ".-", label="NavSatFix status")
    if any(f.get("gps_qual") is not None for f in fixes):
        axes[0, 1].plot(ts, [f.get("gps_qual", np.nan) for f in fixes], ".-", label="GPGGA quality")
    axes[0, 1].set_title("RTK status / GPGGA quality")
    axes[0, 1].set_xlabel("time (s)")
    axes[0, 1].grid(True)
    axes[0, 1].legend(loc="best")

    axes[1, 0].plot(ts, [f["std_x"] for f in fixes], label="std_x")
    axes[1, 0].plot(ts, [f["std_y"] for f in fixes], label="std_y")
    axes[1, 0].plot(ts, [f["std_z"] for f in fixes], label="std_z")
    axes[1, 0].set_title("Position covariance std")
    axes[1, 0].set_xlabel("time (s)")
    axes[1, 0].set_ylabel("std (m)")
    axes[1, 0].grid(True)
    axes[1, 0].legend(loc="best")

    axes[1, 1].plot(ts, [f.get("hdop", np.nan) for f in fixes], label="HDOP")
    ax2 = axes[1, 1].twinx()
    ax2.plot(ts, [f.get("num_sats", np.nan) for f in fixes], color="tab:orange", label="num_sats")
    axes[1, 1].set_title("HDOP and satellites")
    axes[1, 1].set_xlabel("time (s)")
    axes[1, 1].set_ylabel("HDOP")
    ax2.set_ylabel("satellites")
    axes[1, 1].grid(True)
    lines, labels = axes[1, 1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1, 1].legend(lines + lines2, labels + labels2, loc="best")

    axes[2, 0].plot(ts, [f["step_h"] for f in fixes], label="step distance")
    axes[2, 0].plot(ts, [f["speed_h"] for f in fixes], label="step speed")
    axes[2, 0].set_title("Adjacent RTK jump / speed")
    axes[2, 0].set_xlabel("time (s)")
    axes[2, 0].set_ylabel("m or m/s")
    axes[2, 0].grid(True)
    axes[2, 0].legend(loc="best")

    axes[2, 1].axis("off")
    axes[2, 1].text(0.0, 1.0, summary_text, va="top", ha="left", family="monospace", fontsize=10)

    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_html_dashboard(path, fixes, summary_text):
    def json_value(value):
        if value is None:
            return None
        if isinstance(value, (int, str)):
            return value
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    data = [
        {
            "t": json_value(f["t"] - fixes[0]["t"]),
            "e": json_value(f["e"]),
            "n": json_value(f["n"]),
            "u": json_value(f["u"]),
            "status": json_value(f["status"]),
            "gps_qual": json_value(f.get("gps_qual")),
            "num_sats": json_value(f.get("num_sats")),
            "hdop": json_value(f.get("hdop")),
            "std_x": json_value(f["std_x"]),
            "std_y": json_value(f["std_y"]),
            "std_z": json_value(f["std_z"]),
            "std_h": json_value(f["std_h"]),
            "step_h": json_value(f["step_h"]),
            "speed_h": json_value(f["speed_h"]),
        }
        for f in fixes
    ]

    html = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RTK Quality Dashboard</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f5f7f8;
      --panel: #ffffff;
      --ink: #1f2933;
      --muted: #667085;
      --line: #d9e0e6;
      --blue: #1769aa;
      --green: #1c7c54;
      --orange: #c76e00;
      --red: #b42318;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font: 14px/1.45 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    header {
      padding: 18px 24px 12px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
    }
    h1 { margin: 0 0 4px; font-size: 22px; font-weight: 650; }
    .sub { color: var(--muted); }
    main {
      padding: 18px 24px 28px;
      display: grid;
      grid-template-columns: repeat(12, minmax(0, 1fr));
      gap: 14px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-width: 0;
    }
    .span-3 { grid-column: span 3; }
    .span-4 { grid-column: span 4; }
    .span-6 { grid-column: span 6; }
    .span-8 { grid-column: span 8; }
    .span-12 { grid-column: span 12; }
    .metric .label { color: var(--muted); font-size: 12px; }
    .metric .value { font-size: 24px; font-weight: 700; margin-top: 4px; }
    .title {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 8px;
      font-weight: 650;
    }
    svg { width: 100%; height: 320px; display: block; }
    .small svg { height: 240px; }
    .legend {
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 12px;
    }
    .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; }
    pre {
      margin: 0;
      white-space: pre-wrap;
      color: #344054;
      font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .tooltip {
      position: fixed;
      pointer-events: none;
      background: #111827;
      color: white;
      padding: 6px 8px;
      border-radius: 6px;
      font-size: 12px;
      opacity: 0;
      transform: translate(10px, 10px);
      z-index: 10;
    }
    @media (max-width: 900px) {
      main { grid-template-columns: repeat(6, minmax(0, 1fr)); padding: 12px; }
      .span-3, .span-4 { grid-column: span 3; }
      .span-6, .span-8, .span-12 { grid-column: span 6; }
    }
    @media (max-width: 560px) {
      main { grid-template-columns: 1fr; }
      .span-3, .span-4, .span-6, .span-8, .span-12 { grid-column: span 1; }
      svg { height: 260px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>RTK Quality Dashboard</h1>
    <div class="sub">Raw GNSS quality from /gps/fix, /gnss/gpgga, and /gps/vel</div>
  </header>
  <main>
    <section class="card metric span-3"><div class="label">Fixes</div><div class="value" id="fixCount"></div></section>
    <section class="card metric span-3"><div class="label">Path Length XY</div><div class="value" id="pathLen"></div></section>
    <section class="card metric span-3"><div class="label">Mean H Std</div><div class="value" id="meanStd"></div></section>
    <section class="card metric span-3"><div class="label">Max Jump Speed</div><div class="value" id="maxSpeed"></div></section>

    <section class="card span-8">
      <div class="title">Raw RTK ENU Trajectory</div>
      <svg id="traj"></svg>
      <div class="legend"><span><i class="swatch" style="background:var(--blue)"></i>status 1</span><span><i class="swatch" style="background:var(--green)"></i>status 2</span></div>
    </section>
    <section class="card span-4">
      <div class="title">Summary</div>
      <pre id="summary"></pre>
    </section>

    <section class="card small span-6">
      <div class="title">Status / GPGGA Quality</div>
      <svg id="status"></svg>
    </section>
    <section class="card small span-6">
      <div class="title">HDOP / Satellites</div>
      <svg id="hdop"></svg>
    </section>
    <section class="card small span-6">
      <div class="title">Position Std</div>
      <svg id="std"></svg>
    </section>
    <section class="card small span-6">
      <div class="title">Adjacent Jump / Speed</div>
      <svg id="jump"></svg>
    </section>
  </main>
  <div class="tooltip" id="tip"></div>
  <script>
    const data = __DATA__;
    const summaryText = __SUMMARY__;
    const css = getComputedStyle(document.documentElement);
    const colors = {
      blue: css.getPropertyValue('--blue').trim(),
      green: css.getPropertyValue('--green').trim(),
      orange: css.getPropertyValue('--orange').trim(),
      red: css.getPropertyValue('--red').trim(),
      line: css.getPropertyValue('--line').trim(),
      muted: css.getPropertyValue('--muted').trim()
    };
    const tip = document.getElementById('tip');
    const finite = v => Number.isFinite(v);
    const fmt = (v, n=2) => finite(v) ? v.toFixed(n) : 'nan';
    const vals = k => data.map(d => d[k]).filter(finite);
    const extent = arr => [Math.min(...arr), Math.max(...arr)];
    const padExtent = ([a,b], p=0.08) => {
      if (!finite(a) || !finite(b)) return [0, 1];
      if (a === b) return [a - 1, b + 1];
      const m = (b - a) * p;
      return [a - m, b + m];
    };
    const statusCounts = data.reduce((m,d) => (m[d.status]=(m[d.status]||0)+1, m), {});
    const pathLen = data.length ? data[data.length - 1].step_h + data.slice(1).reduce((s,d)=>s+d.step_h,0) : 0;
    document.getElementById('fixCount').textContent = String(data.length);
    document.getElementById('pathLen').textContent = fmt(data.reduce((s,d)=>s+(finite(d.step_h)?d.step_h:0),0), 1) + ' m';
    document.getElementById('meanStd').textContent = fmt(vals('std_h').reduce((s,v)=>s+v,0) / vals('std_h').length, 2) + ' m';
    document.getElementById('maxSpeed').textContent = fmt(Math.max(...vals('speed_h')), 2) + ' m/s';
    document.getElementById('summary').textContent = summaryText;

    function setupSvg(id) {
      const svg = document.getElementById(id);
      svg.innerHTML = '';
      const w = svg.clientWidth || 600, h = svg.clientHeight || 300;
      svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
      return {svg, w, h, m:{l:48,r:18,t:20,b:38}};
    }
    function linePath(points) {
      return points.map((p,i)=>`${i?'L':'M'}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(' ');
    }
    function add(tag, attrs, parent) {
      const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
      for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
      parent.appendChild(el);
      return el;
    }
    function axes(ctx, xdom, ydom, xlabel, ylabel) {
      const {svg,w,h,m} = ctx;
      const sx = x => m.l + (x - xdom[0]) / (xdom[1] - xdom[0]) * (w - m.l - m.r);
      const sy = y => h - m.b - (y - ydom[0]) / (ydom[1] - ydom[0]) * (h - m.t - m.b);
      add('line',{x1:m.l,y1:h-m.b,x2:w-m.r,y2:h-m.b,stroke:colors.line},svg);
      add('line',{x1:m.l,y1:m.t,x2:m.l,y2:h-m.b,stroke:colors.line},svg);
      for (let i=0;i<=4;i++) {
        const x = xdom[0] + (xdom[1]-xdom[0])*i/4;
        const px = sx(x);
        add('line',{x1:px,y1:h-m.b,x2:px,y2:h-m.b+4,stroke:colors.line},svg);
        add('text',{x:px,y:h-12,'text-anchor':'middle',fill:colors.muted,'font-size':11},svg).textContent=fmt(x,0);
        const y = ydom[0] + (ydom[1]-ydom[0])*i/4;
        const py = sy(y);
        add('line',{x1:m.l-4,y1:py,x2:m.l,y2:py,stroke:colors.line},svg);
        add('text',{x:m.l-8,y:py+4,'text-anchor':'end',fill:colors.muted,'font-size':11},svg).textContent=fmt(y,1);
      }
      add('text',{x:w/2,y:h-2,'text-anchor':'middle',fill:colors.muted,'font-size':11},svg).textContent=xlabel;
      add('text',{x:12,y:h/2,transform:`rotate(-90 12 ${h/2})`,'text-anchor':'middle',fill:colors.muted,'font-size':11},svg).textContent=ylabel;
      return {sx, sy};
    }
    function plotLines(id, series, xkey='t', ylabel='value') {
      const ctx = setupSvg(id);
      const xs = vals(xkey);
      const ys = series.flatMap(s => vals(s.key));
      const scale = axes(ctx, padExtent(extent(xs),0.02), padExtent(extent(ys),0.12), 'time (s)', ylabel);
      for (const s of series) {
        const pts = data.filter(d=>finite(d[xkey])&&finite(d[s.key])).map(d=>[scale.sx(d[xkey]), scale.sy(d[s.key])]);
        if (pts.length) add('path',{d:linePath(pts),fill:'none',stroke:s.color,'stroke-width':1.8},ctx.svg);
      }
    }
    function plotTrajectory() {
      const ctx = setupSvg('traj');
      const ex = padExtent(extent(vals('e')),0.08);
      const ny = padExtent(extent(vals('n')),0.08);
      const scale = axes(ctx, ex, ny, 'East (m)', 'North (m)');
      const pts = data.map(d=>[scale.sx(d.e), scale.sy(d.n)]);
      add('path',{d:linePath(pts),fill:'none',stroke:'#aab4bf','stroke-width':1.2},ctx.svg);
      for (const d of data) {
        const c = d.status >= 2 ? colors.green : colors.blue;
        const el = add('circle',{cx:scale.sx(d.e),cy:scale.sy(d.n),r:4,fill:c,opacity:0.9},ctx.svg);
        el.addEventListener('mousemove', ev => {
          tip.style.opacity = 1;
          tip.style.left = ev.clientX + 'px';
          tip.style.top = ev.clientY + 'px';
          tip.textContent = `t=${fmt(d.t,1)}s E=${fmt(d.e,2)} N=${fmt(d.n,2)} status=${d.status}`;
        });
        el.addEventListener('mouseleave', () => tip.style.opacity = 0);
      }
    }
    function redraw() {
      plotTrajectory();
      plotLines('status', [
        {key:'status', color: colors.blue},
        {key:'gps_qual', color: colors.green}
      ], 't', 'status');
      plotLines('hdop', [
        {key:'hdop', color: colors.blue},
        {key:'num_sats', color: colors.orange}
      ], 't', 'hdop / sats');
      plotLines('std', [
        {key:'std_x', color: colors.blue},
        {key:'std_y', color: colors.green},
        {key:'std_z', color: colors.red}
      ], 't', 'm');
      plotLines('jump', [
        {key:'step_h', color: colors.blue},
        {key:'speed_h', color: colors.orange}
      ], 't', 'm or m/s');
    }
    window.addEventListener('resize', redraw);
    redraw();
  </script>
</body>
</html>
"""
    html = html.replace("__DATA__", json.dumps(data, allow_nan=False))
    html = html.replace("__SUMMARY__", json.dumps(summary_text))
    path.write_text(html)


def main():
    parser = argparse.ArgumentParser(description="Visualize and summarize RTK/GNSS quality in a ROS bag.")
    parser.add_argument("bag", help="ROS bag path")
    parser.add_argument("--fix-topic", default="/gps/fix", help="NavSatFix topic")
    parser.add_argument("--gpgga-topic", default="/gnss/gpgga", help="GPGGA topic")
    parser.add_argument("--vel-topic", default="/gps/vel", help="GNSS velocity topic")
    parser.add_argument("--out-dir", default="rtk_quality_results", help="output directory")
    parser.add_argument("--show", action="store_true", help="open the generated dashboard in the default browser")
    parser.add_argument("--serve", action="store_true", help="serve the output directory and keep a local web UI running")
    parser.add_argument("--port", type=int, default=8765, help="local HTTP port used with --serve")
    args = parser.parse_args()

    bag_path = Path(args.bag).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = bag_path.stem

    fixes, gpgga, vel = read_bag(bag_path, args.fix_topic, args.gpgga_topic, args.vel_topic)
    if not fixes:
        raise RuntimeError(f"No messages found on {args.fix_topic}")

    attach_nearest_gpgga(fixes, gpgga)
    compute_enu_and_motion(fixes)

    csv_path = out_dir / f"{stem}_rtk_quality.csv"
    txt_path = out_dir / f"{stem}_rtk_quality_summary.txt"
    png_path = out_dir / f"{stem}_rtk_quality.png"
    html_path = out_dir / f"{stem}_rtk_quality_dashboard.html"

    write_csv(csv_path, fixes)
    summary = summarize(fixes, vel)
    txt_path.write_text(summary)
    plot_quality(png_path, fixes, summary)
    write_html_dashboard(html_path, fixes, summary)

    print(summary)
    print(f"wrote: {csv_path}")
    print(f"wrote: {txt_path}")
    print(f"wrote: {png_path}")
    print(f"wrote: {html_path}")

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
    os.environ.setdefault("MPLCONFIGDIR", "/tmp")
    main()
