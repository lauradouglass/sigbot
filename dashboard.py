"""
Read-only status page for the bot. Serves one HTML page at /d/<token>.

Reads the bot's log for the account and rank history and recent trades, and
calls the SIG API (cached for a minute) for current positions. Places no
orders. Run on the server next to the bot:

    DASHBOARD_TOKEN=... SUPERMARKET_API_KEY=... python dashboard.py
"""
from __future__ import annotations

import html
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from adapter import SuperMarketClient

HERE = Path(__file__).resolve().parent
LOG = Path(os.environ.get("SIGBOT_LOG", HERE / "bot.log"))
HISTORY = HERE / "history.json"      # points from before the bot moved to the server
PORT = int(os.environ.get("DASHBOARD_PORT", "8080"))
TOKEN = os.environ.get("DASHBOARD_TOKEN", "")
START_CASH = 100_000.0
MAX_POINTS = 500

POS_RE = re.compile(r"^(\S+ \S+?),\d+ .*positions: .*value=([\d.]+) .*cash=([\d.]+)")
RANK_RE = re.compile(r"^(\S+ \S+?),\d+ .*LEADERBOARD rank=(\d+)/(\d+)")
TRADE_RE = re.compile(r"^(\S+ \S+?),\d+ INFO sigbot: ((?:SWING|REF) .* buy .*|EXIT\[.*)")
SWING_FILL_RE = re.compile(r"SWING filled \d+/\d+ (\d+) ")

_positions_cache: dict = {"at": 0.0, "data": None, "error": None}
_lock = threading.Lock()


def _ts(stamp: str) -> float:
    """Log timestamps on the server are UTC."""
    return datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def _thin(points: list, limit: int = MAX_POINTS) -> list:
    if len(points) <= limit:
        return points
    step = len(points) / limit
    out = [points[int(i * step)] for i in range(limit)]
    out[-1] = points[-1]
    return out


_log_state: dict = {"offset": 0, "account": [], "rank": [], "trades": [],
                    "swing_ids": set(), "last_line_at": None, "seeded": False}


def read_log() -> dict:
    """Parse only what was appended to the log since the last request."""
    st = _log_state
    with _lock:
        if not st["seeded"]:
            st["seeded"] = True
            if HISTORY.exists():
                try:
                    h = json.loads(HISTORY.read_text())
                    st["account"], st["rank"] = h.get("account", []), h.get("rank", [])
                    st["swing_ids"] = set(h.get("swing_ids", []))
                except (ValueError, OSError):
                    pass
        if LOG.exists():
            if LOG.stat().st_size < st["offset"]:      # log was replaced
                st["offset"] = 0
            with LOG.open(errors="replace") as f:
                f.seek(st["offset"])
                while True:
                    line = f.readline()
                    if not line.endswith("\n"):       # partial last line: read it next time
                        break
                    st["offset"] = f.tell()
                    m = POS_RE.match(line)
                    if m:
                        t = _ts(m.group(1))
                        st["account"].append([t, float(m.group(2)) + float(m.group(3))])
                        st["last_line_at"] = t
                        continue
                    m = RANK_RE.match(line)
                    if m:
                        st["rank"].append([_ts(m.group(1)), int(m.group(2)), int(m.group(3))])
                        continue
                    m = TRADE_RE.match(line)
                    if m:
                        st["trades"].append([_ts(m.group(1)), m.group(2).strip()])
                        del st["trades"][:-25]
                        continue
                    m = SWING_FILL_RE.search(line)
                    if m:
                        st["swing_ids"].add(m.group(1))
        return {"account": _thin(st["account"]), "rank": _thin(st["rank"]),
                "trades": list(st["trades"]), "swing_ids": set(st["swing_ids"]),
                "last_line_at": st["last_line_at"]}


def read_positions() -> tuple[dict | None, str | None]:
    """Current positions and cash from the API, cached for 60 seconds."""
    with _lock:
        if time.time() - _positions_cache["at"] < 60 and (
                _positions_cache["data"] or _positions_cache["error"]):
            return _positions_cache["data"], _positions_cache["error"]
        key = os.environ.get("SUPERMARKET_API_KEY")
        if not key:
            return None, "no API key set"
        try:
            client = SuperMarketClient(key)
            pos = client.portfolio_positions()
            cash = float(client.account().get("balance", 0.0))
            data, err = {"positions": pos.get("positions", []),
                         "summary": pos.get("summary", {}), "cash": cash}, None
        except Exception as e:      # the page must still render if the API is down
            data, err = _positions_cache["data"], str(e)[:120]
        _positions_cache.update(at=time.time(), data=data, error=err)
        return data, err


def build_payload() -> dict:
    log = read_log()
    pos, pos_err = read_positions()
    rows = []
    if pos:
        for p in pos["positions"]:
            q = int(p.get("quantity", 0))
            if not q:
                continue
            title = p.get("marketTitle", "")
            m = re.match(r"Will the (\w+) Party win the (.+?)\??$", title)
            party, race = (m.group(1), m.group(2)) if m else ("", title)
            rows.append({
                "race": race,
                "bet": f"{party} wins" if q > 0 else f"Against {party}",
                "book": "Trial" if str(p.get("exchangeId")) in log["swing_ids"] else "Settlement",
                "qty": abs(q),
                "cost": abs(float(p.get("costBasis", 0.0))),
                # Price of the side we hold, so "up" is always good for us.
                "entry": float(p.get("avgCost", 0.0)),
                "now": float(p.get("currentPrice", 0.0)) if q > 0
                       else 1.0 - float(p.get("currentPrice", 0.0)),
                "pnl": float(p.get("unrealizedPnl", 0.0)),
            })
        rows.sort(key=lambda r: -r["cost"])
    account_now = (pos["cash"] + float(pos["summary"].get("totalMarketValue", 0.0))) if pos \
        else (log["account"][-1][1] if log["account"] else None)
    return {
        "now": time.time(),
        "account": log["account"], "rank": log["rank"], "trades": log["trades"],
        "last_line_at": log["last_line_at"],
        "account_now": account_now,
        "cash": pos["cash"] if pos else None,
        "positions_value": float(pos["summary"].get("totalMarketValue", 0.0)) if pos else None,
        "unrealised": float(pos["summary"].get("totalUnrealizedPnl", 0.0)) if pos else None,
        "positions": rows, "positions_error": pos_err, "start_cash": START_CASH,
    }


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta http-equiv="refresh" content="60">
<title>SIG bot</title>
<style>
:root{--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
--grid:#e1e0d9;--axis:#c3c2b7;--series:#2a78d6;--up:#006300;--down:#d03b3b;--warn:#8a5a00;--border:#e1e0d9}
@media (prefers-color-scheme: dark){:root{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--ink:#fff;
--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--series:#3987e5;--up:#0ca30c;--down:#e66767;
--warn:#fab219;--border:#2c2c2a}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:15px;font-weight:600;margin:0;color:var(--ink2)}
h2{font-size:15px;font-weight:600;margin:0 0 2px}
.sub{color:var(--muted);font-size:12px;margin:0 0 10px}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.status{font-size:13px;color:var(--ink2)}
.status b{font-weight:600}
.hero{font-size:52px;font-weight:650;letter-spacing:-0.02em;line-height:1.1;margin:10px 0 2px;font-variant-numeric:tabular-nums}
.delta{font-size:16px;font-weight:600;font-variant-numeric:tabular-nums}
.up{color:var(--up)}.down{color:var(--down)}.warn{color:var(--warn)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:18px 0}
.tile,.card{background:var(--surface);border:1px solid var(--border);border-radius:10px}
.tile{padding:12px 14px}
.tile .l{color:var(--ink2);font-size:12px}
.tile .v{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums;margin-top:2px}
.tile .n{color:var(--muted);font-size:12px}
.card{padding:16px;margin-top:14px}
.chart{position:relative;width:100%}
.chart svg{display:block;width:100%;height:auto;touch-action:pan-y}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);border-radius:6px;
padding:5px 8px;font-size:12px;white-space:nowrap;box-shadow:0 2px 8px rgba(0,0,0,.12);font-variant-numeric:tabular-nums}
.tip b{font-weight:600}.tip span{color:var(--ink2)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th{font-weight:600;color:var(--ink2);text-align:left;font-size:12px;padding:6px 10px 6px 0;border-bottom:1px solid var(--axis);white-space:nowrap}
td{padding:7px 10px 7px 0;border-bottom:1px solid var(--grid);white-space:nowrap}
th.r,td.r{text-align:right;padding-right:0;padding-left:10px}
td.wrap{white-space:normal;min-width:150px}
.tag{font-size:11px;color:var(--ink2);border:1px solid var(--axis);border-radius:4px;padding:0 5px}
.trades td{white-space:normal}
.trades td:first-child{white-space:nowrap;color:var(--ink2)}
.empty{color:var(--muted);padding:8px 0}
</style></head><body><main>
<div class="top"><h1>SIG Predictions Cup bot</h1><div class="status" id="status"></div></div>
<div class="hero" id="hero"></div><div class="delta" id="delta"></div>
<div class="tiles" id="tiles"></div>
<div class="card"><h2>Account value</h2><p class="sub">SUSQies, from the bot's log. Start was 100,000.</p><div class="chart" id="c-account"></div></div>
<div class="card"><h2>Leaderboard rank</h2><p class="sub">Higher on the chart is better.</p><div class="chart" id="c-rank"></div></div>
<div class="card"><h2>Positions</h2><p class="sub" id="pos-sub"></p><div class="scroll" id="positions"></div></div>
<div class="card"><h2>Recent trades</h2><p class="sub">Latest first.</p><div class="scroll" id="trades"></div></div>
</main>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const num = (v, d=0) => v == null ? "–" : v.toLocaleString("en-US", {minimumFractionDigits:d, maximumFractionDigits:d});
const signed = (v, d=0) => {
  if (v == null) return "–";
  const r = Number(Math.abs(v).toFixed(d));
  return r === 0 ? num(0, d) : (v > 0 ? "+" : "−") + num(r, d);
};
const when = t => new Date(t*1000).toLocaleString([], {month:"short", day:"numeric", hour:"numeric", minute:"2-digit"});
const cls = v => v > 0 ? "up" : v < 0 ? "down" : "";

// --- headline
const age = D.last_line_at ? D.now - D.last_line_at : null;
const alive = age != null && age < 180;
$("status").innerHTML = alive
  ? `<b class="up">● Bot running</b> · last update ${Math.round(age)}s ago`
  : `<b class="down">▲ Bot not updating</b> · last log line ${D.last_line_at ? when(D.last_line_at) : "never"}`;
$("hero").textContent = num(D.account_now);
const pnl = D.account_now == null ? null : D.account_now - D.start_cash;
$("delta").innerHTML = `<span class="${cls(pnl)}">${signed(pnl)} SUSQies (${signed(pnl == null ? null : pnl / D.start_cash * 100, 2)}%)</span> since the start`;
const lastRank = D.rank.length ? D.rank[D.rank.length-1] : null;
const day = D.account.filter(p => p[0] >= D.now - 86400);
const dayChange = day.length && D.account_now != null ? D.account_now - day[0][1] : null;
const tiles = [
  ["Rank", lastRank ? num(lastRank[1]) : "–", lastRank ? `of ${num(lastRank[2])}` : ""],
  ["Last 24 hours", `<span class="${cls(dayChange)}">${signed(dayChange)}</span>`, "change in account value"],
  ["In positions", num(D.positions_value), `${D.positions.length} markets`],
  ["Cash", num(D.cash), "available"],
  ["Unrealised", `<span class="${cls(D.unrealised)}">${signed(D.unrealised)}</span>`, "at SIG prices"],
];
$("tiles").innerHTML = tiles.map(t => `<div class="tile"><div class="l">${t[0]}</div><div class="v">${t[1]}</div><div class="n">${t[2]}</div></div>`).join("");

// --- line chart with crosshair + tooltip
function lineChart(el, pts, opt) {
  if (pts.length < 2) { el.innerHTML = '<div class="empty">Not enough history yet.</div>'; return; }
  const W = Math.max(320, el.clientWidth), H = Math.round(Math.min(280, Math.max(180, W * 0.36)));
  const m = {l: 58, r: 14, t: 10, b: 26};
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if (opt.include != null) { lo = Math.min(lo, opt.include); hi = Math.max(hi, opt.include); }
  const pad = (hi - lo || 1) * 0.08; lo -= pad; hi += pad;
  const step = niceStep((hi - lo) / 4);
  lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
  const X = t => m.l + (t - x0) / (x1 - x0 || 1) * (W - m.l - m.r);
  const Y = v => opt.invert ? m.t + (v - lo) / (hi - lo) * (H - m.t - m.b)
                            : H - m.b - (v - lo) / (hi - lo) * (H - m.t - m.b);
  let g = "";
  for (let v = lo; v <= hi + 1e-9; v += step) {
    g += `<line x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)" stroke-width="1"/>`
       + `<text x="${m.l-8}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="var(--muted)">${num(v)}</text>`;
  }
  const nx = W < 520 ? 3 : 5;
  for (let i = 0; i < nx; i++) {
    const t = x0 + (x1 - x0) * i / (nx - 1);
    const lab = new Date(t*1000).toLocaleString([], (x1 - x0) > 2*86400 ? {month:"short", day:"numeric"} : {weekday:"short", hour:"numeric", hour12:true});
    g += `<text x="${X(t)}" y="${H-7}" text-anchor="${i === 0 ? "start" : i === nx-1 ? "end" : "middle"}" font-size="11" fill="var(--muted)">${lab}</text>`;
  }
  if (opt.ref != null && opt.ref >= lo && opt.ref <= hi) {
    g += `<line x1="${m.l}" x2="${W-m.r}" y1="${Y(opt.ref)}" y2="${Y(opt.ref)}" stroke="var(--axis)" stroke-width="1" stroke-dasharray="4 4"/>`
       + `<text x="${W-m.r}" y="${Y(opt.ref)-5}" text-anchor="end" font-size="11" fill="var(--muted)">${opt.refLabel}</text>`;
  }
  const d = pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + " " + Y(p[1]).toFixed(1)).join(" ");
  const last = pts[pts.length-1];
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opt.label)}">${g}`
    + `<path d="${d}" fill="none" stroke="var(--series)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`
    + `<circle cx="${X(last[0])}" cy="${Y(last[1])}" r="4" fill="var(--series)" stroke="var(--surface)" stroke-width="2"/>`
    + `<g class="hover" visibility="hidden"><line y1="${m.t}" y2="${H-m.b}" stroke="var(--axis)" stroke-width="1"/>`
    + `<circle r="5" fill="var(--series)" stroke="var(--surface)" stroke-width="2"/></g>`
    + `<rect x="${m.l}" y="${m.t}" width="${W-m.l-m.r}" height="${H-m.t-m.b}" fill="transparent"/></svg><div class="tip" hidden></div>`;
  const svg = el.querySelector("svg"), hov = el.querySelector(".hover"), tip = el.querySelector(".tip");
  const move = ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * W;
    const t = x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0);
    let a = 0, b = pts.length - 1;
    while (b - a > 1) { const c = (a + b) >> 1; if (pts[c][0] < t) a = c; else b = c; }
    const p = Math.abs(pts[a][0] - t) < Math.abs(pts[b][0] - t) ? pts[a] : pts[b];
    hov.setAttribute("visibility", "visible");
    hov.querySelector("line").setAttribute("x1", X(p[0])); hov.querySelector("line").setAttribute("x2", X(p[0]));
    hov.querySelector("circle").setAttribute("cx", X(p[0])); hov.querySelector("circle").setAttribute("cy", Y(p[1]));
    tip.hidden = false; tip.innerHTML = `<b>${opt.fmt(p)}</b><br><span>${when(p[0])}</span>`;
    const sx = X(p[0]) / W * r.width, sy = Y(p[1]) / H * r.height;
    tip.style.left = Math.min(Math.max(0, sx + 12), r.width - tip.offsetWidth) + "px";
    tip.style.top = Math.max(0, sy - tip.offsetHeight - 10) + "px";
  };
  const leave = () => { hov.setAttribute("visibility", "hidden"); tip.hidden = true; };
  svg.addEventListener("pointermove", move); svg.addEventListener("pointerdown", move);
  svg.addEventListener("pointerleave", leave);
}
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw || 1))), f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}
function draw() {
  lineChart($("c-account"), D.account, {label: "Account value over time", ref: D.start_cash, refLabel: "start 100,000",
    fmt: p => num(p[1]) + " SUSQies"});
  lineChart($("c-rank"), D.rank, {label: "Leaderboard rank over time", invert: true,
    fmt: p => "Rank " + num(p[1]) + " of " + num(p[2])});
}
draw();
let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(draw, 150); });

// --- positions
$("pos-sub").textContent = D.positions_error ? "Could not refresh from SIG: " + D.positions_error
  : "Prices are for the side held, so a higher “Now” than “Entry” is a gain. Refreshed every minute.";
$("positions").innerHTML = D.positions.length ? `<table><thead><tr><th>Race</th><th>Bet</th><th>Book</th>
<th class="r">Contracts</th><th class="r">Cost</th><th class="r">Entry</th><th class="r">Now</th><th class="r">Unrealised</th></tr></thead><tbody>`
  + D.positions.map(p => `<tr><td class="wrap">${esc(p.race)}</td><td>${esc(p.bet)}</td><td><span class="tag">${p.book}</span></td>
<td class="r">${num(p.qty)}</td><td class="r">${num(p.cost)}</td><td class="r">${p.entry.toFixed(3)}</td><td class="r">${p.now.toFixed(3)}</td>
<td class="r ${cls(p.pnl)}">${signed(p.pnl)}</td></tr>`).join("") + "</tbody></table>"
  : '<div class="empty">No open positions.</div>';

// --- trades
$("trades").innerHTML = D.trades.length ? '<table class="trades"><tbody>'
  + D.trades.slice().reverse().map(t => `<tr><td>${when(t[0])}</td><td>${esc(t[1])}</td></tr>`).join("") + "</tbody></table>"
  : '<div class="empty">No trades since the bot moved to this server.</div>';
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if not TOKEN or self.path.split("?")[0].rstrip("/") != f"/d/{TOKEN}":
            self.send_error(404)
            return
        try:
            payload = json.dumps(build_payload()).replace("</", "<\\/")
            body = PAGE.replace("__DATA__", payload).encode()
        except Exception as e:
            body = f"<pre>dashboard error: {html.escape(str(e))}</pre>".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    if not TOKEN:
        raise SystemExit("Set DASHBOARD_TOKEN.")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
