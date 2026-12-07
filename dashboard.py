"""forex-executioner web dashboard.

Serves a browser preview of the system: strategy equity curves, stats,
walk-forward validation, Monte Carlo stress test, and the go/no-go verdict.
Data is SYNTHETIC demo data unless you wire in real candles.

Run:  .venv/bin/python dashboard.py   (then open the printed URL)
"""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, Response, redirect, request, send_file, send_from_directory

from forex_executioner.backtest import BacktestEngine, CostModel
from forex_executioner.data import SYNTHETIC_NOTICE, make_synthetic_fx
from forex_executioner.metrics import drawdown_series, format_stats
from forex_executioner.montecarlo import run_monte_carlo
from forex_executioner.risk import RiskConfig, pip_size
from forex_executioner.strategies import (
    Ensemble,
    MeanReversion,
    Momentum,
    Strategy,
    TrendFollowing,
)
from forex_executioner.walkforward import walk_forward

OUT = Path("results/web")
OUT.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

STRATS: dict[str, Strategy] = {
    "trend": TrendFollowing(),
    "meanrev": MeanReversion(),
    "momentum": Momentum(),
    "ensemble": Ensemble(),
}
LABELS = {
    "trend": "Trend Following",
    "meanrev": "Mean Reversion (trend-aligned)",
    "momentum": "Time-Series Momentum",
    "ensemble": "Ensemble (regime-weighted)",
}
RISK = RiskConfig()
COSTS = CostModel()

STATE: dict = {"computing": False, "data": None, "error": None, "started": 0.0}


# ------------------------------------------------------------- pipeline ------


def _plot(equity, title: str, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(equity.index, equity.values, lw=1.3, color="#4da3ff")
    ax1.set_title(title, fontsize=11)
    ax1.set_ylabel("equity (USD)")
    ax1.grid(alpha=0.3)
    dd = drawdown_series(equity)
    ax2.fill_between(dd.index, dd.values * 100, 0, color="#e4572e", alpha=0.65)
    ax2.set_ylabel("drawdown %")
    ax2.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_pipeline(seed: int = 42, bars: int = 2600, pair: str = "EURUSD") -> dict:
    t0 = time.time()
    df = make_synthetic_fx(n_bars=bars, seed=seed, pairs=(pair,))[pair]
    engine = BacktestEngine(pair=pair, costs=COSTS, risk=RISK, initial_equity=10_000)

    strategies: dict[str, dict] = {}
    ensemble_result = None
    for name, strat in STRATS.items():
        res = engine.run(df, strat.targets(df), stop_atr=strat.stop_atr)
        strategies[name] = {"stats": res.stats, "describe": strat.describe()}
        if name == "ensemble":
            ensemble_result = res
        _plot(res.equity, f"{LABELS[name]} — {strat.describe()}",
              OUT / f"equity_{name}.png")

    # Walk-forward (ensemble)
    wf = walk_forward(
        df, Ensemble, grid={"trend_channel_n": [40, 55, 75]},
        pair=pair, costs=COSTS, risk=RISK, initial_equity=10_000,
        n_folds=5, objective="calmar",
    )
    _plot(wf.oos_equity, "Walk-forward stitched OOS equity (ensemble)",
          OUT / "equity_walkforward.png")

    # Monte Carlo (ensemble trades — reuse the stats we already computed)
    trades = ensemble_result.trades
    mc = mc_stress = None
    if len(trades) > 0:
        trades.attrs["initial_equity"] = 10_000
        mc = run_monte_carlo(trades, n_sims=2000, seed=seed)
        mc_stress = run_monte_carlo(trades, n_sims=2000, seed=seed,
                                    cost_shock_pips=1.0,
                                    pip_size_val=pip_size(pair))

    # Verdict
    e = strategies["ensemble"]["stats"]
    checks = [
        ("Ensemble profit factor > 1.2 after costs",
         e.get("profit_factor", 0) > 1.2),
        ("Ensemble Sharpe > 0.5", e.get("sharpe", 0) > 0.5),
        ("Ensemble max drawdown within kill switch (≤ 15%)",
         e.get("max_drawdown", -1) >= -0.15),
        ("Walk-forward efficiency ≥ 0.5 (robust, not overfit)", wf.wfe >= 0.5),
        ("≥ 60% of OOS folds profitable",
         wf.oos_profitable_folds / max(wf.n_folds, 1) >= 0.6),
        ("Monte Carlo P(return < 0) < 40%",
         mc is not None and float((mc.final_returns < 0).mean()) < 0.40),
    ]

    return {
        "seed": seed, "bars": bars, "pair": pair,
        "strategies": strategies, "labels": LABELS,
        "wf": wf, "mc": mc, "mc_stress": mc_stress,
        "checks": checks, "verdict_pass": all(ok for _, ok in checks),
        "risk": RISK, "costs": COSTS,
        "elapsed": time.time() - t0,
        "synthetic": SYNTHETIC_NOTICE,
        "ensemble_trades": trades,
    }


def _start_run(seed: int, bars: int, pair: str) -> None:
    if STATE["computing"]:
        return
    STATE["computing"] = True
    STATE["error"] = None
    STATE["started"] = time.time()

    def work() -> None:
        try:
            STATE["data"] = run_pipeline(seed, bars, pair)
        except Exception as exc:  # surface any failure on the page
            import traceback
            STATE["error"] = f"{exc}\n{traceback.format_exc()}"
        finally:
            STATE["computing"] = False

    threading.Thread(target=work, daemon=True).start()


# ---------------------------------------------------------------- pages ------


CSS = """
:root { --bg:#0d1117; --panel:#161b22; --line:#30363d; --txt:#c9d1d9;
        --dim:#8b949e; --acc:#4da3ff; --ok:#3fb950; --bad:#f85149; --warn:#d29922; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--txt);
       font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }
header { background:linear-gradient(90deg,#10151c,#161b22); border-bottom:1px solid var(--line);
         padding:18px 28px; display:flex; align-items:center; gap:16px; flex-wrap:wrap; }
header h1 { margin:0; font-size:20px; letter-spacing:.5px; }
header h1 span { color:var(--acc); }
.badge { font-size:11px; padding:3px 9px; border-radius:20px; border:1px solid var(--line);
         color:var(--dim); text-transform:uppercase; letter-spacing:.8px; }
.badge.syn { color:var(--warn); border-color:var(--warn); }
.badge.ok { color:var(--ok); border-color:var(--ok); }
.badge.bad { color:var(--bad); border-color:var(--bad); }
main { max-width:1180px; margin:0 auto; padding:24px 28px 60px; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:14px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px 18px; }
.card.hero { border-color:var(--acc); box-shadow:0 0 0 1px rgba(77,163,255,.25); }
.card h3 { margin:0 0 4px; font-size:13px; color:var(--dim); font-weight:600;
           text-transform:uppercase; letter-spacing:.6px; }
.card .big { font-size:26px; font-weight:700; margin:2px 0; }
.card .sub { color:var(--dim); font-size:12px; }
.pos { color:var(--ok); } .neg { color:var(--bad); }
table { width:100%; border-collapse:collapse; background:var(--panel);
        border:1px solid var(--line); border-radius:10px; overflow:hidden; }
th,td { padding:9px 12px; text-align:left; border-bottom:1px solid var(--line); font-size:13px; }
th { color:var(--dim); font-weight:600; background:#1c2129; text-transform:uppercase;
     font-size:11px; letter-spacing:.6px; }
tr:last-child td { border-bottom:none; }
h2 { font-size:15px; margin:34px 0 12px; color:var(--acc); text-transform:uppercase;
     letter-spacing:1px; }
img.chart { width:100%; border:1px solid var(--line); border-radius:10px; background:#fff; }
.checks li { list-style:none; padding:8px 14px; margin:6px 0; border-radius:8px;
             background:var(--panel); border:1px solid var(--line); }
.checks { padding:0; }
.checks .p { color:var(--ok); font-weight:700; margin-right:8px; }
.checks .f { color:var(--bad); font-weight:700; margin-right:8px; }
.banner { padding:16px 20px; border-radius:10px; margin-bottom:8px; font-size:15px;
          border:1px solid var(--line); background:var(--panel); }
.banner.pass { border-color:var(--ok); } .banner.fail { border-color:var(--bad); }
.form { display:flex; gap:8px; align-items:center; margin-left:auto; }
.form input { background:var(--bg); border:1px solid var(--line); color:var(--txt);
              padding:7px 10px; border-radius:6px; width:110px; }
.form button { background:var(--acc); border:0; color:#04121f; font-weight:700;
               padding:8px 16px; border-radius:6px; cursor:pointer; }
.form button:disabled { opacity:.5; cursor:wait; }
.spin { display:inline-block; width:16px; height:16px; border:2px solid var(--dim);
        border-top-color:var(--acc); border-radius:50%; animation:r 1s linear infinite;
        vertical-align:-3px; margin-right:8px; }
@keyframes r { to { transform:rotate(360deg); } }
.kv { display:grid; grid-template-columns:1fr 1fr; gap:8px 24px; }
.kv div { display:flex; justify-content:space-between; border-bottom:1px dashed var(--line);
          padding:5px 0; font-size:13px; }
.kv span { color:var(--dim); }
footer { color:var(--dim); font-size:12px; margin-top:40px; border-top:1px solid var(--line);
         padding-top:16px; }
pre.err { background:#1a0f10; color:#ffb4ae; padding:14px; border-radius:8px;
          overflow:auto; font-size:12px; border:1px solid var(--bad); }
a { color:var(--acc); }
"""


def _fmt_pct(x: float) -> str:
    return f"{x * 100:+.2f}%" if x == x else "—"


def _render() -> str:
    d = STATE["data"]
    computing = STATE["computing"]

    form = f"""
    <form class="form" method="get" action="/run">
      <label>seed <input name="seed" type="number" value="{d['seed'] if d else 42}"></label>
      <label>bars <input name="bars" type="number" value="{d['bars'] if d else 2600}"></label>
      <button type="submit" {'disabled' if computing else ''}>Re-run</button>
    </form>"""

    head = f"""
    <header>
      <h1>FOREX<span>-EXECUTIONER</span> · dashboard</h1>
      <span class="badge syn">synthetic demo data</span>
      {form}
    </header>"""

    if computing:
        elapsed = int(time.time() - STATE["started"])
        return f"""<!doctype html><html><head><meta charset="utf-8">
        <meta http-equiv="refresh" content="2">
        <title>forex-executioner</title><style>{CSS}</style></head><body>
        {head}<main>
        <div class="banner"><span class="spin"></span>
        Running backtest → walk-forward → Monte Carlo… ({elapsed}s)
        <div class="sub" style="color:var(--dim);margin-top:6px">
        2,600 daily bars × 4 strategies + 5-fold walk-forward + 2×2,000 Monte Carlo sims</div></div>
        </main></body></html>"""

    if STATE["error"]:
        return f"""<!doctype html><html><head><meta charset="utf-8">
        <title>forex-executioner</title><style>{CSS}</style></head><body>
        {head}<main><div class="banner fail">Pipeline failed</div>
        <pre class="err">{STATE['error']}</pre></main></body></html>"""

    if d is None:
        _start_run(42, 2600, "EURUSD")
        return _render()

    # -- strategy cards ------------------------------------------------------
    cards = []
    for name in ("ensemble", "trend", "meanrev", "momentum"):
        s = d["strategies"][name]["stats"]
        hero = " hero" if name == "ensemble" else ""
        ret = s.get("total_return", 0)
        cls = "pos" if ret >= 0 else "neg"
        pf = s.get("profit_factor", float("nan"))
        pf_s = "∞" if pf == float("inf") else f"{pf:.2f}"
        cards.append(f"""
        <div class="card{hero}">
          <h3>{d['labels'][name]}</h3>
          <div class="big {cls}">{_fmt_pct(ret)}</div>
          <div class="sub">final ${s.get('final_equity', 0):,.0f} ·
              {s.get('n_trades', 0)} trades · win {s.get('win_rate', 0):.0%}</div>
          <div class="sub">Sharpe {s.get('sharpe', 0):.2f} · PF {pf_s} ·
              maxDD {_fmt_pct(s.get('max_drawdown', 0))}</div>
        </div>""")

    # -- verdict -------------------------------------------------------------
    ok_n = sum(1 for _, ok in d["checks"] if ok)
    banner_cls = "pass" if d["verdict_pass"] else "fail"
    banner_txt = ("ALL SYSTEMS GO — pipeline checks passed"
                  if d["verdict_pass"] else
                  f"{len(d['checks']) - ok_n} CHECK(S) FAILED — do not trade this config")
    checks_html = "".join(
        f"<li><span class='{'p' if ok else 'f'}'>{'✓' if ok else '✗'}</span>{label}</li>"
        for label, ok in d["checks"]
    )

    # -- walk-forward table --------------------------------------------------
    wf = d["wf"]
    rows = []
    for f in wf.folds:
        oos_ret = f.oos_stats.get("total_return", 0)
        cls = "pos" if oos_ret >= 0 else "neg"
        rows.append(f"""
        <tr><td>{f.fold}</td>
            <td><code>{f.best_params}</code></td>
            <td>{f.is_stats.get('sharpe', 0):.2f}</td>
            <td class="{cls}">{_fmt_pct(oos_ret)}</td>
            <td>{f.oos_stats.get('sharpe', 0):.2f}</td>
            <td>{f.oos_stats.get('n_trades', 0)}</td></tr>""")
    wf_table = f"""
    <table><tr><th>Fold</th><th>Best params (IS)</th><th>IS Sharpe</th>
    <th>OOS return</th><th>OOS Sharpe</th><th>OOS trades</th></tr>{''.join(rows)}</table>"""

    # -- Monte Carlo ---------------------------------------------------------
    def mc_block(title: str, mc) -> str:
        if mc is None:
            return ""
        import numpy as np
        fr, md = mc.final_returns, mc.max_drawdowns
        p = lambda a, q: float(np.percentile(a, q))
        return f"""
        <div class="card">
          <h3>{title}</h3>
          <div class="kv">
            <div><span>median return</span><b>{p(fr,50):+.1%}</b></div>
            <div><span>p5 (bad luck)</span><b class="neg">{p(fr,5):+.1%}</b></div>
            <div><span>p95</span><b class="pos">{p(fr,95):+.1%}</b></div>
            <div><span>P(return &lt; 0)</span><b>{(fr<0).mean():.1%}</b></div>
            <div><span>median maxDD</span><b>{p(md,50):.1%}</b></div>
            <div><span>worst maxDD</span><b class="neg">{md.min():.1%}</b></div>
            <div><span>P(maxDD &lt; −25%)</span><b>{(md<-0.25).mean():.1%}</b></div>
            <div><span>sims</span><b>{mc.n_sims:,}</b></div>
          </div>
        </div>"""

    # -- risk panel ----------------------------------------------------------
    r, c = d["risk"], d["costs"]
    risk_html = f"""
    <div class="card"><h3>Risk rules (live)</h3><div class="kv">
      <div><span>risk / trade</span><b>{r.risk_per_trade:.1%}</b></div>
      <div><span>daily loss limit</span><b>−{r.max_daily_loss:.0%} → halt day</b></div>
      <div><span>kill switch</span><b>−{r.max_drawdown:.0%} → flatten+stop</b></div>
      <div><span>max leverage</span><b>{r.max_leverage:.0f}×</b></div>
      <div><span>stop / trail</span><b>{r.default_stop_atr} / {r.trail_atr} × ATR</b></div>
      <div><span>min size</span><b>{r.min_units:,} units</b></div>
    </div></div>
    <div class="card"><h3>Costs (every fill)</h3><div class="kv">
      <div><span>spread</span><b>{c.spread_pips} pips</b></div>
      <div><span>slippage</span><b>{c.slippage_pips} pips / fill</b></div>
      <div><span>commission</span><b>${c.commission_per_lot}/lot/side</b></div>
      <div><span>execution</span><b>next bar open</b></div>
      <div><span>pair</span><b>{d['pair']}</b></div>
      <div><span>bars</span><b>{d['bars']:,} daily</b></div>
    </div></div>"""

    trades_link = ("<a href='/trades.csv'>ensemble trades CSV</a>"
                   if len(d.get("ensemble_trades", [])) else "")

    return f"""<!doctype html><html><head><meta charset="utf-8">
    <title>forex-executioner dashboard</title><style>{CSS}</style></head><body>
    {head}<main>

    <div class="banner {banner_cls}">{banner_txt}
      <span class="sub" style="color:var(--dim);float:right">
      {ok_n}/{len(d['checks'])} checks · computed in {d['elapsed']:.1f}s · seed {d['seed']}</span>
    </div>
    <ul class="checks">{checks_html}</ul>

    <h2>Strategies · after costs</h2>
    <div class="grid">{''.join(cards)}</div>

    <h2>Equity curves</h2>
    <img class="chart" src="/img/equity_ensemble.png" alt="ensemble equity">
    <div class="grid" style="margin-top:14px">
      <img class="chart" src="/img/equity_trend.png" alt="trend equity">
      <img class="chart" src="/img/equity_meanrev.png" alt="meanrev equity">
      <img class="chart" src="/img/equity_momentum.png" alt="momentum equity">
    </div>

    <h2>Walk-forward validation · ensemble
      <span class="badge {'ok' if wf.robust else 'bad'}">
      WFE {wf.wfe:.2f} · {'robust' if wf.robust else 'weak/overfit'}</span></h2>
    <p class="sub" style="color:var(--dim)">
      Rolling 4:1 in-sample/out-of-sample, Calmar objective, params frozen before
      each OOS fold. Stitched OOS: return {_fmt_pct(wf.oos_stats.get('total_return',0))},
      Sharpe {wf.oos_stats.get('sharpe',0):.2f},
      maxDD {_fmt_pct(wf.oos_stats.get('max_drawdown',0))}.</p>
    {wf_table}
    <img class="chart" style="margin-top:14px" src="/img/equity_walkforward.png"
         alt="walk-forward equity">

    <h2>Monte Carlo · 2,000 trade resamples</h2>
    <div class="grid">
      {mc_block('Base run', d['mc'])}
      {mc_block('Stress: +1.0 pip extra cost', d['mc_stress'])}
      {risk_html}
    </div>

    <h2>Next steps</h2>
    <div class="card">
      <ol style="margin:0;padding-left:20px;line-height:1.9">
        <li>Re-run this dashboard on <b>real candles</b> — CSV:
            <code>.venv/bin/python -m forex_executioner backtest --data eurusd.csv</code></li>
        <li>Walk-forward + Monte Carlo must still pass on real data.</li>
        <li>Paper-trade ≥ 30 days (<code>live --mode paper</code>), then OANDA practice
            ≥ 30 days, then — only then — real capital.</li>
      </ol>
      <p style="color:var(--dim);margin-bottom:0">{trades_link}</p>
    </div>

    <footer>
      <b>Synthetic-data disclaimer:</b> {d['synthetic']} Passing checks here proves the
      <i>pipeline</i> works, not that an edge exists. Re-run on real market data before
      risking money. Educational software — not financial advice; leveraged FX can lose
      more than your deposit. No profitability is guaranteed.
    </footer>
    </main></body></html>"""


# --------------------------------------------------------------- routes ------


@app.get("/")
def index() -> str:
    return _render()


@app.get("/run")
def run() -> Response:
    seed = int(request.args.get("seed", 42))
    bars = int(request.args.get("bars", 2600))
    bars = max(600, min(bars, 20_000))
    _start_run(seed, bars, "EURUSD")
    return redirect("/")


@app.get("/img/<path:name>")
def img(name: str):
    return send_from_directory(OUT, name)


@app.get("/trades.csv")
def trades_csv() -> Response:
    d = STATE["data"]
    if d is None or len(d.get("ensemble_trades", [])) == 0:
        return Response("no trades", status=404)
    buf = io.StringIO()
    d["ensemble_trades"].to_csv(buf, index=False)
    return Response(
        buf.getvalue(), mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=ensemble_trades.csv"},
    )


if __name__ == "__main__":
    _start_run(42, 2600, "EURUSD")  # warm up while the server starts
    app.run(host="0.0.0.0", port=8787, threaded=True)
