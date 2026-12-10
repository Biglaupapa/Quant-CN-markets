"""新候选因子评估报告（HTML）：单因子 + FM、加入合成池、加入 ML（B110 vs B110 + 5）、新特征在 LGBM 中的重要性。

读 output/new_candidates_1116/ 下的结果 CSV，结论文字来自同目录 report_notes.html（手写），输出 report.html。

    python scripts/report_new_candidates.py
"""
import html
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "output/new_candidates_1116"
ML = D / "ml"
ADD = ["a1_rev", "a2_net_up", "a7_rating", "a5_rating_cov_neutral", "l2_limit_up_cnt_20"]
MODELS = ["EW-Sign", "OLS-H", "PLS", "ENet", "LGBM", "NN1", "NN2"]
MODEL_KIND = {"EW-Sign": "基准", "OLS-H": "线性", "PLS": "线性", "ENet": "线性",
              "LGBM": "非线性", "NN1": "非线性", "NN2": "非线性"}

# 单因子展示清单：(因子, 中文名, 结论标签, 结论类别)
SHOW = [
    ("a1_rev", "A1 一致预期 EPS 修正", "进 ML", "keep"),
    ("a1_rev_lag1", "A1 滞后 1 月", "前视检验通过", "check"),
    ("a2_net_up", "A2 净上调比例", "进 ML", "keep"),
    ("a2_net_up_lag1", "A2 滞后 1 月", "前视检验通过", "check"),
    ("a7_rating", "A7 综合评级（1 买入…5 卖出）", "进 ML", "keep"),
    ("a7_rating_chg", "A7 评级变化", "被 A7 覆盖", "weak"),
    ("a5_rating_cov_neutral", "A5 评级覆盖数（中性化）", "边缘，进 ML", "edge"),
    ("a5_cov_neutral", "A5 预测覆盖数（中性化）", "与上条重复", "weak"),
    ("a6_tp_upside", "A6 目标价空间", "疑前视", "bad"),
    ("a6_tp_upside_lag1", "A6 滞后 1 月", "滞后即失效", "bad"),
    ("a4_ep_fy1", "A4 预期 EP", "被 ep / est_pe 覆盖", "bad"),
    ("a3_disp", "A3 预测分歧度", "无增量", "bad"),
    ("l2_limit_up_cnt_20", "L2 近 20 日涨停次数", "进 ML", "keep"),
    ("l3_limit_down_cnt_20", "L3 近 20 日跌停次数", "控制后不显著", "weak"),
    ("n3_nb_chg_q_lag1", "N3 北向季度持股变化（滞后）", "有增量，ML 因缺失被剔", "edge"),
    ("n2_nb_chg_1m_lag1", "N2 北向月度持股变化（滞后）", "滞后后减弱", "weak"),
    ("n1_nb_hold_lag1", "N1 北向持股比例（滞后）", "与规模高相关", "weak"),
    ("t1_amt_per_trade_neutral", "T1 单笔成交金额（中性化）", "无增量", "bad"),
    ("t2_vol_per_trade_neutral", "T2 单笔成交量（中性化）", "无增量", "bad"),
]


def rd(p, **kw):
    return pd.read_csv(p, **kw) if p.exists() else None


def f(x, n=2, sign=False, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    if pct:
        x = x * 100
    s = f"{x:+.{n}f}" if sign else f"{x:.{n}f}"
    return s.replace("-", "−")


def dcls(x, eps=0.0):
    if x is None or not np.isfinite(x):
        return ""
    return "pos" if x > eps else ("neg" if x < -eps else "")


# ── 1. 单因子 + FM ────────────────────────────────────────────────────
def single_table():
    S = {g: rd(D / f"g_{g}/summary.csv", index_col=0) for g in ["off", "on"]}
    F = {g: rd(D / f"g_{g}/fm.csv", index_col=0) for g in ["off", "on"]}
    rows = []
    for nm, cn, tag, cat in SHOW:
        s0, f0, s1, f1 = S["off"].loc[nm], F["off"].loc[nm], S["on"].loc[nm], F["on"].loc[nm]
        t0, t1 = f0["控制后 t"], f1["控制后 t"]
        rows.append(
            f"<tr><td class='l'><span class='nm'>{cn}</span><code>{nm}</code></td>"
            f"<td>{s0['起']}</td><td>{int(s0['月均只数']):,}</td>"
            f"<td>{f(s0['ICIR'])}</td><td>{f(s0['EW_LS夏普'])}</td><td>{f(s0['VW_LS夏普'])}</td>"
            f"<td>{f(f0['单变量 t'], 1)}</td><td class='{'sig' if abs(t0) >= 3 else ''}'>{f(t0, 1)}</td>"
            f"<td class='sep'>{f(s1['ICIR'])}</td><td>{f(s1['EW_LS夏普'])}</td>"
            f"<td class='{'sig' if abs(t1) >= 3 else ''}'>{f(t1, 1)}</td>"
            f"<td class='l'><span class='chip {cat}'>{tag}</span></td></tr>")
    head = ("<tr><th rowspan=2 class='l'>因子</th><th rowspan=2>起</th><th rowspan=2>月均只数<br><small>g 关</small></th>"
            "<th colspan=5>规则 g 关（a–f）</th><th colspan=3 class='sep'>规则 g 开（剔最小 30%）</th><th rowspan=2 class='l'>判断</th></tr>"
            "<tr><th>ICIR</th><th>EW 夏普</th><th>VW 夏普</th><th>FM 单变量 t</th><th>FM 控制后 t</th>"
            "<th class='sep'>ICIR</th><th>EW 夏普</th><th>FM 控制后 t</th></tr>")
    return f"<div class='tw'><table class='num'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table></div>"


# ── 2. 加入合成池 ─────────────────────────────────────────────────────
def pool_section():
    out = []
    P = {g: rd(D / f"g_{g}/pool_add.csv") for g in ["off", "on"]}
    segs = ["全样本 2007 起", "样本外 2019 起"]
    for g in ["off", "on"]:
        p = P[g]
        if p is None:
            continue
        rows = []
        for name in p["方案"].unique():
            cells = []
            for seg in segs:
                r = p[(p["方案"] == name) & (p["区间"] == seg)].iloc[0]
                base = name.startswith("基准")
                cells.append(f"<td class='sep'>{f(r['EW夏普'])}</td>"
                             + ("<td>—</td>" if base else f"<td class='{dcls(r['ΔEW夏普'], 0.02)}'>{f(r['ΔEW夏普'], sign=True)}</td>")
                             + f"<td>{f(r['VW夏普'])}</td>"
                             + ("<td>—</td>" if base else f"<td class='{dcls(r['ΔVW夏普'], 0.02)}'>{f(r['ΔVW夏普'], sign=True)}</td>")
                             + f"<td>{f(r['ICIR'])}</td>")
            cls = " class='base'" if name.startswith("基准") else (" class='all'" if "一起" in name else "")
            rows.append(f"<tr{cls}><td class='l'>{html.escape(name)}</td>{''.join(cells)}</tr>")
        head = ("<tr><th rowspan=2 class='l'>方案</th>"
                + "".join(f"<th colspan=5 class='sep'>{s}</th>" for s in segs) + "</tr><tr>"
                + "<th class='sep'>EW 夏普</th><th>Δ</th><th>VW 夏普</th><th>Δ</th><th>ICIR</th>" * 2 + "</tr>")
        lbl = "规则 g 关（a–f，主框架默认）" if g == "off" else "规则 g 开（剔最小 30%）"
        out.append(f"<h3>{lbl}</h3><div class='tw'><table class='num'><thead>{head}</thead>"
                   f"<tbody>{''.join(rows)}</tbody></table></div>")
    return "".join(out)


# ── 3. ML ────────────────────────────────────────────────────────────
def ml_load():
    M = {}
    for g in ["off", "on"]:
        for v in ["base", "aug"]:
            M[(g, v)] = rd(ML / f"{v}_g{g}/model_summary.csv", index_col=0)
    return M


def ml_table(M):
    rows = []
    for m in MODELS:
        for g in ["off", "on"]:
            b, a = M[(g, "base")], M[(g, "aug")]
            if b is None or a is None or m not in b.index or m not in a.index:
                rows.append(f"<tr><td class='l'>{m}</td><td>g {'关' if g == 'off' else '开'}</td>"
                            f"<td colspan=12 class='l muted'>未完成</td></tr>")
                continue
            rb, ra = b.loc[m], a.loc[m]
            cells = []
            for col, n in [("ls_sharpe", 2), ("ls_sharpe_vw", 2), ("ic", 3), ("r2_oos", 2)]:
                d = ra[col] - rb[col]
                eps = {"ls_sharpe": 0.05, "ls_sharpe_vw": 0.05, "ic": 0.002, "r2_oos": 0.05}[col]
                cells.append(f"<td class='sep'>{f(rb[col], n)}</td><td>{f(ra[col], n)}</td>"
                             f"<td class='{dcls(d, eps)}'>{f(d, n, sign=True)}</td>")
            first = g == "off"
            mcell = (f"<td class='l' rowspan=2><b>{m}</b><small class='kind'>{MODEL_KIND[m]}</small></td>"
                     if first else "")
            rows.append(f"<tr class='{'g0' if first else 'g1'}'>{mcell}<td>g {'关' if first else '开'}</td>{''.join(cells)}</tr>")
    head = ("<tr><th rowspan=2 class='l'>模型</th><th rowspan=2>规则 g</th>"
            "<th colspan=3 class='sep'>多空夏普（等权）</th><th colspan=3 class='sep'>多空夏普（A 股市值加权）</th>"
            "<th colspan=3 class='sep'>月度 IC</th><th colspan=3 class='sep'>R²<sub>oos</sub>（%）</th></tr><tr>"
            + "<th class='sep'>B110</th><th>+5</th><th>Δ</th>" * 4 + "</tr>")
    return f"<div class='tw'><table class='num ml'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table></div>"


def ml_chart(M, col="ls_sharpe", title="等权多空夏普"):
    """哑铃图：每个模型两行（g 关 / g 开），空心 = B110，实心 = B110 + 5。"""
    pts = []
    for m in MODELS:
        for g in ["off", "on"]:
            b, a = M[(g, "base")], M[(g, "aug")]
            if b is None or a is None or m not in b.index or m not in a.index:
                continue
            pts.append((m, g, b.loc[m, col], a.loc[m, col]))
    if not pts:
        return "<p class='muted'>ML 结果尚未完成。</p>"
    vals = [v for p in pts for v in p[2:]]
    lo, hi = np.floor(min(vals) * 4) / 4, np.ceil(max(vals) * 4) / 4
    lo = min(lo, 0.0)
    W, L, R, rh, top = 640, 118, 24, 18, 28
    H = top + len(MODELS) * (2 * rh + 10) + 26
    x = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)
    s = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='{title}：B110 与 B110+5 对比'>"]
    t = lo
    while t <= hi + 1e-9:
        s.append(f"<line x1='{x(t):.1f}' x2='{x(t):.1f}' y1='{top - 6}' y2='{H - 22}' class='grid'/>"
                 f"<text x='{x(t):.1f}' y='{H - 6}' class='tick' text-anchor='middle'>{f(t, 2)}</text>")
        t += 0.25 if hi - lo <= 3 else 0.5
    y = top
    for m in MODELS:
        s.append(f"<text x='8' y='{y + rh + 2}' class='mlab'>{m}</text>")
        for g in ["off", "on"]:
            p = next((p for p in pts if p[0] == m and p[1] == g), None)
            yy = y + rh / 2 + (0 if g == "off" else rh)
            s.append(f"<text x='{L - 8}' y='{yy + 4}' class='glab' text-anchor='end'>g {'关' if g == 'off' else '开'}</text>")
            if p:
                _, _, b, a = p
                c = "up" if a - b > 0.05 else ("dn" if a - b < -0.05 else "fl")
                s.append(f"<line x1='{x(b):.1f}' x2='{x(a):.1f}' y1='{yy}' y2='{yy}' class='bar {c}'/>"
                         f"<circle cx='{x(b):.1f}' cy='{yy}' r='4.5' class='db'/>"
                         f"<circle cx='{x(a):.1f}' cy='{yy}' r='4.5' class='da {c}'/>")
        y += 2 * rh + 10
    s.append("</svg>")
    return "".join(s)


def importance_table():
    rows = []
    for g in ["off", "on"]:
        imp = rd(ML / f"aug_g{g}/variable_importance.csv", index_col=0)
        if imp is None:
            continue
        n = len(imp)
        rk_r2 = imp["r2"].rank(ascending=False, method="min")
        rk_ic = imp["ic"].rank(ascending=False, method="min")
        for a in ADD:
            if a not in imp.index:
                continue
            rows.append(f"<tr><td class='l'><code>{a}</code></td><td>g {'关' if g == 'off' else '开'}</td>"
                        f"<td>{f(imp.loc[a, 'r2'], 1, pct=True)}</td><td>{int(rk_r2[a])} / {n}</td>"
                        f"<td>{f(imp.loc[a, 'ic'], 1, pct=True)}</td><td>{int(rk_ic[a])} / {n}</td></tr>")
    if not rows:
        return "<p class='muted'>ML 结果尚未完成。</p>"
    head = ("<tr><th class='l'>新特征</th><th>规则 g</th><th>R² 口径占比（%）</th><th>排名</th>"
            "<th>IC 口径占比（%）</th><th>排名</th></tr>")
    return f"<div class='tw'><table class='num narrow'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table></div>"


def spanning_line():
    out = []
    for g in ["off", "on"]:
        cells = []
        for v, lbl in [("base", "B110"), ("aug", "B110 + 5")]:
            sp = rd(ML / f"{v}_g{g}/spanning_test.csv", index_col=0)
            if sp is None:
                cells.append(f"{lbl} —")
                continue
            a = sp.loc["_α年化"].iloc[0]
            t = sp.loc["const", "t值(NW)"]
            cells.append(f"{lbl} α {f(a, 1, pct=True)}%（t {f(t, 1)}）")
        out.append(f"<li>g {'关' if g == 'off' else '开'}：{'；'.join(cells)}</li>")
    return "<ul class='span'>" + "".join(out) + "</ul>"


CN = {"a1_rev": "A1 预期修正", "a2_net_up": "A2 净上调比例", "a7_rating": "A7 综合评级",
      "l2_limit_up_cnt_20": "L2 涨停次数", "a5_rating_cov_neutral": "A5 评级覆盖数"}
ML_SHOW = ["OLS-H", "PLS", "ENet", "LGBM", "NN1", "NN2"]


def per_factor_table():
    """逐个因子：单因子 → FM 增量 → 加入合成池 → 单独加入 ML（相对 B110），并列「5 个一起」。"""
    S = {g: rd(D / f"g_{g}/summary.csv", index_col=0) for g in ["off", "on"]}
    F = {g: rd(D / f"g_{g}/fm.csv", index_col=0) for g in ["off", "on"]}
    P = {g: rd(D / f"g_{g}/pool_add.csv") for g in ["off", "on"]}
    rows = []
    for a in ADD + ["_all"]:
        for g in ["off", "on"]:
            base = rd(ML / f"base_g{g}/model_summary.csv", index_col=0)
            run = ML / (f"aug_g{g}" if a == "_all" else f"one_{a}_g{g}")
            one = rd(run / "model_summary.csv", index_col=0)
            p = P[g]
            pname = "+ 5 个一起" if a == "_all" else f"+ {a}"
            pr = p[(p["方案"] == pname) & (p["区间"] == "样本外 2019 起")].iloc[0]
            pf = p[(p["方案"] == pname) & (p["区间"] == "全样本 2007 起")].iloc[0]
            if a == "_all":
                lead = "<td>—</td><td>—</td><td>—</td>"
            else:
                s, fm = S[g].loc[a], F[g].loc[a]
                lead = (f"<td>{f(s['ICIR'])}</td><td>{f(s['EW_LS夏普'])}</td>"
                        f"<td class='{'sig' if abs(fm['控制后 t']) >= 3 else ''}'>{f(fm['控制后 t'], 1)}</td>")
            cells = (f"<td class='sep {dcls(pf['ΔEW夏普'], 0.02)}'>{f(pf['ΔEW夏普'], sign=True)}</td>"
                     f"<td class='{dcls(pr['ΔEW夏普'], 0.02)}'>{f(pr['ΔEW夏普'], sign=True)}</td>")
            for i, m in enumerate(ML_SHOW):
                sep = " sep" if i == 0 else ""
                if one is None or m not in one.index:
                    cells += f"<td class='muted{sep}'>…</td>"
                    continue
                d = one.loc[m, "ls_sharpe"] - base.loc[m, "ls_sharpe"]
                cells += f"<td class='{dcls(d, 0.15)}{sep}'>{f(d, sign=True)}</td>"
            if one is None:
                cells += "<td class='sep muted'>…</td><td class='muted'>…</td>"
            else:
                lin = np.mean([one.loc[m, "ic"] - base.loc[m, "ic"] for m in ["OLS-H", "PLS", "ENet"]])
                nl = np.mean([one.loc[m, "ic"] - base.loc[m, "ic"] for m in ["LGBM", "NN1", "NN2"]])
                cells += (f"<td class='sep {dcls(lin, 0.002)}'>{f(lin, 3, sign=True)}</td>"
                          f"<td class='{dcls(nl, 0.002)}'>{f(nl, 3, sign=True)}</td>")
            first = g == "off"
            name = "5 个一起" if a == "_all" else CN[a]
            mcell = (f"<td class='l' rowspan=2><b>{name}</b>"
                     + ("" if a == "_all" else f"<code>{a}</code>") + "</td>") if first else ""
            rows.append(f"<tr class='{'g0' if first else 'g1'}{' all' if a == '_all' and first else ''}'>{mcell}"
                        f"<td>g {'关' if first else '开'}</td>{lead}{cells}</tr>")
    head = ("<tr><th rowspan=2 class='l'>因子</th><th rowspan=2>规则 g</th>"
            "<th colspan=3>单因子</th><th colspan=2 class='sep'>加入合成池 ΔEW 夏普</th>"
            "<th colspan=6 class='sep'>单独加入 ML：Δ 等权多空夏普（vs B110）</th>"
            "<th colspan=2 class='sep'>Δ 月度 IC 均值</th></tr><tr>"
            "<th>ICIR</th><th>EW 夏普</th><th>FM 控制后 t</th><th class='sep'>2007 起</th><th>2019 起</th>"
            + "".join(f"<th{' class=sep' if i == 0 else ''}>{m}</th>" for i, m in enumerate(ML_SHOW))
            + "<th class='sep'>线性 3 个</th><th>非线性 3 个</th></tr>")
    return f"<div class='tw'><table class='num ml'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table></div>"


CSS = """
:root{
  /* 研究报告：单栏阅读 + 宽表格横向滚动；冷灰纸面、墨蓝正文、青绿表示改善、砖红表示变差 */
  --bg:#f5f6f4;--surface:#ffffff;--fg:#1d2329;--muted:#5d6670;--line:#d9ddd8;--accent:#1f5f74;
  --pos:#17785a;--pos-bg:#e3f2ec;--neg:#a8402f;--neg-bg:#f7e6e1;--edge:#8a6a12;--edge-bg:#f6eed3;
  --chip:#eceeea;--zebra:#f9faf8;
  --display:"Noto Serif SC","Songti SC","STSong",serif;
  --body:"PingFang SC","Hiragino Sans GB","Noto Sans SC","Microsoft YaHei",system-ui,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,"SF Mono",Menlo,monospace;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#14181b;--surface:#1b2024;--fg:#e3e7ea;--muted:#9aa4ad;--line:#2f363c;--accent:#7cc2d6;
  --pos:#5fd0a4;--pos-bg:#173a2f;--neg:#ef8e7c;--neg-bg:#45231d;--edge:#e3c05e;--edge-bg:#3c3317;
  --chip:#262c31;--zebra:#1e2328;color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#14181b;--surface:#1b2024;--fg:#e3e7ea;--muted:#9aa4ad;--line:#2f363c;--accent:#7cc2d6;
  --pos:#5fd0a4;--pos-bg:#173a2f;--neg:#ef8e7c;--neg-bg:#45231d;--edge:#e3c05e;--edge-bg:#3c3317;
  --chip:#262c31;--zebra:#1e2328;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:15px/1.7 var(--body);
  padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:32px 64px}
main{max-width:1060px;margin:0 auto;display:grid;gap:40px}
header{display:grid;gap:8px;border-bottom:2px solid var(--fg);padding-bottom:20px}
.eyebrow{font-size:12px;letter-spacing:.12em;color:var(--muted)}
h1{font:600 30px/1.3 var(--display);margin:0;text-wrap:balance}
h2{font:600 21px/1.4 var(--display);margin:0;text-wrap:balance}
h3{font-size:15px;margin:18px 0 8px;color:var(--accent)}
section{display:grid;gap:12px;min-width:0}
p,li{max-width:68ch}
p{margin:0}
.muted,small{color:var(--muted)}
code{font:12px var(--mono);color:var(--muted)}
.meta{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted)}
.notes{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:20px 22px;display:grid;gap:12px}
.notes h3{margin:4px 0 0}
.notes ul{margin:0;padding-left:1.2em;display:grid;gap:6px}
table.verdict td{white-space:normal;min-width:150px;vertical-align:top;font-size:13px;line-height:1.55}
table.verdict .chip{margin-right:4px}
.tw{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:13px}
table.narrow{width:auto;min-width:60%}
th,td{padding:6px 9px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--line)}
th{font-weight:600;font-size:12px;color:var(--muted);background:var(--zebra)}
.num td{font-variant-numeric:tabular-nums;font-family:var(--mono);font-size:12.5px}
td.l,th.l{text-align:left;font-family:var(--body)}
td.l .nm{display:block;font-size:13px;color:var(--fg)}
.sep{border-left:1px solid var(--line)}
td.sig{font-weight:700}
td.pos{color:var(--pos);background:var(--pos-bg)}
td.neg{color:var(--neg);background:var(--neg-bg)}
tr.base td{background:var(--zebra);font-weight:600}
tr.all td{border-top:2px solid var(--line);font-weight:600}
table.ml tr.g0 td{border-top:1px solid var(--line)}
table.ml tr.g0 td:not([rowspan]){border-bottom-style:dashed}
.kind{display:block;font-size:11px;font-family:var(--body)}
.chip{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;background:var(--chip);color:var(--muted)}
.chip.keep{background:var(--pos-bg);color:var(--pos)}
.chip.check{background:var(--pos-bg);color:var(--pos);opacity:.8}
.chip.edge{background:var(--edge-bg);color:var(--edge)}
.chip.bad{background:var(--neg-bg);color:var(--neg)}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:16px}
figure{margin:0;background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:12px 12px 6px;min-width:0}
figcaption{font-size:13px;font-weight:600;margin-bottom:4px}
svg{width:100%;height:auto;display:block}
svg .grid{stroke:var(--line);stroke-width:1}
svg .tick{fill:var(--muted);font:11px var(--mono)}
svg .mlab{fill:var(--fg);font:600 12px var(--body)}
svg .glab{fill:var(--muted);font:11px var(--body)}
svg .bar{stroke-width:3;stroke:var(--muted)}
svg .bar.up{stroke:var(--pos)} svg .bar.dn{stroke:var(--neg)}
svg .db{fill:var(--surface);stroke:var(--fg);stroke-width:1.5}
svg .da{fill:var(--muted)} svg .da.up{fill:var(--pos)} svg .da.dn{fill:var(--neg)}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--muted)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:middle}
.legend .o{border:1.5px solid var(--fg)} .legend .u{background:var(--pos)} .legend .d{background:var(--neg)}
ul.span{margin:0;padding-left:1.2em;font-size:13px}
footer{font-size:12px;color:var(--muted);border-top:1px solid var(--line);padding-top:14px}
"""


def main():
    M = ml_load()
    done = sum(v is not None for v in M.values())
    notes_p = D / "report_notes.html"
    notes = notes_p.read_text() if notes_p.exists() else "<p class='muted'>结论待补。</p>"
    legend = ("<div class='legend'><span><i class='o'></i>B110 基线</span><span><i class='u'></i>+5 后（改善 &gt; 0.05）</span>"
              "<span><i class='d'></i>+5 后（变差 &gt; 0.05）</span></div>")
    page = f"""<title>新增因子增量检验</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@600&family=IBM+Plex+Mono:wght@400;600&display=swap">
<style>{CSS}</style>
<main>
<header>
  <div class="eyebrow">QUANT · A 股 · 待办 #41 / #42 · 2026-11-17</div>
  <h1>新增因子增量检验：分析师预期、涨跌停、北向、成交笔数</h1>
  <div class="meta"><span>样本 2007-01 ~ 2026-09，月频，5 分组</span><span>规则 g 关 / 开并列</span>
  <span>ML 样本外 2019-01 ~ 2026-08（LWZ 9 / 3 年扩展窗口）</span><span>ML 已完成 {done} / 4 组</span></div>
</header>

<section class="notes">{notes}</section>

<section>
  <h2>逐个因子：从单因子到模型</h2>
  <p>每个新因子单独检验，一路看下去：单因子是否有效 → 控制现有合成池后是否有增量（FM）→ 单独加入合成池 → 单独加入 ML（B110 + 该因子，与 B110 同批同设置）。
  最后两行是 5 个一起加入，作对照。ML 夏普 |Δ| &gt; 0.15 才着色（LGBM 单次结果的噪声量级）；合成池 |Δ| &gt; 0.02 着色。ML 为样本外 2019 起、10 分组。</p>
  {per_factor_table()}
</section>

<section>
  <h2>一、单个新因子：独立效果与控制后增量</h2>
  <p>IC / ICIR / 多空按 IC 方向做多好的一端；EW = 组内等权，VW = 组内 A 股市值加权。FM = Fama-MacBeth，各变量截面秩化到 [−1, 1]，
  控制现有合成池 10 因子（部分因子另加机制最近的既有因子），Newey-West 6 阶 t；|t| ≥ 3 加粗。分析师类只在有覆盖的股票上有值（约一半），
  北向 2017 起，涨跌停 2015 起。</p>
  {single_table()}
</section>

<section>
  <h2>二、加入现有合成池（10 因子等权）</h2>
  <p>与主框架合成同口径：限定组建日股票池 → 池内去极值、标准化 → 方向对齐 → 等权；新因子方向按经济含义预先设定。
  新因子缺值的股票只用其余因子打分。Δ 为相对同区间基准；|Δ| &gt; 0.02 着色。年化与夏普为框架几何口径（g 关基准 1.53 与框架 11-02 输出一致）。</p>
  {pool_section()}
</section>

<section>
  <h2>三、加入 ML 模型：B110 vs B110 + 5 个新特征</h2>
  <p>同批、同设置，只差特征集：基线为现行 110 个特征，增量版加 <code>a1_rev</code>、<code>a2_net_up</code>、<code>a7_rating</code>、
  <code>a5_rating_cov_neutral</code>、<code>l2_limit_up_cnt_20</code>。北向 N3 因训练期缺失率 80% 被 ML 管道剔除，未参与；
  <code>l2</code> 在第 1 个窗口（2019）因训练期有效月不足 24 个被置 0。10 分组多空，|Δ| 超过阈值着色（夏普 0.05、IC 0.002、R² 0.05）。
  ⚠ LGBM 单次结果对输入敏感，±0.15 视为噪声。</p>
  <div class="charts">
    <figure><figcaption>等权多空夏普</figcaption>{ml_chart(M, 'ls_sharpe')}{legend}</figure>
    <figure><figcaption>A 股市值加权多空夏普</figcaption>{ml_chart(M, 'ls_sharpe_vw', '市值加权多空夏普')}{legend}</figure>
  </div>
  {ml_table(M)}
  <h3>张成检验（OLS-H 多空 ~ 合成 + size + amihud，NW 6 阶）</h3>
  {spanning_line()}
</section>

<section>
  <h2>四、新特征在模型里起多大作用（LGBM 置零法重要性）</h2>
  <p>增量版模型中，每个窗口训练集上把该特征置零后 R² / IC 的下降，归一化为占全部特征之和的比例，8 个窗口平均（GKX 2020 §3.3）。
  只对 LGBM 计算（框架默认）；线性模型与神经网络未单独做。</p>
  {importance_table()}
</section>

<footer>
  脚本：<code>scripts/test_new_candidates.py</code>（单因子）、<code>scripts/fm_new_candidates.py</code>（FM）、
  <code>scripts/pool_add_candidates.py</code>（合成池）、<code>scripts/run_ml_candidates.py</code>（ML）、
  <code>scripts/report_new_candidates.py</code>（本页）。结果目录 <code>output/new_candidates_1116/</code>。
  均为脚本内构建的候选因子，未进入框架 <code>FACTOR_FLAGS</code> / <code>COMBINE_FACTORS</code>。
</footer>
</main>
"""
    out = D / "report.html"
    out.write_text(page)
    print(f"→ {out}（ML {done}/4 组）")


if __name__ == "__main__":
    main()
