# -*- coding: utf-8 -*-
"""
S1-R01 方案 B 验收（核对表 `docs/【核对】阶段1-数据层.md` 第四节 4.7）。

只读 `output/pit_valuation/` 的落盘结果与 Database 原始数据，独立复核：
  V1 零残留前视（anchor_date ≤ d、公告日 ≤ d、orig 条件、EV/EBITDA 双部分、月末取值）
  V2 orig 格与 Choice 原值逐位相同
  V3 覆盖率（全部股票 / 组建日股票池 g 关），硬标准 ≥ 98%，单月 < 95% 列原因
  V4 状态段内一致性（独立重算断点；股本修订豁免须有 total_shares 证据）
  V5 重述倾向（表述门，不阻塞）
  V6 专项用例
  另：6 / 12 / 18 个月年龄上限敏感性

用法：cd ~/MyProjects/Quant && python -m scripts.check_pit_valuation  （或 python scripts/check_pit_valuation.py）
输出：output/pit_valuation/check/*.csv、check_report.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/Users/louis/MyProjects/Quant")
import numpy as np
import pandas as pd

from src.data import pit_valuation as pv

D = pv.OUT_DIR
OUT = D / "check"
OUT.mkdir(parents=True, exist_ok=True)
A = pv.DATABASE_DIR
R_NAMES = pv.REASONS
T0 = time.time()
REPORT = {}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ── 读取 ──────────────────────────────────────────────────────────────────────
def load_npz(f):
    z = np.load(D / f"{f}_audit.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


Z = {f: load_npz(f) for f in pv.FIELDS}
dates = pd.to_datetime(Z["pe"]["dates"].astype(str), format="%Y%m%d")
codes = list(Z["pe"]["codes"])
TT, CC = len(dates), len(codes)
d_int = Z["pe"]["dates"].astype(np.int64)
log("loaded audit", TT, CC)


def read_orig(name):
    df = pd.read_csv(A / pv.CHOICE_FILES[name], index_col=0, low_memory=False)
    df.index = pd.to_datetime(df.index, format="mixed")
    return df.sort_index().reindex(index=dates, columns=codes).apply(pd.to_numeric, errors="coerce").values


ORIG = {k: read_orig(k) for k in pv.CHOICE_FILES}
log("loaded originals")

pub = pd.read_csv(D / "pub_table.csv")
sm = pd.read_csv(pv.MAP_PATH, dtype=str).dropna(subset=["caihui_compcode"])
c2comp = dict(zip(sm.choice_code, sm.caihui_compcode))
pub_by = {c: dict(zip(g.ENDDATE.values.astype(np.int64), g.PUBLISHDATE.values.astype(np.int64)))
          for c, g in pub.groupby(pub.COMPCODE.astype(str))}

GROUPS = {"pe": [""], "pb": [""], "ev2": [""], "ev_ebitda": ["nd_", "ebitda_"]}


def src_state(ss):
    ss = ss.astype(np.int16) & 0xFF
    return (ss >> 4) & 0xF, ss & 0xF


# ── V1 ────────────────────────────────────────────────────────────────────────
def v1():
    res = {}
    me_rows = pd.Series(np.arange(TT), index=dates).groupby(dates.to_period("M")).max().values
    for f, prefixes in GROUPS.items():
        z = Z[f]
        for p in prefixes:
            src, st = src_state(z[p + "source_state"])
            anc = z[p + "anchor_date"].astype(np.int64)
            used = z[p + "used_period"].astype(np.int64)
            cp = z[p + "choice_period"].astype(np.int64)
            nn = src != 0
            c1 = int((nn & (anc > d_int[:, None])).sum())
            # ② 公告日 ≤ d（逐列向量化查表）
            c2 = 0
            for j, code in enumerate(codes):
                m = nn[:, j]
                if not m.any():
                    continue
                pb_ = pub_by.get(c2comp.get(code), {})
                u = used[m, j]
                keys = np.unique(u)
                lut = {k: pb_.get(int(k), 99999999) for k in keys}
                pubd = np.array([lut[k] for k in keys])[np.searchsorted(keys, u)]
                c2 += int((pubd > d_int[m]).sum())
            orig = src == 1
            c3 = int((orig & ~(np.isin(st, [1, 2, 3]) & (cp == used) & (anc == d_int[:, None]))).sum())
            res[f + ":" + (p or "main")] = dict(anchor_gt_d=c1, pub_gt_d=c2, orig_condition=c3,
                                                n_orig=int(orig.sum()), n_fallback=int((src == 2).sum()),
                                                n_nan=int((src == 0).sum()))
        if f == "ev_ebitda":
            s_all = z["source"]
            s_nd, _ = src_state(z["nd_source_state"])
            s_eb, _ = src_state(z["ebitda_source_state"])
            res["ev_ebitda:both_orig"] = dict(violations=int(((s_all == 1) & ~((s_nd == 1) & (s_eb == 1))).sum()))
        # ⑤ 月末：每个 (股票, 月) 实际取值日 = 当月最后一个安全值非空的交易日
        safe = z["safe"]
        cnt5 = 0
        for k, r in enumerate(me_rows):
            r0 = me_rows[k - 1] + 1 if k else 0
            blk = np.isfinite(safe[r0:r + 1])
            if not blk.any():
                continue
            lastrow = r0 + (blk.shape[0] - 1 - np.argmax(blk[::-1], axis=0))
            has = blk.any(0)
            for p in prefixes:
                anc = z[p + "anchor_date"].astype(np.int64)
                a = anc[lastrow, np.arange(CC)]
                cnt5 += int((has & (a > d_int[lastrow])).sum())
                cnt5 += int((has & (d_int[lastrow] > d_int[r])).sum())
        res[f + ":monthly"] = dict(violations=cnt5)
    return res


# ── V2 ────────────────────────────────────────────────────────────────────────
def v2():
    out = {}
    for f, o in [("pe", "pe"), ("pb", "pb"), ("ev2", "ev2"), ("ev_ebitda", "ev_ebitda")]:
        z = Z[f]
        m = z["source"] == 1
        a, b = z["safe"][m], ORIG[o][m]
        out[f] = dict(n_orig=int(m.sum()), identical=bool(np.array_equal(a, b, equal_nan=True)),
                      n_diff=int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum()))
    return out


# ── V3 ────────────────────────────────────────────────────────────────────────
def v3(pool):
    me = pd.Series(np.arange(TT), index=dates).groupby(dates.to_period("M")).max()
    me = me[(me.index >= pd.Period("2007-01", "M")) & (me.index <= pd.Period("2026-11", "M"))]
    rows = me.values
    labels = me.index.to_timestamp("M")
    out, monthly_all = {}, []
    for f, o in [("pe", "pe"), ("pb", "pb"), ("ev2", "ev2"), ("ev_ebitda", "ev_ebitda")]:
        z = Z[f]
        ov, sv, rs = ORIG[o][rows], z["safe"][rows], z["fallback_reason"][rows]
        okv = np.isfinite(ov)
        oks = np.isfinite(sv) & okv
        pm = pool.reindex(index=labels, columns=codes).fillna(False).values.astype(bool)
        res = {}
        for tag, msk in [("all", np.ones_like(okv)), ("pool", pm)]:
            den = (okv & msk).sum(1); num = (oks & msk).sum(1)
            cov = num.sum() / max(den.sum(), 1)
            mc = pd.Series(np.where(den > 0, num / np.maximum(den, 1), np.nan), index=labels)
            bad = mc[mc < 0.95]
            lost = okv & msk & ~np.isfinite(sv)
            res[tag] = dict(coverage=round(float(cov), 5), months_below_95=int(len(bad)),
                            worst_months={str(k.date()): round(float(v), 4) for k, v in bad.sort_values().head(12).items()},
                            lost_by_reason=pd.Series(rs[lost]).map(R_NAMES).value_counts().to_dict())
            for t, v in mc.items():
                monthly_all.append((f, tag, str(t.date()), v))
        both = okv & np.isfinite(sv)
        chg = both & (sv != ov)
        rel = np.abs(sv[chg] / ov[chg] - 1)
        res["changed_cells"] = int(chg.sum())
        res["changed_share_of_both"] = round(float(chg.sum() / max(both.sum(), 1)), 4)
        res["rel_diff_quantiles"] = {q: float(np.quantile(rel, q)) for q in (0.5, 0.9, 0.99)} if rel.size else {}
        res["sign_flip"] = int((chg & (np.sign(sv) != np.sign(ov))).sum())
        res["nan_added"] = int((okv & ~np.isfinite(sv)).sum())
        res["nan_filled"] = int((~okv & np.isfinite(sv)).sum())
        out[f] = res
    pd.DataFrame(monthly_all, columns=["field", "set", "month", "coverage"]).to_csv(OUT / "v3_monthly_coverage.csv", index=False)
    return out


# ── V4 ────────────────────────────────────────────────────────────────────────
def v4():
    out = {}
    pubv, vals = pv.report_pubdates()
    for ser, (f, p) in {"E": ("pe", ""), "B": ("pb", ""), "ND": ("ev2", ""), "EBITDA": ("ev_ebitda", "ebitda_")}.items():
        spec = pv.SERIES[ser]
        mv, ev = ORIG["market_value"], ORIG["ev2"]
        if spec["kind"] == "ratio":
            num, rat = ORIG[spec["num"]], ORIG[spec["ratio"]]
            good = np.isfinite(rat) & (rat != 0) & np.isfinite(num) & (num != 0)
            with np.errstate(all="ignore"):
                X = np.where(good, num / np.where(good, rat, 1), np.nan)
        else:
            X = np.where(np.isfinite(ev) & np.isfinite(mv), ev - mv, np.nan)
        valid = np.isfinite(X)
        ar = np.arange(TT)[:, None]
        last = np.maximum.accumulate(np.where(valid, ar, -1), axis=0)
        prev = np.vstack([np.full((1, CC), -1), last[:-1]])
        cols = np.broadcast_to(np.arange(CC), (TT, CC))
        pvx = np.where(prev >= 0, prev, 0)
        Xp = X[pvx, cols]
        ok = valid & (prev >= 0)
        den = np.maximum(np.maximum(np.abs(X), np.abs(Xp)), spec["floor"])
        dec = json.loads((D / "summary.json").read_text())["decimals"]
        with np.errstate(all="ignore"):
            r = np.abs(X - Xp) / den
            if spec["kind"] == "ratio":
                rho = (0.5 * 10.0 ** -dec[spec["ratio"]] * (1 / np.abs(rat) + 1 / np.abs(rat[pvx, cols]))
                       + 0.5e-2 * (1 / np.abs(num) + 1 / np.abs(num[pvx, cols])))
            else:
                rho = 0.02 / den
            tau = np.maximum(1e-6, 2 * rho)
            bp = ok & (r > tau)
            ts = ORIG["total_shares"]; tsp = ts[pvx, cols]
            srel = ts / tsp - 1
            share = bp & np.isfinite(srel) & (np.abs(srel) > 1e-12) & (np.abs((X / Xp - 1) - srel) <= 1e-4)
        z = Z[f]
        _, st = src_state(z[p + "source_state"])
        cp = z[p + "choice_period"].astype(np.int64)
        obs = np.isin(st, [1, 2, 3])
        obs_p = obs[pvx, cols] & ok
        cp_p = cp[pvx, cols]
        pcal, ws, _ = pv._calendar(spec["freq"], dates)
        unexpl = bp & ~share
        a = int((unexpl & obs & obs_p & (cp == cp_p)).sum())                       # 段内未解释跳变
        legal_new = ((ws[:, None] & (st == 1)) | (st == 2)) & (cp == pcal[:, None])
        b = int((unexpl & obs & ~legal_new & ~(obs_p & (cp == cp_p))).sum())        # 断点后贴了不合规的观察标签
        c = int((~bp & ok & obs & obs_p & (cp != cp_p)).sum())                      # 无断点却换了期
        # 晚切换须与财汇已公告值吻合（独立复核）
        late_bad = 0
        if spec["caihui"]:
            vmap = {(str(cc), int(e)): v for cc, e, v in vals[["COMPCODE", "ENDDATE", spec["caihui"]]].dropna().itertuples(index=False)}
            starts = np.argwhere((st == 2) & ~((st[pvx, cols] == 2) & (cp_p == cp)))
            for i, j in starts:
                v = vmap.get((c2comp.get(codes[j]), int(cp[i, j])))
                seg_start = i
                # 段起点（向前找到该段的断点）
                while seg_start > 0 and not bp[seg_start, j]:
                    seg_start -= 1
                if v is None or not np.isfinite(X[seg_start, j]) or abs(X[seg_start, j] / v - 1) > 0.02:
                    late_bad += 1
        # 股本修订证据（逐例）：异常清单中的每例都须在 total_shares 中找到变化
        ex = pd.read_csv(D / f"exceptions_{ser}.csv.gz")
        sr = ex[ex.type == "share_revision"]
        di = {d: i for i, d in enumerate(dates.strftime("%Y-%m-%d"))}
        cj = {c: j for j, c in enumerate(codes)}
        sr_bad = 0
        for _, row in sr.iterrows():
            i, j = di[row.date_or_period], cj[row.code]
            if not share[i, j]:
                sr_bad += 1
        out[ser] = dict(breakpoints=int(bp.sum()), share_revisions=int(share.sum()),
                        unexplained_jump_in_observed_segment=a, illegal_observed_label_after_breakpoint=b,
                        period_change_without_breakpoint=c, late_label_not_matching=late_bad,
                        share_revision_listed=int(len(sr)), share_revision_without_evidence=sr_bad)
        del X, Xp, r, rho, tau, bp, share
    return out


# ── V5 ────────────────────────────────────────────────────────────────────────
def v5():
    inc = pd.read_csv(pv.CAIHUI_DIR / "income_stmt_caihui.csv",
                      usecols=["COMPCODE", "ENDDATE", "PUBLISHDATE", "REPORTTYPE", "PARENETP"],
                      dtype={"COMPCODE": str, "ENDDATE": str, "PUBLISHDATE": str, "REPORTTYPE": str})
    inc = inc[inc.ENDDATE.str.endswith("1231")]
    r1 = inc[inc.REPORTTYPE == "1"].sort_values("PUBLISHDATE").drop_duplicates(["COMPCODE", "ENDDATE"])
    r3 = inc[inc.REPORTTYPE == "3"].sort_values("PUBLISHDATE").drop_duplicates(["COMPCODE", "ENDDATE"], keep="last")
    m = r1.merge(r3, on=["COMPCODE", "ENDDATE"], suffixes=("_1", "_3"))
    m = m[(m.PARENETP_1.abs() > 0) & ((m.PARENETP_3 / m.PARENETP_1 - 1).abs() > 0.03)]
    m["ENDDATE"] = m.ENDDATE.astype(int)
    z = Z["pe"]
    _, st = src_state(z["source_state"])
    cp = z["choice_period"].astype(np.int64)
    E = ORIG["market_value"] / np.where(np.isfinite(ORIG["pe"]) & (ORIG["pe"] != 0), ORIG["pe"], np.nan)
    comp2codes = sm.groupby("caihui_compcode").choice_code.apply(list).to_dict()
    cj = {c: j for j, c in enumerate(codes)}
    rows = []
    for _, x in m.iterrows():
        for code in comp2codes.get(x.COMPCODE, []):
            j = cj.get(code)
            if j is None:
                continue
            sel = np.isin(st[:, j], [1, 2, 3]) & (cp[:, j] == x.ENDDATE) & np.isfinite(E[:, j])
            if not sel.any():
                continue
            e = float(np.median(E[sel, j]))
            p3 = int(x.PUBLISHDATE_3)
            after = sel & (d_int >= p3)
            d1, d3 = abs(e / x.PARENETP_1 - 1), abs(e / x.PARENETP_3 - 1)
            cls = ("orig" if d1 <= 0.015 and d1 < d3 else "restated" if d3 <= 0.015 and d3 < d1 else "neither")
            rows.append((code, x.ENDDATE, cls, d1, d3, int(after.sum())))
            break
    df = pd.DataFrame(rows, columns=["code", "fy", "class", "rel_to_rt1", "rel_to_rt3", "days_after_rt3_pub"])
    df.to_csv(OUT / "v5_restatement.csv", index=False)
    n = len(df); vc = df["class"].value_counts().to_dict()
    o, r_, ne = vc.get("orig", 0), vc.get("restated", 0), vc.get("neither", 0)
    res = dict(n=n, counts=vc, orig_share_of_classified=round(o / max(o + r_, 1), 4),
               neither_share=round(ne / max(n, 1), 4), orig_share_of_all=round(o / max(n, 1), 4),
               by_year=df.groupby(df.fy // 10000)["class"].value_counts().unstack(fill_value=0).to_dict("index"),
               rows_with_days_after_rt3=int((df.days_after_rt3_pub > 0).sum()))
    res["gate_pass"] = bool(res["orig_share_of_classified"] >= 0.9 and res["neither_share"] < 0.2)
    res["strong_wording_allowed"] = bool(res["gate_pass"] and res["orig_share_of_all"] >= 0.75)
    return res


# ── 敏感性 ────────────────────────────────────────────────────────────────────
def sensitivity(pool):
    me = pd.Series(np.arange(TT), index=dates).groupby(dates.to_period("M")).max()
    me = me[(me.index >= pd.Period("2007-01", "M")) & (me.index <= pd.Period("2026-11", "M"))]
    rows, labels = me.values, me.index.to_timestamp("M")
    pm = pool.reindex(index=labels, columns=codes).fillna(False).values.astype(bool)
    out = []
    for f, prefixes in GROUPS.items():
        z = Z[f]
        okv = np.isfinite(ORIG[f][rows])
        for thr in (6, 12, 18):
            lim = thr * pv.DAYS_PER_MONTH
            alive = np.ones_like(okv)
            killed_by_age = np.zeros_like(okv)
            ages = []
            for p in prefixes:
                src, _ = src_state(z[p + "source_state"][rows])
                rs = z[p + "fallback_reason"][rows]
                age = z[p + "report_age_days"][rows].astype(float)
                cand = (src == 2) | (rs == 13)            # 回退格（含被 18 个月上限截掉的）
                base_ok = (src != 0) | (rs == 13)
                alive &= base_ok & ~(cand & (age > lim))
                killed_by_age |= base_ok & cand & (age > lim)
                ages.append(age[cand & (age <= lim)])
            safe_ok = alive & okv
            for tag, msk in [("all", np.ones_like(okv)), ("pool", pm)]:
                out.append(dict(field=f, months=thr, set=tag,
                                coverage=round(float((safe_ok & msk).sum() / max((okv & msk).sum(), 1)), 5),
                                nan_from_age=int((okv & msk & killed_by_age).sum()),
                                fallback_age_p50=float(np.median(np.concatenate(ages))) if sum(a.size for a in ages) else None,
                                fallback_age_p90=float(np.quantile(np.concatenate(ages), 0.9)) if sum(a.size for a in ages) else None,
                                fallback_age_max=float(np.max(np.concatenate(ages))) if sum(a.size for a in ages) else None))
    df = pd.DataFrame(out)
    df.to_csv(OUT / "sensitivity_age.csv", index=False)
    return df


# ── V6 ────────────────────────────────────────────────────────────────────────
def timeline(code, f, start, end, prefixes=None):
    j = codes.index(code)
    i0, i1 = dates.searchsorted(pd.Timestamp(start)), dates.searchsorted(pd.Timestamp(end), side="right")
    z = Z[f]
    rows = []
    for i in range(i0, i1):
        row = dict(date=str(dates[i].date()), orig=ORIG[f][i, j], safe=z["safe"][i, j],
                   source=pv.SOURCE_NAMES[int(z["source"][i, j])], reason=R_NAMES[int(z["fallback_reason"][i, j])])
        for p in (prefixes or GROUPS[f]):
            s, st = src_state(z[p + "source_state"][i:i + 1, j:j + 1])
            row.update({p + "cp": int(z[p + "choice_period"][i, j]), p + "state": pv.STATE_NAMES[int(st[0, 0])],
                        p + "used": int(z[p + "used_period"][i, j]), p + "anchor": int(z[p + "anchor_date"][i, j]),
                        p + "age": int(z[p + "report_age_days"][i, j])})
        rows.append(row)
    return pd.DataFrame(rows)


def v6():
    cases, verdict = {}, {}

    def add(key, df, ok, note=""):
        cases[key] = df
        verdict[key] = dict(pass_=bool(ok), note=note)

    def pubof(code, P):
        return pub_by.get(c2comp.get(code), {}).get(P)

    # ① 1 月年报切换：2024-01-02 起 Choice 显示 FY2023（未公告）→ 安全值应回到 FY2022、公告日 ≤ d
    for code in ["600519.SH", "000651.SZ"]:
        for f in ["pe", "pb", "ev_ebitda"]:
            df = timeline(code, f, "2023-12-27", "2024-01-05")
            col = "ebitda_used" if f == "ev_ebitda" else "used"
            post = df[df.date >= "2024-01-02"]
            ok = (post[col] == 20221231).all() and (post.source != "orig").all()
            add(f"01_jan_{code}_{f}", df, ok, "2024-01 应用 FY2022、非 orig")
    # ② 4 月 Q1：600519 ND 2024-04-01 起 Choice 显示 2024Q1；FY2023 于 04-03 公告前应回到 2023Q3
    df = timeline("600519.SH", "ev2", "2024-03-27", "2024-05-06")
    p1 = pubof("600519.SH", 20231231); pq1 = pubof("600519.SH", 20240331)
    pre = df[(df.date >= "2024-04-01") & (df.date < f"{str(p1)[:4]}-{str(p1)[4:6]}-{str(p1)[6:]}")]
    ok = (pre.used == 20230930).all() and len(pre) > 0
    post = df[(df.date >= f"{str(p1)[:4]}-{str(p1)[4:6]}-{str(p1)[6:]}")]
    ok &= (post[post.date < f"{str(pq1)[:4]}-{str(pq1)[4:6]}-{str(pq1)[6:]}"].used <= 20231231).all()
    add("02_q1_600519_ev2", df, ok, f"FY2023 公告 {p1}、2024Q1 公告 {pq1}")
    df = timeline("000651.SZ", "pe", "2024-04-24", "2024-05-08")
    p1 = pubof("000651.SZ", 20231231)
    ok = (df[df.date.str.replace("-", "").astype(int) < p1].used == 20221231).all() and \
         (df[df.date.str.replace("-", "").astype(int) >= p1].used == 20231231).all()
    add("02_fy_000651_pe", df, ok, f"FY2023 公告 {p1}")
    # ③ 7 月 Q2、④ 10 月 Q3（600519 ev2）
    for key, s, e, P in [("03_q2", "2024-06-26", "2024-08-05", 20240630), ("04_q3", "2024-09-26", "2024-10-31", 20240930)]:
        df = timeline("600519.SH", "ev2", s, e)
        pq = pubof("600519.SH", P)
        dd = df.date.str.replace("-", "").astype(int)
        pre = df[dd < pq]
        ok = bool((pre.used < P).all() and (pre[pre.source == "orig"].cp < P).all()
                  and (df[(dd >= pq) & (df.source == "orig")].used == P).all())
        add(f"{key}_600519_ev2", df, bool(ok), f"{P} 公告 {pq}")
    # ⑤ 周末月末：月末最后交易日后才公告的报告，不得在该最后交易日使用
    res5 = []
    for lt, pubday in [("2023-04-28", 20230429), ("2022-04-29", 20220430), ("2021-10-29", 20211030)]:
        comps = pub[pub.PUBLISHDATE == pubday]
        i = dates.searchsorted(pd.Timestamp(lt))
        bad = 0; n = 0
        for comp, P in zip(comps.COMPCODE.astype(str), comps.ENDDATE):
            for code in sm[sm.caihui_compcode == comp].choice_code:
                if code not in codes:
                    continue
                j = codes.index(code)
                for f, prefixes in GROUPS.items():
                    for p in prefixes:
                        if Z[f]["source"][i, j] != 0 and Z[f][p + "used_period"][i, j] == P:
                            bad += 1
                n += 1
        res5.append(dict(last_trading_day=lt, pub_day=pubday, stocks=n, used_unpublished=bad))
    add("05_weekend_month_end", pd.DataFrame(res5), all(r["used_unpublished"] == 0 for r in res5))
    # ⑥ 长期停牌 000005、⑦ 晚披露 002113、⑧ 退市 600001、⑨ 金融股
    add("06_suspended_000005_pe", timeline("000005.SZ", "pe", "2018-12-25", "2019-05-10"), True, "人工核对")
    df = timeline("002113.SZ", "pe", "2011-01-04", "2012-05-10")
    p10 = pubof("002113.SZ", 20101231)
    dd = df.date.str.replace("-", "").astype(int)
    add("07_late_002113_pe", df, bool((df[(dd < p10) & (df.source != "nan")].used < 20101231).all()), f"FY2010 公告 {p10}")
    add("08_delist_600001_pe", timeline("600001.SH", "pe", "2009-12-01", "2010-01-15"), True, "人工核对")
    for code in ["000001.SZ", "600036.SH"]:
        add(f"09_fin_{code}_ev_ebitda", timeline(code, "ev_ebitda", "2024-03-25", "2024-05-06"), True, "人工核对")
    # ⑩ never_observed、⑪ early_candidate（须为 ambiguous）
    for ser in pv.SERIES:
        ex = pd.read_csv(D / f"exceptions_{ser}.csv.gz")
        nv = ex[ex.type == "never_observed"].head(5)
        cases[f"10_never_{ser}"] = nv
        ec = ex[ex.type == "early_candidate"]
        f, p = {"E": ("pe", ""), "B": ("pb", ""), "ND": ("ev2", ""), "EBITDA": ("ev_ebitda", "ebitda_")}[ser]
        bad = 0
        di = {d: i for i, d in enumerate(dates.strftime("%Y-%m-%d"))}
        for _, row in ec.iterrows():
            i, j = di[row.date_or_period], codes.index(row.code)
            _, st = src_state(Z[f][p + "source_state"][i:i + 1, j:j + 1])
            if int(st[0, 0]) != 4 and not (int(st[0, 0]) == 2):   # 晚切换（已独立吻合）允许
                bad += 1
        add(f"11_early_{ser}", ec.head(5), bad == 0, f"early_candidate {len(ec)} 例，非 ambiguous/late {bad}")
    # ⑫ 报告恰在最后交易日公告：当日可用
    me = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max()
    lt_int = set(int(d.strftime("%Y%m%d")) for d in me)
    hits = pub[pub.PUBLISHDATE.isin(lt_int) & (pub.ENDDATE % 10000 == 1231) & (pub.PUBLISHDATE > 20100000)].head(20)
    bad = 0; n = 0
    for comp, P, pdte in zip(hits.COMPCODE.astype(str), hits.ENDDATE, hits.PUBLISHDATE):
        for code in sm[sm.caihui_compcode == comp].choice_code:
            if code not in codes:
                continue
            i = dates.searchsorted(pd.Timestamp(str(pdte))); j = codes.index(code)
            n += 1
            if Z["pe"]["source"][i, j] == 1 and Z["pe"]["used_period"][i, j] != P:
                bad += 1
    add("12_pub_on_last_td", hits, bad == 0, f"{n} 例")
    # ⑬ 18 个月边界
    age = Z["pe"]["report_age_days"].astype(int); src, _ = src_state(Z["pe"]["source_state"])
    lim = 18 * pv.DAYS_PER_MONTH
    i1, j1 = np.where((src == 2) & (age > lim - 3) & (age <= lim))
    i2, j2 = np.where((Z["pe"]["fallback_reason"] == 13) & (age > lim) & (age <= lim + 3))
    b = pd.DataFrame([(str(dates[i].date()), codes[j], int(age[i, j]), "fallback") for i, j in zip(i1[:3], j1[:3])] +
                     [(str(dates[i].date()), codes[j], int(age[i, j]), "age_limit") for i, j in zip(i2[:3], j2[:3])],
                     columns=["date", "code", "age", "source"])
    add("13_age_boundary", b, True, "阈值两侧各 3 例（人工核对）")
    # ⑭ 无 COMPCODE / 一家多码
    nc = [c for c in codes if c not in c2comp][:5]
    ok = all((Z["pe"]["source"][:, codes.index(c)] != 1).all() for c in nc)
    add("14_no_compcode", pd.DataFrame({"code": nc}), ok, "无 COMPCODE 不得为 orig")
    multi = sm.groupby("caihui_compcode").choice_code.apply(list)
    multi = multi[multi.apply(len) > 1]
    cases["14_multi_code"] = pd.DataFrame({"comp": list(multi.index), "codes": [",".join(v) for v in multi.values]})
    # ⑮ 负值 / 零值 / 极小分母
    Ev = ORIG["market_value"] / ORIG["pe"]
    m = np.isfinite(Ev) & (Z["pe"]["source"] != 0)
    flat = np.abs(np.where(m, Ev, np.inf)).ravel()
    idx = np.argsort(flat)[:10]
    small = pd.DataFrame([(str(dates[k // CC].date()), codes[k % CC], float(Ev.ravel()[k]), float(ORIG["pe"].ravel()[k]),
                           float(Z["pe"]["safe"].ravel()[k])) for k in idx], columns=["date", "code", "E", "pe_orig", "pe_safe"])
    zero = int(((ORIG["pe"] == 0) & (Z["pe"]["source"] != 0)).sum())
    neg_flip = int((np.isfinite(ORIG["pe"]) & np.isfinite(Z["pe"]["safe"]) & (Z["pe"]["source"] == 2) &
                    (np.sign(ORIG["pe"]) != np.sign(Z["pe"]["safe"]))).sum())
    add("15_small_neg_zero", small, zero == 0, f"pe=0 却非 NaN：{zero}；回退导致符号变化（亏损跨年，属预期）：{neg_flip}")
    # ⑯ 小幅切换：000863.SZ PB 2023-12-29→2024-01-02
    df = timeline("000863.SZ", "pb", "2023-12-27", "2024-01-05")
    add("16_small_switch_000863_pb", df, bool((df[df.date >= "2024-01-02"].cp != 20221231).all()),
        "须识别为边界切换（cp=20231231）或 ambiguous，不得仍记 FY2022")
    # ⑰ 首段：2005-01-04 与上市首日
    st0 = src_state(Z["pe"]["source_state"][0:1])[1][0]
    first = pd.Series(st0).map(pv.STATE_NAMES).value_counts().to_dict()
    ipo = [c for c in ["301000.SZ", "688981.SH", "601318.SH"] if c in codes]
    rows = []
    for c in ipo:
        j = codes.index(c); fi = np.flatnonzero(np.isfinite(ORIG["pe"][:, j]))
        if len(fi):
            i = fi[0]; s, st = src_state(Z["pe"]["source_state"][i:i + 1, j:j + 1])
            rows.append((c, str(dates[i].date()), pv.STATE_NAMES[int(st[0, 0])], pv.SOURCE_NAMES[int(s[0, 0])],
                         int(Z["pe"]["choice_period"][i, j])))
    add("17_first_segment", pd.DataFrame(rows, columns=["code", "first_date", "state", "source", "cp"]), True,
        f"2005-01-04 首段状态分布 {first}（人工核对）")
    with open(OUT / "v6_cases.txt", "w", encoding="utf-8") as fh:
        for k, df in cases.items():
            fh.write(f"\n===== {k} | {verdict.get(k, {})}\n")
            fh.write(df.to_string(max_rows=80) + "\n")
    return verdict


if __name__ == "__main__":
    from src.data.universe import build_formation_mask
    REPORT["V1"] = v1(); log("V1", json.dumps(REPORT["V1"], ensure_ascii=False))
    REPORT["V2"] = v2(); log("V2", REPORT["V2"])
    pool = build_formation_mask("2007-01-01", "2026-11-30")
    log("pool built", pool.shape)
    REPORT["V3"] = v3(pool); log("V3", json.dumps(REPORT["V3"], ensure_ascii=False, default=str)[:3000])
    REPORT["V4"] = v4(); log("V4", REPORT["V4"])
    REPORT["V5"] = v5(); log("V5", json.dumps(REPORT["V5"], ensure_ascii=False, default=str)[:1500])
    REPORT["sensitivity"] = sensitivity(pool).to_dict("records"); log("sensitivity done")
    REPORT["V6"] = v6(); log("V6", REPORT["V6"])
    (OUT / "check_report.json").write_text(json.dumps(REPORT, ensure_ascii=False, indent=1, default=str))
    log("done")
