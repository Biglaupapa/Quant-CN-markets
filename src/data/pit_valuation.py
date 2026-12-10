# -*- coding: utf-8 -*-
"""
data/pit_valuation.py —— Choice 年报 / 资产负债表类估值的「按公告日生效」安全版（S1-R01）
==========================================================================================

问题（核对表 `docs/【核对】阶段1-数据层.md` S1-Q02 / Q03 = S1-R01）
---------------------------------------------------------------------
Choice `PE`（静态）、`PB`、`EVTOEBITDA` 的财务量在每年 12-31（非交易日则次年首个交易日）就切换到
当年年报，`EV2` 的净债务在每个季末（同上）就切换到当季资产负债表——比真实公告早 0–4 个月。

做法（方案 B 第五版，核对表第四节；只修生效日期，保留 Choice 来源与数值口径）
-----------------------------------------------------------------------------
四条「隐含财务量」序列，各自独立处理：

    E      = MV / PE            年报
    B      = MV / PB            年报
    ND     = EV2 − MV           季报（资产负债表）
    EBITDA = EV2 / EVTOEBITDA   年报

1. 状态识别：逐股在日度序列上找断点（固定容差 = 存储精度误差界，不用全样本分布），按
   边界切换 / 有股本证据的修订 / 与财汇已公告值吻合的晚切换 / 其余一律 ambiguous 贴标签；
   首段只有与财汇同期已公告值吻合才认定期别。
2. 合法期：财汇三张报表 RT=1 三表最早公告日（剔除 PUBLISHDATE ≤ ENDDATE，不兜底）；
   交易日 d 的合法期 = 已公告期中 ENDDATE 最大者。
3. 取值：Choice 实际显示的期已观察到且已公告 → 原值（逐位复制）；否则回退到「已观察且已公告」
   的最新一期，取该期状态段内不晚于 d 的最后一个已观察值（anchor_date ≤ d）；找不到 → NaN。
   回退值的报告年龄超过 `max_report_age_months`（默认 18，S1-R01-a，用户待定）→ NaN。
4. 重组：pe = MV/E，pb = MV/B，ev2 = MV + ND，ev_ebitda = (MV + ND)/EBITDA；
   ev_ebitda 仅当 ND 与 EBITDA 两部分都是原值时才是原值。

输出（`output/pit_valuation/`，不跟踪）：安全宽表 CSV、全量审计矩阵 npz、异常明细 CSV、summary.json。
因子侧通过 `load_safe(name, start, end)` 读取；输入文件或本文件变化时自动重建。

⚠️ 只修复「报告期提前生效」。Choice 历史财务量是否为事后重述版本未解决（核对表 4.8 / V5）。
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config.settings import DATABASE_DIR, PROJECT_ROOT

# ── 路径与常数 ────────────────────────────────────────────────────────────────

OUT_DIR = PROJECT_ROOT / "output" / "pit_valuation"
CAIHUI_DIR = Path("/Users/louis/MyProjects/Database/data/vendor/caihui")
MAP_PATH = Path("/Users/louis/MyProjects/Database/data/mappings/security_map.csv")
STATEMENTS = ["income_stmt_caihui.csv", "cashflow_stmt_caihui.csv", "balance_sheet_caihui.csv"]

CHOICE_FILES = {          # loader 名 → data/stock/A/ 文件
    "market_value": "market_value.csv",
    "pe": "pe.csv",
    "pb": "pb.csv",
    "ev2": "ev2.csv",
    "ev_ebitda": "ev_ebitda.csv",
    "total_shares": "total_shares.csv",
}

DEFAULT_MAX_REPORT_AGE_MONTHS = 18      # S1-R01-a：显式参数，最终值由用户定（核对表 4.5）
DAYS_PER_MONTH = 30.44
TAU_MIN = 1e-6                          # 容差下限
MATCH_TOL = 0.02                        # 晚切换 / 首段与财汇已公告值的吻合容差
SHARE_TOL = 1e-4                        # 股本修订证据：|X 相对变化 − 股本相对变化| ≤ 1e-4
EARLY_DAYS = 30                         # early_candidate 诊断：断点距下一期末 ≤ 30 天

# 序列定义（floor 为零附近分母下限，单位：元；按序列预先固定，核对表 4.2 §2.1）
SERIES = {
    "E":      dict(freq="A", floor=1e6, kind="ratio", num="market_value", ratio="pe", caihui="PARENETP"),
    "B":      dict(freq="A", floor=1e6, kind="ratio", num="market_value", ratio="pb", caihui="PARESHARRIGH"),
    "ND":     dict(freq="Q", floor=1e7, kind="nd", caihui="ND"),
    "EBITDA": dict(freq="A", floor=1e6, kind="ratio", num="ev2", ratio="ev_ebitda", caihui=None),
}

# 编码
ST_NONE, ST_ON_TIME, ST_LATE, ST_INITIAL, ST_AMBIGUOUS = 0, 1, 2, 3, 4
STATE_NAMES = {0: "none", 1: "observed_on_time", 2: "observed_late", 3: "observed_initial", 4: "ambiguous"}
SRC_NAN, SRC_ORIG, SRC_FALLBACK = 0, 1, 2
SOURCE_NAMES = {0: "nan", 1: "orig", 2: "fallback"}
REASONS = {
    0: "orig",
    1: "period_unpublished", 2: "ambiguous_state", 3: "legal_period_not_observed", 4: "raw_missing",
    10: "no_compcode", 11: "no_published_report", 12: "no_observed_published_period",
    13: "age_limit", 14: "ratio_invalid", 15: "no_data_yet", 16: "mv_missing",
}

FIELDS = {          # 安全字段 → 用到的序列
    "pe": ["E"], "pb": ["B"], "ev2": ["ND"], "ev_ebitda": ["ND", "EBITDA"],
}


# ── 输入读取 ──────────────────────────────────────────────────────────────────

def _read_choice(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATABASE_DIR / CHOICE_FILES[name], index_col=0, low_memory=False)
    df.index = pd.to_datetime(df.index, format="mixed")
    df = df.sort_index()
    return df.apply(pd.to_numeric, errors="coerce")


def _max_decimals(path: Path) -> int:
    """文件中数值的最大小数位数（存储格式常数，用于容差的精度误差界）。"""
    m = 0
    pat = re.compile(rb"\.(\d+)")
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 26), b""):
            for s in pat.findall(chunk):
                if len(s) > m:
                    m = len(s)
    return m


def report_pubdates() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    财汇报告公告日表与比对值表（按 COMPCODE × ENDDATE）。

    公告日 = 三张报表 RT=1 PUBLISHDATE 的最早值（同 Database vendor_pit.report_publish_dates），
    剔除 PUBLISHDATE ≤ ENDDATE 的占位行，不用法定截止日兜底。
    比对值取 RT=1：PARENETP（利润表）、PARESHARRIGH、ND = 短借 + 长借 − 货币资金（资产负债表）。
    """
    parts = []
    for f in STATEMENTS:
        x = pd.read_csv(CAIHUI_DIR / f, usecols=["COMPCODE", "ENDDATE", "PUBLISHDATE", "REPORTTYPE"], dtype=str)
        x = x[(x.REPORTTYPE == "1")].dropna(subset=["PUBLISHDATE"])
        parts.append(x[x.PUBLISHDATE > x.ENDDATE])
    pub = (pd.concat(parts).groupby(["COMPCODE", "ENDDATE"]).PUBLISHDATE.min().reset_index())
    pub["ENDDATE"] = pub.ENDDATE.astype(int)
    pub["PUBLISHDATE"] = pub.PUBLISHDATE.astype(int)

    inc = pd.read_csv(CAIHUI_DIR / "income_stmt_caihui.csv",
                      usecols=["COMPCODE", "ENDDATE", "PUBLISHDATE", "REPORTTYPE", "PARENETP"],
                      dtype={"COMPCODE": str, "ENDDATE": str, "PUBLISHDATE": str, "REPORTTYPE": str})
    bal = pd.read_csv(CAIHUI_DIR / "balance_sheet_caihui.csv",
                      usecols=["COMPCODE", "ENDDATE", "PUBLISHDATE", "REPORTTYPE",
                               "PARESHARRIGH", "SHORTTERMBORR", "LONGBORR", "CURFDS"],
                      dtype={"COMPCODE": str, "ENDDATE": str, "PUBLISHDATE": str, "REPORTTYPE": str})

    def _rt1(df):
        df = df[df.REPORTTYPE == "1"].sort_values("PUBLISHDATE")
        return df.drop_duplicates(["COMPCODE", "ENDDATE"], keep="first")

    inc, bal = _rt1(inc), _rt1(bal)
    bal = bal.assign(ND=bal.SHORTTERMBORR.fillna(0) + bal.LONGBORR.fillna(0) - bal.CURFDS)
    vals = (inc[["COMPCODE", "ENDDATE", "PARENETP"]]
            .merge(bal[["COMPCODE", "ENDDATE", "PARESHARRIGH", "ND"]], on=["COMPCODE", "ENDDATE"], how="outer"))
    vals["ENDDATE"] = vals.ENDDATE.astype(int)
    return pub, vals


def _code_to_comp() -> dict:
    m = pd.read_csv(MAP_PATH, dtype=str).dropna(subset=["caihui_compcode"])
    return dict(zip(m.choice_code, m.caihui_compcode))


# ── 日历 ──────────────────────────────────────────────────────────────────────

def _period_ends(freq: str, dates: pd.DatetimeIndex) -> np.ndarray:
    lo, hi = dates[0].year - 1, dates[-1].year + 1
    rule = "QE-DEC" if freq == "Q" else "YE-DEC"
    return pd.date_range(f"{lo}-01-01", f"{hi}-12-31", freq=rule)


def _calendar(freq: str, dates: pd.DatetimeIndex):
    """每个交易日的日历期 P_cal(d) = 不晚于 d 的最近期末（YYYYMMDD int）、窗口起点标记、下一期末。"""
    ends = _period_ends(freq, dates)
    k = np.searchsorted(ends.values, dates.values, side="right") - 1
    pcal = np.array([int(e.strftime("%Y%m%d")) for e in ends])[k]
    ws = np.r_[True, k[1:] != k[:-1]]
    nxt = ends.values[k + 1]
    return pcal.astype(np.int64), ws, nxt


# ── 状态识别与取值（单条序列） ───────────────────────────────────────────────

def _prev_valid(valid: np.ndarray) -> np.ndarray:
    """每格「前一个有效行」的行号（无则 −1）。"""
    T, C = valid.shape
    ar = np.arange(T)[:, None]
    last = np.maximum.accumulate(np.where(valid, ar, -1), axis=0)
    return np.vstack([np.full((1, C), -1), last[:-1]])


def _series_inputs(name: str, ch: dict, dec: dict):
    """序列 X、有效标记、显式无效标记、断点、股本证据。"""
    spec = SERIES[name]
    mv = ch["market_value"].values
    if spec["kind"] == "ratio":
        num = ch[spec["num"]].values
        rat = ch[spec["ratio"]].values
        present = ~np.isnan(rat)
        invalid_present = present & ((rat == 0) | ~np.isfinite(rat))
        good = np.isfinite(rat) & (rat != 0) & np.isfinite(num) & (num != 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            X = np.where(good, num / np.where(good, rat, 1.0), np.nan)
    else:  # ND = EV2 − MV
        ev = ch["ev2"].values
        invalid_present = ~np.isnan(ev) & ~np.isfinite(ev)
        good = np.isfinite(ev) & np.isfinite(mv)
        X = np.where(good, ev - mv, np.nan)
    valid = np.isfinite(X)
    prev = _prev_valid(valid)
    T, C = X.shape
    cols = np.broadcast_to(np.arange(C)[None, :], (T, C))
    pv = np.where(prev >= 0, prev, 0)
    Xp = X[pv, cols]
    ok = valid & (prev >= 0)
    den = np.maximum(np.maximum(np.abs(X), np.abs(Xp)), spec["floor"])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.abs(X - Xp) / den
        if spec["kind"] == "ratio":
            k = dec[spec["ratio"]]
            numdec = dec[spec["num"]]
            rho = (0.5 * 10.0 ** -k * (1 / np.abs(rat) + 1 / np.abs(rat[pv, cols]))
                   + 0.5 * 10.0 ** -min(numdec, 2) * (1 / np.abs(num) + 1 / np.abs(num[pv, cols])))
        else:
            rho = 2 * (0.5e-2 + 0.5e-2) / den
        tau = np.maximum(TAU_MIN, 2 * rho)
        bp = ok & (r > tau)
        ts = ch["total_shares"].values
        tsp = ts[pv, cols]
        sh_chg = np.isfinite(ts) & np.isfinite(tsp) & (tsp != 0) & (np.abs(ts / tsp - 1) > 1e-12)
        x_chg = np.where(Xp != 0, X / Xp - 1, np.nan)
        share_ev = bp & sh_chg & (np.abs(x_chg - (ts / tsp - 1)) <= SHARE_TOL)
    return X, valid, invalid_present, bp, share_ev, r, tau


def _match(x: float, v: Optional[float]) -> bool:
    if v is None or not np.isfinite(v) or v == 0 or not np.isfinite(x):
        return False
    return abs(x / v - 1) <= MATCH_TOL


def _process_series(name: str, ch: dict, dec: dict, dates: pd.DatetimeIndex, codes: list,
                    code2comp: dict, pub: pd.DataFrame, vals: pd.DataFrame,
                    max_age_months: float, diag: dict) -> dict:
    spec = SERIES[name]
    T, C = len(dates), len(codes)
    X, valid, invalid_present, bp, share_ev, r, tau = _series_inputs(name, ch, dec)
    pcal, ws, nxt = _calendar(spec["freq"], dates)
    _ends = _period_ends(spec["freq"], dates)
    ends_int = np.array([int(e.strftime("%Y%m%d")) for e in _ends], np.int64)
    ends_d64 = _ends.values.astype("datetime64[D]")
    dates64 = dates.values.astype("datetime64[D]")
    age_limit_days = max_age_months * DAYS_PER_MONTH if max_age_months is not None else np.inf

    # 公告日 → 交易日索引（PUB ≤ d ⇔ d_idx ≥ pubidx）
    p_ = pub if spec["freq"] == "Q" else pub[pub.ENDDATE % 10000 == 1231]
    p_ = p_.assign(pubidx=np.searchsorted(dates.values, pd.to_datetime(p_.PUBLISHDATE.astype(str),
                                                                       format="%Y%m%d").values, side="left"))
    pub_by_comp = {c: dict(zip(g.ENDDATE.values, g.pubidx.values)) for c, g in p_.groupby("COMPCODE")}
    cfield = spec["caihui"]
    val_by_comp = {}
    if cfield is not None:
        v_ = vals[["COMPCODE", "ENDDATE", cfield]].dropna()
        val_by_comp = {c: dict(zip(g.ENDDATE.values, g[cfield].values)) for c, g in v_.groupby("COMPCODE")}

    out_cp = np.zeros((T, C), np.uint32)
    out_st = np.zeros((T, C), np.int8)
    out_src = np.zeros((T, C), np.int8)
    out_used = np.zeros((T, C), np.uint32)
    out_anchor = np.full((T, C), -1, np.int32)
    out_age = np.full((T, C), -1, np.int16)
    out_rsn = np.full((T, C), 15, np.int8)
    out_x = np.full((T, C), np.nan)

    d_idx = np.arange(T)
    ex_amb, ex_never, ex_early, ex_share = [], [], [], []
    cnt = dict(on_time=0, late=0, initial=0, ambiguous_seg=0, late_candidates=0, share_revision=0)

    for j, code in enumerate(codes):
        comp = code2comp.get(code)
        pubs = pub_by_comp.get(comp, {}) if comp is not None else {}
        cv = val_by_comp.get(comp, {}) if comp is not None else {}
        vj = valid[:, j]
        vidx = np.flatnonzero(vj)
        if comp is None:
            out_rsn[:, j] = 10
        if len(vidx) == 0:
            continue
        xj = X[:, j]
        f = vidx[0]

        # —— 段（start, P, kind, conf_idx）——
        starts, Ps, kinds, confs = [f], [], [], []
        P0 = int(pcal[f])
        if cfield is not None and P0 in pubs and _match(xj[f], cv.get(P0)):
            Ps.append(P0); kinds.append(ST_INITIAL); confs.append(int(pubs[P0])); cnt["initial"] += 1
        else:
            Ps.append(0); kinds.append(ST_AMBIGUOUS); confs.append(-1); cnt["ambiguous_seg"] += 1
            ex_amb.append((code, name, str(dates[f].date()), "initial_unconfirmed"))
        consumed = {P0}                 # 不再接受晚切换候选的窗口
        boundary = set()
        for b in np.flatnonzero(bp[:, j]):
            if b <= f:
                continue
            if share_ev[b, j]:
                ex_share.append((code, name, str(dates[b].date()), float(r[b, j])))
                cnt["share_revision"] += 1
                continue
            P = int(pcal[b])
            if ws[b]:
                starts.append(b); Ps.append(P); kinds.append(ST_ON_TIME); confs.append(-1)
                boundary.add(P); cnt["on_time"] += 1
                continue
            if (nxt[b] - dates.values[b]) <= np.timedelta64(EARLY_DAYS, "D"):
                ex_early.append((code, name, str(dates[b].date()), P))
            if cfield is not None and P not in boundary and P not in consumed:
                cnt["late_candidates"] += 1
                consumed.add(P)
                if P in pubs and _match(xj[b], cv.get(P)):
                    starts.append(b); Ps.append(P); kinds.append(ST_LATE); confs.append(int(pubs[P]))
                    cnt["late"] += 1
                    continue
            consumed.add(P)
            starts.append(b); Ps.append(0); kinds.append(ST_AMBIGUOUS); confs.append(-1)
            cnt["ambiguous_seg"] += 1
            ex_amb.append((code, name, str(dates[b].date()), "nonboundary_breakpoint"))

        starts = np.array(starts); Ps = np.array(Ps, np.int64)
        kinds = np.array(kinds, np.int8); confs = np.array(confs, np.int64)
        ends = np.r_[starts[1:], T]

        # 期级 never_observed：首个有效日之后、最后有效日之前的窗口中没有任何已观察段的期
        observed_P = set(Ps[kinds != ST_AMBIGUOUS].tolist())
        lastv = vidx[-1]
        for P in np.unique(pcal[f:lastv + 1]):
            if int(P) not in observed_P:
                ex_never.append((code, name, int(P)))

        # —— 逐日标签 ——
        dd = d_idx[f:]
        sid = np.searchsorted(starts, dd, side="right") - 1
        kd, Pd, cd = kinds[sid], Ps[sid], confs[sid]
        lab_ok = (kd == ST_ON_TIME) | (((kd == ST_LATE) | (kd == ST_INITIAL)) & (dd >= cd))
        cp = np.where(lab_ok, Pd, 0)
        st = np.where(lab_ok, kd, ST_AMBIGUOUS).astype(np.int8)
        BIG = T + 10
        pub_cp = np.full(len(dd), BIG, np.int64)
        if pubs:
            pk = np.array(sorted(pubs), np.int64)
            pv_ = np.array([pubs[k] for k in pk], np.int64)
            ii = np.minimum(np.searchsorted(pk, cp), len(pk) - 1)
            hit = (cp > 0) & (pk[ii] == cp)
            pub_cp[hit] = pv_[ii[hit]]
        orig = lab_ok & vj[f:] & (pub_cp <= dd)

        # 回退源：已观察段，可用起点 a_k = max(公告日, 段起点)；按可用起点扫描，取期最大（同期取较晚段）
        lastvalid = np.maximum.accumulate(np.where(vj, d_idx, -1))
        cand = [(max(int(pubs[int(P)]), int(s)), int(P), int(s), k)
                for k, (s, P, kd_) in enumerate(zip(starts, Ps, kinds))
                if kd_ != ST_AMBIGUOUS and int(P) in pubs]
        cand.sort()
        best_seg = np.full(len(dd), -1, np.int64)
        if cand:
            ev_t, ev_best, cur, curkey = [], [], -1, (-1, -1)
            for a, P, s, k in cand:
                if (P, s) > curkey:
                    curkey, cur = (P, s), k
                ev_t.append(a); ev_best.append(cur)
            ev_t = np.array(ev_t); ev_best = np.array(ev_best)
            pos = np.searchsorted(ev_t, dd, side="right") - 1
            best_seg = np.where(pos >= 0, ev_best[np.maximum(pos, 0)], -1)
        has_best = best_seg >= 0
        bs = np.maximum(best_seg, 0)
        anchor = lastvalid[np.minimum(dd, ends[bs] - 1)]
        used_fb = Ps[bs]

        # 合法期 P_legal(d)
        if pubs:
            pe_ = sorted((int(i), int(P)) for P, i in pubs.items())
            pt = np.array([a for a, _ in pe_]); pm = np.maximum.accumulate(np.array([P for _, P in pe_]))
            ppos = np.searchsorted(pt, dd, side="right") - 1
            plegal = np.where(ppos >= 0, pm[np.maximum(ppos, 0)], 0)
        else:
            plegal = np.zeros(len(dd), np.int64)

        src = np.where(orig, SRC_ORIG, np.where(has_best, SRC_FALLBACK, SRC_NAN)).astype(np.int8)
        used = np.where(orig, cp, np.where(has_best, used_fb, 0))
        anc = np.where(orig, dd, np.where(has_best, anchor, -1))
        ui = np.minimum(np.searchsorted(ends_int, used), len(ends_int) - 1)
        age = np.where(used > 0, (dates64[dd] - ends_d64[ui]).astype(np.int64), -1)

        rsn = np.zeros(len(dd), np.int8)
        fb = src == SRC_FALLBACK
        unpub = lab_ok & (pub_cp > dd)
        rsn[fb & ~lab_ok] = 2
        rsn[fb & lab_ok & ~vj[f:]] = 4
        rsn[fb & unpub] = 1
        rsn[fb & (used_fb < plegal)] = 3
        nan_ = src == SRC_NAN
        rsn[nan_ & (plegal == 0)] = 11
        rsn[nan_ & (plegal > 0)] = 12
        if comp is None:
            rsn[nan_] = 10
        # 年龄上限（只作用于回退格；保留 used / anchor / age 供敏感性分析）
        too_old = fb & (age > age_limit_days)
        src[too_old] = SRC_NAN
        rsn[too_old] = 13
        # Choice 显式无效比率（0 / ±inf）
        inv = invalid_present[f:, j]
        src[inv] = SRC_NAN
        rsn[inv] = 14

        xs = np.full(len(dd), np.nan)
        keep = src != SRC_NAN
        xs[keep] = xj[np.where(keep, anc, 0)][keep]
        if spec["kind"] == "ratio":           # 除数序列：anchor 值为 0 不可用
            zero = keep & (xs == 0)
            src[zero] = SRC_NAN; rsn[zero] = 14; xs[zero] = np.nan

        sl = slice(f, T)
        out_cp[sl, j] = cp; out_st[sl, j] = st; out_src[sl, j] = src
        out_used[sl, j] = used; out_anchor[sl, j] = anc
        out_age[sl, j] = np.clip(age, -1, 32767); out_rsn[sl, j] = rsn; out_x[sl, j] = xs
        out_rsn[:f, j] = 10 if comp is None else 15

    diag[name] = dict(counts=cnt, ambiguous=ex_amb, never=ex_never, early=ex_early, share=ex_share)
    del X, bp, share_ev, r, tau, invalid_present
    return dict(valid=valid, x_safe=out_x, choice_period=out_cp, choice_state=out_st, source=out_src,
                used_period=out_used, anchor_idx=out_anchor, report_age_days=out_age, reason=out_rsn)


# ── 构建与落盘 ────────────────────────────────────────────────────────────────

def _inputs_fingerprint(max_age_months) -> dict:
    files = [DATABASE_DIR / f for f in CHOICE_FILES.values()] + [CAIHUI_DIR / f for f in STATEMENTS] + [MAP_PATH]
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    return dict(inputs={str(p): p.stat().st_mtime for p in files}, code_hash=code_hash,
                max_report_age_months=max_age_months)


def _int_dates(idx_arr: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    di = np.array([int(d.strftime("%Y%m%d")) for d in dates], np.uint32)
    return np.where(idx_arr >= 0, di[np.maximum(idx_arr, 0)], 0).astype(np.uint32)


def build_safe(max_report_age_months: Optional[float] = DEFAULT_MAX_REPORT_AGE_MONTHS,
               out_dir: Path = OUT_DIR, write_csv: bool = True) -> dict:
    """生成 4 个安全宽表与审计矩阵，写入 out_dir。返回 summary。"""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ch = {k: _read_choice(k) for k in CHOICE_FILES}
    base = ch["market_value"]
    dates, codes = base.index, list(base.columns)
    for k in ch:
        ch[k] = ch[k].reindex(index=dates, columns=codes)
    dec = {k: _max_decimals(DATABASE_DIR / f) for k, f in CHOICE_FILES.items()}
    pub, vals = report_pubdates()
    code2comp = _code_to_comp()
    t_load = time.time() - t0

    diag, res = {}, {}
    for s in SERIES:
        res[s] = _process_series(s, ch, dec, dates, codes, code2comp, pub, vals, max_report_age_months, diag)

    mv = ch["market_value"].values
    orig_vals = {"pe": ch["pe"].values, "pb": ch["pb"].values, "ev2": ch["ev2"].values,
                 "ev_ebitda": ch["ev_ebitda"].values}
    safe, fsrc, frsn = {}, {}, {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for fld, ser in [("pe", "E"), ("pb", "B")]:
            R = res[ser]
            src, rsn = R["source"].copy(), R["reason"].copy()
            v = np.where(src == SRC_ORIG, orig_vals[fld], mv / R["x_safe"])
            miss = (src == SRC_FALLBACK) & ~np.isfinite(mv)
            src[miss] = SRC_NAN; rsn[miss] = 16
            safe[fld] = np.where(src == SRC_NAN, np.nan, v); fsrc[fld] = src; frsn[fld] = rsn
        N, Eb = res["ND"], res["EBITDA"]
        src, rsn = N["source"].copy(), N["reason"].copy()
        v = np.where(src == SRC_ORIG, orig_vals["ev2"], mv + N["x_safe"])
        miss = (src == SRC_FALLBACK) & ~np.isfinite(mv)
        src[miss] = SRC_NAN; rsn[miss] = 16
        safe["ev2"] = np.where(src == SRC_NAN, np.nan, v); fsrc["ev2"] = src; frsn["ev2"] = rsn
        both_orig = (N["source"] == SRC_ORIG) & (Eb["source"] == SRC_ORIG)
        both_ok = (N["source"] != SRC_NAN) & (Eb["source"] != SRC_NAN)
        src = np.where(both_orig, SRC_ORIG, np.where(both_ok, SRC_FALLBACK, SRC_NAN)).astype(np.int8)
        # 合并原因：任一部分为 NaN → 取为 NaN 的那部分；否则取第一个非 orig 部分
        rsn = np.where(N["source"] == SRC_NAN, N["reason"],
                       np.where(Eb["source"] == SRC_NAN, Eb["reason"],
                                np.where(N["source"] != SRC_ORIG, N["reason"], Eb["reason"]))).astype(np.int8)
        v = np.where(both_orig, orig_vals["ev_ebitda"], (mv + N["x_safe"]) / Eb["x_safe"])
        miss = (src == SRC_FALLBACK) & ~np.isfinite(mv)
        src[miss] = SRC_NAN; rsn[miss] = 16
        safe["ev_ebitda"] = np.where(src == SRC_NAN, np.nan, v); fsrc["ev_ebitda"] = src; frsn["ev_ebitda"] = rsn

    # —— 落盘 ——
    di = np.array([int(d.strftime("%Y%m%d")) for d in dates], np.uint32)
    codes_arr = np.array(codes)

    def _group(R, prefix=""):
        return {f"{prefix}choice_period": R["choice_period"],
                f"{prefix}used_period": R["used_period"],
                f"{prefix}source_state": ((R["source"].astype(np.int16) << 4) | R["choice_state"]).astype(np.int8),
                f"{prefix}anchor_date": _int_dates(R["anchor_idx"], dates),
                f"{prefix}report_age_days": R["report_age_days"],
                f"{prefix}fallback_reason": R["reason"]}

    groups = {"pe": [("", res["E"])], "pb": [("", res["B"])], "ev2": [("", res["ND"])],
              "ev_ebitda": [("nd_", res["ND"]), ("ebitda_", res["EBITDA"])]}
    for fld in FIELDS:
        arrs = dict(dates=di, codes=codes_arr, safe=safe[fld], source=fsrc[fld], fallback_reason=frsn[fld])
        for prefix, R in groups[fld]:
            arrs.update(_group(R, prefix))
        np.savez_compressed(out_dir / f"{fld}_audit.npz", **arrs)
        if write_csv:
            pd.DataFrame(safe[fld], index=dates, columns=codes).to_csv(out_dir / f"{fld}_safe.csv")

    pub.to_csv(out_dir / "pub_table.csv", index=False)
    for s, dg in diag.items():
        with gzip.open(out_dir / f"exceptions_{s}.csv.gz", "wt", encoding="utf-8") as fh:
            fh.write("type,code,series,date_or_period,detail\n")
            for c, n, d, why in dg["ambiguous"]:
                fh.write(f"ambiguous_segment,{c},{n},{d},{why}\n")
            for c, n, P in dg["never"]:
                fh.write(f"never_observed,{c},{n},{P},\n")
            for c, n, d, P in dg["early"]:
                fh.write(f"early_candidate,{c},{n},{d},{P}\n")
            for c, n, d, rr in dg["share"]:
                fh.write(f"share_revision,{c},{n},{d},{rr:.3g}\n")

    # 自检（生成端；独立复核见 scripts/check_pit_valuation.py）
    selfcheck = {}
    for s, R in res.items():
        nn = R["source"] != SRC_NAN
        a_ok = (R["anchor_idx"] <= np.arange(len(dates))[:, None]) | ~nn
        selfcheck[s] = dict(anchor_gt_d=int((~a_ok).sum()),
                            n_orig=int((R["source"] == SRC_ORIG).sum()),
                            n_fallback=int((R["source"] == SRC_FALLBACK).sum()),
                            n_nan_with_raw=int(((R["source"] == SRC_NAN) & R["valid"]).sum()))
    summary = dict(
        _inputs_fingerprint(max_report_age_months),
        built_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        shape=[len(dates), len(codes)], date_range=[str(dates[0].date()), str(dates[-1].date())],
        floors={s: SERIES[s]["floor"] for s in SERIES}, decimals=dec, tau_min=TAU_MIN,
        match_tol=MATCH_TOL, share_tol=SHARE_TOL,
        counts={s: diag[s]["counts"] | dict(never_observed=len(diag[s]["never"]),
                                            early_candidate=len(diag[s]["early"])) for s in diag},
        reasons=REASONS, states=STATE_NAMES, sources=SOURCE_NAMES,
        selfcheck=selfcheck, seconds=dict(load=round(t_load, 1), total=round(time.time() - t0, 1)),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    return summary


# ── 读取接口（因子侧） ────────────────────────────────────────────────────────

def _is_fresh(out_dir: Path, max_age_months) -> bool:
    sp = out_dir / "summary.json"
    if not sp.exists() or not all((out_dir / f"{f}_audit.npz").exists() for f in FIELDS):
        return False
    s = json.loads(sp.read_text())
    fp = _inputs_fingerprint(max_age_months)
    return s.get("inputs") == fp["inputs"] and s.get("code_hash") == fp["code_hash"] \
        and s.get("max_report_age_months") == fp["max_report_age_months"]


@lru_cache(maxsize=8)
def _load_full(name: str, max_age_months) -> pd.DataFrame:
    if not _is_fresh(OUT_DIR, max_age_months):
        print(f"[pit_valuation] 安全估值表不存在或已过期，重建（max_report_age_months={max_age_months}）…")
        build_safe(max_age_months)
    z = np.load(OUT_DIR / f"{name}_audit.npz", allow_pickle=False)
    idx = pd.to_datetime(z["dates"].astype(str), format="%Y%m%d")
    idx.name = "date"
    return pd.DataFrame(z["safe"], index=idx, columns=z["codes"])


def load_safe(name: str, start: Optional[str] = None, end: Optional[str] = None,
              max_report_age_months: Optional[float] = DEFAULT_MAX_REPORT_AGE_MONTHS) -> pd.DataFrame:
    """
    读取安全估值日度宽表（index=日期, columns=股票代码），口径同 Choice 原字段。

    name ∈ {"pe", "pb", "ev2", "ev_ebitda"}：分别对应 loader 的 pe1 / pb / ev2 / ev_ebitda。
    """
    if name not in FIELDS:
        raise ValueError(f"[pit_valuation] 未知字段 {name}，可选 {list(FIELDS)}")
    df = _load_full(name, max_report_age_months)
    if start:
        df = df.loc[start:]
    if end:
        df = df.loc[:end]
    return df.copy()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="生成 Choice 估值安全版（S1-R01 方案 B）")
    ap.add_argument("--max-age-months", type=float, default=DEFAULT_MAX_REPORT_AGE_MONTHS)
    ap.add_argument("--out", type=str, default=str(OUT_DIR))
    ap.add_argument("--no-csv", action="store_true")
    a = ap.parse_args()
    s = build_safe(a.max_age_months, Path(a.out), write_csv=not a.no_csv)
    print(json.dumps({k: s[k] for k in ("shape", "counts", "selfcheck", "seconds")}, ensure_ascii=False, indent=1))
