"""
因子源文件登记核对（只读；S1Z-R01，2026-12-11）。

做法：对 main.FACTOR_FLAGS 里启用的每个 A 股因子，用一小段时间区间调用其计算函数，
追踪它实际读了哪些 loader 字段（`loader.load_field`）和哪些文件（pd.read_csv / read_hdf /
read_parquet / read_pickle / np.load / open），再与 `src/config/factor_sources.py` 的登记表比对。

- 「需登记」= 读到的、不在 `Database/data/stock/A/` 下的源（原缓存判据只看该目录）。
- 输出：未登记项（必须为空）、登记了但没读到的项（过期登记，提示）、计算报错的因子（必须为空）。
- 静态兜底（S1B-R01）：动态追踪只覆盖本次区间实际走到的分支，所以再扫描 src/factors、src/data 源码里
  出现的 settings 映射键与路径常量，与登记表并集比对，列出「静态可见但未登记」的项（必须为空，或在
  STATIC_ALLOW 里写明理由）。
- 退出码：未登记 / 计算报错 / 静态未登记 任一非空即为 1。
- 不写 output/cache/，不改任何数据文件；为提速，同一文件只真正读一次（内存复用，返回副本）。

用法：
    python scripts/check_factor_sources.py            # 核对，未登记项非空时退出码 1
    python scripts/check_factor_sources.py --emit     # 另打印按追踪结果生成的登记表草稿
"""
from __future__ import annotations

import argparse
import builtins
import importlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.config.settings import DATABASE_DIR, DATABASE_FIELD_MAP   # noqa: E402
from src.config import factor_sources as FS                          # noqa: E402
import src.data.loader as L                                          # noqa: E402

DB_A = DATABASE_DIR.resolve()
DB_DATA = FS.DB_DATA.resolve()
START, END = "2023-01-01", "2024-12-31"

# ── 追踪 ──────────────────────────────────────────────────────────────────────
_cur: dict | None = None          # 当前因子的记录 {"fields": set, "files": set}
_in_field = [0]                   # >0 表示正在 load_field 内部（其文件读取归到字段，不重复记）
_memo: dict = {}


def _rec_file(p):
    if _cur is None or _in_field[0] or p is None:
        return
    try:
        path = Path(p).resolve()
    except TypeError:
        return
    if path.suffix in (".py", ".pyc") or "site-packages" in str(path) or "matplotlib" in str(path):
        return
    _cur["files"].add(str(path))


_orig_load_field = L.load_field
_orig_read_db = L._read_database_csv


def _load_field(field, *a, **k):
    if _cur is not None:
        _cur["fields"].add(field)
    _in_field[0] += 1
    try:
        return _orig_load_field(field, *a, **k)
    finally:
        _in_field[0] -= 1


def _read_db(filename, *a, **k):
    key = ("db", filename, repr(a), repr(sorted(k.items())))
    if key not in _memo:
        _memo[key] = _orig_read_db(filename, *a, **k)
    return _memo[key].copy()


L.load_field = _load_field
L._read_database_csv = _read_db

_orig = {n: getattr(pd, n) for n in ("read_csv", "read_hdf", "read_parquet", "read_pickle", "read_excel")}


def _wrap(name):
    def f(path, *a, **k):
        _rec_file(path)
        if name == "read_csv" and isinstance(path, (str, Path)):
            key = ("csv", str(path), repr(a), repr(sorted((kk, repr(v)) for kk, v in k.items())))
            if key not in _memo:
                _memo[key] = _orig[name](path, *a, **k)
            v = _memo[key]
            return v.copy() if hasattr(v, "copy") else v
        return _orig[name](path, *a, **k)
    return f


for n in _orig:
    setattr(pd, n, _wrap(n))
_np_load = np.load
np.load = lambda p, *a, **k: (_rec_file(p), _np_load(p, *a, **k))[1]
_np_loadtxt = np.loadtxt
np.loadtxt = lambda p, *a, **k: (_rec_file(p), _np_loadtxt(p, *a, **k))[1]
import pathlib                                                       # noqa: E402
_p_open, _p_rt, _p_rb = pathlib.Path.open, pathlib.Path.read_text, pathlib.Path.read_bytes


def _p_open_rec(self, mode="r", *a, **k):
    if "r" in mode:
        _rec_file(self)
    return _p_open(self, mode, *a, **k)


pathlib.Path.open = _p_open_rec
pathlib.Path.read_text = lambda self, *a, **k: (_rec_file(self), _p_rt(self, *a, **k))[1]
pathlib.Path.read_bytes = lambda self, *a, **k: (_rec_file(self), _p_rb(self, *a, **k))[1]
_open = builtins.open


def _open_rec(p, mode="r", *a, **k):
    if isinstance(p, (str, Path)) and "r" in mode:
        _rec_file(p)
    return _open(p, mode, *a, **k)


builtins.open = _open_rec


def _clear_lru():
    for mod in list(sys.modules.values()):
        name = getattr(mod, "__name__", "")
        if not name.startswith(("src.factors", "src.data")):
            continue
        for obj in list(vars(mod).values()):
            if callable(obj) and hasattr(obj, "cache_clear"):
                try:
                    obj.cache_clear()
                except Exception:
                    pass


# ── 静态兜底 ─────────────────────────────────────────────────────────────────
import ast                                                           # noqa: E402
import src.config.settings as SETTINGS                               # noqa: E402

STATIC_SCAN_DIRS = [ROOT / "src" / "factors", ROOT / "src" / "data"]
# 静态可见、但不属于因子缓存依赖的项（必须写明理由）
STATIC_ALLOW_MODULES = {
    "pit_valuation.py": "S1-R01 方案 B 的审计工具，未启用，不被任何因子调用",
}
STATIC_ALLOW_KEYS = {
    "a_market_value": "universe.formation_market_cap：组建池规则 g 与组合市值权重，不是因子输入（不进因子缓存）",
    "close": "仅 USE_ADJ_PRICE=False 分支（主框架为 True，读 close_adj）；microstructure.py:314 的 data.get(\"close\") "
             "是死回退（该调用只加载 close_adj / amt，不会读 close）",
    "open": "仅 USE_ADJ_PRICE=False 分支（主框架为 True，读 open_adj）",
}
# 字面路径常量：代码文件而非数据源（数据依赖已按其读取的报表另行登记）
STATIC_ALLOW_LITERAL_PATHS = {
    "/Users/louis/MyProjects/Database/src/vendor_pit.py":
        "accounting._vendor_pit：借用 Database 的报表读取与公告日规则（代码，不是数据）；"
        "它读的三张报表已登记在 niq_su / saleq_su / ni_inc8q 下（S3-A303 方案 a）",
}
STATIC_ALLOW_PATHS = {
    "ARCHIVE_DATA_DIR": "存档 net_profit，仅 net_profit_yoy 使用，该因子关闭（S1-Q12）",
    "HK_DATABASE_DIR": "港股（本登记只管 A 股缓存）",
    "DATABASE_DIR": "data/stock/A/，原判据（目录 mtime）已覆盖",
    "PROJECT_ROOT": "Quant 自身目录，非数据源",
    "DELIST_PERIOD_PATH": "组建池规则 f，不是因子输入",
    "STOCKS_LIST_PATH": "组建池规则 d，不是因子输入",
    "STOCK_EVENTS_PATH": "组建池规则 h，不是因子输入",
}


def static_scan(reg_fields: set[str], reg_files: set[str]):
    """返回 (未登记项列表, 允许项列表)。"""
    reg_names = {Path(p).name for p in reg_files}
    unreg, allowed = [], []
    for d in STATIC_SCAN_DIRS:
        for f in sorted(d.glob("*.py")):
            if f.name in STATIC_ALLOW_MODULES:
                allowed.append(f"module {f.name}: {STATIC_ALLOW_MODULES[f.name]}")
                continue
            tree = ast.parse(f.read_text())
            for n in ast.walk(tree):
                loc = f"{f.relative_to(ROOT)}:{getattr(n, 'lineno', '?')}"
                if isinstance(n, ast.Constant) and isinstance(n.value, str):
                    v = n.value
                    if v in DATABASE_FIELD_MAP and v not in reg_fields:
                        (allowed if v in STATIC_ALLOW_KEYS else unreg).append(
                            f"key {v!r} @ {loc}" + (f"：{STATIC_ALLOW_KEYS[v]}" if v in STATIC_ALLOW_KEYS else ""))
                    elif "/Users/" in v:
                        pv = Path(v).resolve()
                        ok = str(pv) in reg_files or any(Path(r).is_relative_to(pv) for r in reg_files)
                        if v in STATIC_ALLOW_LITERAL_PATHS:
                            allowed.append(f"path {v} @ {loc}：{STATIC_ALLOW_LITERAL_PATHS[v]}")
                        elif not ok:
                            unreg.append(f"path {v} @ {loc}")
                    elif v.endswith((".csv", ".h5", ".parquet", ".pkl", ".xlsx")) and len(Path(v).stem) > 0 \
                            and not v.startswith("."):
                        if v not in reg_names:
                            unreg.append(f"file-name {v} @ {loc}")
                if isinstance(n, ast.Name) and isinstance(getattr(SETTINGS, n.id, None), Path) and n.id.isupper():
                    pv = getattr(SETTINGS, n.id).resolve()
                    ok = str(pv) in reg_files or any(Path(r).is_relative_to(pv) for r in reg_files)
                    if not ok:
                        (allowed if n.id in STATIC_ALLOW_PATHS else unreg).append(
                            f"settings.{n.id} @ {loc}" + (f"：{STATIC_ALLOW_PATHS[n.id]}" if n.id in STATIC_ALLOW_PATHS else ""))
    return sorted(set(unreg)), sorted(set(allowed))


# ── 主流程 ────────────────────────────────────────────────────────────────────
def field_file(field: str) -> Path:
    return (DB_A / DATABASE_FIELD_MAP[field]).resolve()


def needs_registration(p: Path) -> bool:
    """不在 data/stock/A/ 下的源都要登记（原判据只看该目录）。"""
    return DB_A not in p.parents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--only", default="", help="逗号分隔的因子名：只追踪这些（局部核对用；全量核对不要加）")
    args = ap.parse_args()

    import src.main as M
    enabled = [f for f, on in M.FACTOR_FLAGS.items() if on]
    if args.only:
        want = [x.strip() for x in args.only.split(",") if x.strip()]
        enabled = [f for f in enabled if f in want]
    trace, errors = {}, {}
    t0 = time.time()
    global _cur
    # 先导入全部因子模块：模块级读取（如 accounting.py 的 security_map）单独记下，
    # 不归到第一个被计算的因子名下；它们须在某个因子的登记里出现（下面核对）。
    _cur = {"fields": set(), "files": set()}
    for f in enabled:
        M._get_factor_func(f)
    import_rec, _cur = _cur, None
    for f in enabled:
        _clear_lru()
        _cur = {"fields": set(), "files": set()}
        try:
            func = M._get_factor_func(f)
            func(start=START, end=END)
        except Exception as e:                       # 记录但继续：读取发生在报错之前的仍已记下
            errors[f] = f"{type(e).__name__}: {e}"[:200]
        trace[f] = _cur
        _cur = None
    secs = round(time.time() - t0)

    unregistered, stale, used_files = {}, {}, {}
    for f, rec in trace.items():
        reg_fields = set(FS.FACTOR_SOURCE_FIELDS.get(f, []))
        reg_files = {str(p.resolve()) for p in FS.factor_source_files(f)}
        need = set()
        for fld in rec["fields"]:
            if fld in DATABASE_FIELD_MAP and needs_registration(field_file(fld)) and fld not in reg_fields:
                need.add(f"field:{fld}")
        files = {p for p in rec["files"] if needs_registration(Path(p))}
        used_files[f] = sorted(files)
        for p in files:
            if p not in reg_files:
                need.add(f"file:{p}")
        if need:
            unregistered[f] = sorted(need)
        traced_all = ({str(field_file(x)) for x in rec["fields"] if x in DATABASE_FIELD_MAP} | set(rec["files"])
                      | set(import_rec["files"]))     # 模块导入时读的文件按设计登记在使用它的因子下
        extra = sorted(str(p) for p in FS.factor_source_files(f) if str(p.resolve()) not in traced_all)
        if extra:
            stale[f] = extra
    not_enabled = sorted((set(FS.FACTOR_SOURCE_FIELDS) | set(FS.FACTOR_EXTRA_FILES))
                         - {f for f, on in M.FACTOR_FLAGS.items() if on})
    all_reg = {str(p) for f in enabled for p in FS.factor_source_files(f)}
    import_files = sorted(p for p in import_rec["files"] if needs_registration(Path(p)))
    # 模块导入时读的源只要登记在**任一启用因子**下即可（--only 时不能只看子集）
    all_reg_on = {str(p) for f, on in M.FACTOR_FLAGS.items() if on for p in FS.factor_source_files(f)}
    import_unreg = [p for p in import_files if p not in all_reg_on]
    if import_unreg:
        unregistered["<模块导入时读取>"] = [f"file:{p}" for p in import_unreg]

    out = {"enabled": len(enabled), "seconds": secs, "errors": errors,
           "unregistered": unregistered, "registered_but_not_read": stale,
           "registered_not_enabled": not_enabled, "import_time_files": import_files,
           "missing_registered_files": {k: [str(x) for x in v] for k, v in FS.missing_source_files().items()}}
    # 静态兜底总是对**全部启用因子**的登记并集比对（--only 只缩小动态追踪范围）
    all_on = [f for f, on in M.FACTOR_FLAGS.items() if on]
    reg_fields = {x for f in all_on for x in FS.FACTOR_SOURCE_FIELDS.get(f, [])}
    static_unreg, static_allowed = static_scan(reg_fields, {str(p) for f in all_on for p in FS.factor_source_files(f)})
    out["static_unregistered"] = static_unreg
    out["static_allowed"] = static_allowed
    od = ROOT / "output" / "factor_sources_check"
    od.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": out, "trace": {f: {"fields": sorted(r["fields"]), "files": sorted(r["files"])}
                                         for f, r in trace.items()}},
              open(od / "check.json", "w"), ensure_ascii=False, indent=1)

    print(f"启用因子 {len(enabled)} 个，追踪耗时 {secs}s；计算报错 {len(errors)} 个")
    for f, e in errors.items():
        print(f"  ! {f}: {e}")
    print(f"未登记（必须为空）：{len(unregistered)} 个因子")
    for f, v in unregistered.items():
        print(f"  ✗ {f}: {v}")
    print(f"登记了但本次未读到：{len(stale)} 个因子")
    for f, v in stale.items():
        print(f"  ? {f}: {v}")
    if not_enabled:
        print(f"登记了但未启用的因子：{not_enabled}")
    print("模块导入时读取的源（须出现在某因子的登记里）：", import_files or "无",
          "→ 已登记" if import_files and not import_unreg else "")
    print("登记源文件缺失：", out["missing_registered_files"] or "无")
    print(f"静态兜底：静态可见但未登记 {len(static_unreg)} 项（必须为 0）")
    for x in static_unreg:
        print(f"  ✗ {x}")
    print(f"静态兜底：按理由放行 {len(static_allowed)} 项")
    for x in static_allowed:
        print(f"  · {x}")

    if args.emit:
        print("\n# ── 按追踪结果生成的登记表草稿 ──")
        for f, rec in trace.items():
            flds = sorted(x for x in rec["fields"] if x in DATABASE_FIELD_MAP)
            fls = sorted(str(Path(p).relative_to(DB_DATA)) if DB_DATA in Path(p).parents else p
                         for p in used_files[f])
            print(f"{f!r}: fields={flds} files={fls}")
    fail = bool(unregistered) or bool(errors) or bool(static_unreg) or bool(out["missing_registered_files"])
    print("结论：", "FAIL" if fail else "PASS",
          f"（未登记 {len(unregistered)}、计算报错 {len(errors)}、静态未登记 {len(static_unreg)}）")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
