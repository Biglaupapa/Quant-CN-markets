# =============================================================================
# data/loader.py
# 统一数据加载接口
#
# A 股字段全部来自 Database（settings.DATABASE_FIELD_MAP：data/stock/A/ 为 Choice，
# data/vendor/ 为财汇 / 聚源），每个字段单一来源、全时段不拼接。
# 唯一例外 net_profit 来自存档（Wind，转置格式 index=股票代码, columns=日期）：
# loader 裁剪窗口 2014-01 ~ 2021-03，实际有效记录 2014-04 ~ 2020-10；
# 仅供已关闭的 net_profit_yoy 使用。
#
# 输出统一格式：index=日期(DatetimeIndex), columns=股票代码
# =============================================================================

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
import warnings

from src.config.settings import (
    ARCHIVE_DATA_DIR,
    DATABASE_DIR,
    ARCHIVE_FIELD_MAP,
    DATABASE_FIELD_MAP,
    HIST_START,
    HIST_END,
    DB_START,
    HK_DATABASE_DIR,
    HK_DATABASE_FIELD_MAP,
)


# -----------------------------------------------------------------------------
# 内部工具函数
# -----------------------------------------------------------------------------

def _read_archive_csv(filename: str, numeric: bool = True) -> pd.DataFrame:
    """
    读取历史存档 CSV。
    原始格式：index=股票代码, columns=日期字符串（转置格式）
    输出格式：index=DatetimeIndex(日频), columns=股票代码

    Parameters
    ----------
    numeric : bool
        True（默认）：将数据列转换为 float（适用于价格、换手率等数值字段）
        False：保留原始字符串（适用于 trade_status 等文字字段）
    """
    path = ARCHIVE_DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"[loader] 存档文件不存在: {path}")

    df = pd.read_csv(path, index_col=0, low_memory=False)
    # 转置：行变列（日期变为 index，股票代码变为 columns）
    df = df.T
    # 存档 CSV 转置后 index 可能混入非日期行，统一清理：
    #   - "日期"（原始列名 artifact）
    #   - 尾部空格（如 "20140103 "）
    #   - 空白行
    #   - "Unnamed: N"（CSV 空列转置后的残留）
    # 只保留严格的 8 位纯数字字符串（YYYYMMDD）
    df.index = df.index.str.strip()
    df = df[df.index.str.match(r"^\d{8}$")]
    # 存档日期格式固定为 YYYYMMDD，显式指定避免 pandas 误推断
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "date"
    df = df.sort_index()
    # 裁剪至存档时间范围
    df = df.loc[HIST_START:HIST_END]
    # 数值转换（trade_status 等字符串字段不做转换）
    if numeric:
        df = df.apply(pd.to_numeric, errors="coerce")
    return df


def _read_database_csv(filename: str) -> pd.DataFrame:
    """
    读取 Database CSV。
    标准格式：index=日期字符串, columns=股票代码
    输出格式：index=DatetimeIndex(日频), columns=股票代码
    """
    path = DATABASE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"[loader] Database 文件不存在: {path}")

    df = pd.read_csv(path, index_col=0, low_memory=False)
    # Database 日期格式可能为 YYYY-MM-DD 或 YYYYMMDD，用 format="mixed" 兼容两种
    df.index = pd.to_datetime(df.index, format="mixed")
    df.index.name = "date"
    df = df.sort_index()
    df = df.loc[DB_START:]
    return df


def _align_columns(df1: pd.DataFrame, df2: pd.DataFrame) -> tuple:
    """
    将两个 DataFrame 的 columns（股票代码）取并集，
    缺失部分填 NaN，保持列顺序一致。
    """
    all_cols = df1.columns.union(df2.columns)
    df1 = df1.reindex(columns=all_cols)
    df2 = df2.reindex(columns=all_cols)
    return df1, df2


# -----------------------------------------------------------------------------
# 公开接口：加载单个字段
# -----------------------------------------------------------------------------

def load_field(
    field: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    加载单个数据字段：按字段读取 Database；net_profit 读存档。
    两源拼接分支仅为历史兼容，现无字段同时存在于两源。

    Parameters
    ----------
    field : str
        字段名，参考 ARCHIVE_FIELD_MAP 或 DATABASE_FIELD_MAP 的键。
        例如："close_adj", "turn", "pb", "amt", "high", "low"
    start : str, optional
        起始日期，格式 "YYYY-MM-DD"。默认不裁剪，即 Database 起点 DB_START
        （2005-01-04）；存档字段为其裁剪窗口起点 HIST_START
    end : str, optional
        截止日期，格式 "YYYY-MM-DD"。默认不裁剪，即文件最后一行

    Returns
    -------
    pd.DataFrame
        index=DatetimeIndex(日频), columns=股票代码；单一来源读出的宽表

    Notes
    -----
    - 仅 net_profit 来自存档（loader 裁剪窗口 2014-01 ~ 2021-03，
      实际有效记录 2014-04 ~ 2020-10）
    - 其余字段全部来自 Database，来源见 settings.DATABASE_FIELD_MAP 与
      Database/docs/【登记】指标权威来源.md
    """
    frames = []

    # --- 历史存档来源 ---
    # 存档字符串字段（历史上 trade_status 为"交易"/"停牌"）不做数值转换。
    # 现 trade_status 读 Database status.csv（0/1 数值，Choice 成交量非空 = 1），不走此分支
    _STRING_FIELDS = {"trade_status"}

    if field in ARCHIVE_FIELD_MAP:
        try:
            df_hist = _read_archive_csv(
                ARCHIVE_FIELD_MAP[field],
                numeric=(field not in _STRING_FIELDS),
            )
            frames.append(("archive", df_hist))
        except FileNotFoundError as e:
            warnings.warn(str(e))

    # --- Database 来源 ---
    # 所有在 DATABASE_FIELD_MAP 中的字段直接读取；net_profit 只读存档。
    db_field = field if field in DATABASE_FIELD_MAP else None
    if field == "net_profit":
        db_field = None

    if db_field and db_field in DATABASE_FIELD_MAP:
        try:
            df_db = _read_database_csv(DATABASE_FIELD_MAP[db_field])
            frames.append(("database", df_db))
        except FileNotFoundError as e:
            warnings.warn(str(e))

    if not frames:
        raise ValueError(f"[loader] 字段 '{field}' 在存档和 Database 中均未找到。")

    # --- 拼接（历史兼容；现无同时存在于两源的字段，else 分支不触发）---
    if len(frames) == 1:
        result = frames[0][1]
    else:
        df1 = frames[0][1]
        df2 = frames[1][1]
        df1, df2 = _align_columns(df1, df2)
        result = pd.concat([df1, df2], axis=0)
        # 去重（以防时间段有重叠，优先保留存档数据）
        result = result[~result.index.duplicated(keep="first")]
        result = result.sort_index()

    # --- 时间裁剪 ---
    if start:
        result = result.loc[start:]
    if end:
        result = result.loc[:end]

    return result


# -----------------------------------------------------------------------------
# 公开接口：批量加载多个字段
# -----------------------------------------------------------------------------

def load_data(
    fields: list,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> dict:
    """
    批量加载多个字段，返回字典。

    Parameters
    ----------
    fields : list of str
        字段名列表，例如 ["close_adj", "turn", "pb", "amt"]
    start, end : str, optional
        时间范围

    Returns
    -------
    dict
        {field_name: pd.DataFrame}，每个 DataFrame 的格式同 load_field()
    """
    data = {}
    for field in fields:
        try:
            data[field] = load_field(field, start=start, end=end)
            print(f"[loader] ✓ {field:20s} shape={data[field].shape}")
        except Exception as e:
            warnings.warn(f"[loader] ✗ {field}: {e}")
    return data


# -----------------------------------------------------------------------------
# 港股专用接口：加载港股 Database 字段
# -----------------------------------------------------------------------------

def load_field_hk(
    field: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    加载港股单个字段，直接读取 HK_DATABASE_DIR，不合并存档。

    Parameters
    ----------
    field : str
        字段名，参考 HK_DATABASE_FIELD_MAP 的键。
        可用字段：close_adj / open_adj / high_adj / low_adj / volume / amt / turn
    start, end : str, optional
        时间范围，格式 "YYYY-MM-DD"

    Returns
    -------
    pd.DataFrame
        index=DatetimeIndex(日频), columns=港股代码（格式如 "0700.HK"）
    """
    if field not in HK_DATABASE_FIELD_MAP:
        raise ValueError(
            f"[loader_hk] 字段 '{field}' 不在 HK_DATABASE_FIELD_MAP 中。"
            f"可用字段：{list(HK_DATABASE_FIELD_MAP.keys())}"
        )

    path = HK_DATABASE_DIR / HK_DATABASE_FIELD_MAP[field]
    if not path.exists():
        raise FileNotFoundError(f"[loader_hk] 港股文件不存在: {path}")

    df = pd.read_csv(path, index_col=0, low_memory=False)
    df.index = pd.to_datetime(df.index, format="mixed")
    df.index.name = "date"
    df = df.sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")

    if start:
        df = df.loc[start:]
    if end:
        df = df.loc[:end]

    return df


def load_data_hk(
    fields: list,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> dict:
    """
    批量加载多个港股字段，返回字典。

    Parameters
    ----------
    fields : list of str
        字段名列表，例如 ["close_adj", "amt", "turn"]
    start, end : str, optional
        时间范围

    Returns
    -------
    dict
        {field_name: pd.DataFrame}
    """
    data = {}
    for field in fields:
        try:
            data[field] = load_field_hk(field, start=start, end=end)
            print(f"[loader_hk] ✓ {field:20s} shape={data[field].shape}")
        except Exception as e:
            warnings.warn(f"[loader_hk] ✗ {field}: {e}")
    return data


# -----------------------------------------------------------------------------
# 公开接口：月度采样
# -----------------------------------------------------------------------------

def to_monthly(df: pd.DataFrame, method: str = "last") -> pd.DataFrame:
    """
    将日度 DataFrame 降采样为月度。

    Parameters
    ----------
    df : pd.DataFrame
        日度数据，index=DatetimeIndex
    method : str
        采样方法："last"（当月最后一个有值交易日的值，逐列回退）| "eom"（当月最后交易日的值，不回退）
        | "mean"（月均值）| "sum"（月加总）

    Returns
    -------
    pd.DataFrame
        月度数据，index 为日历月末（resample("ME") 的标签），
        值为当月最后一个有值交易日的值（method="last" 时）
    """
    if method == "last":
        return df.resample("ME").last()
    elif method == "eom":
        # 当月最后交易日（df 索引的当月最后一行）的值；该日为空即为空，不回退到月内更早日。
        # 窗口规范（2026-12-12）统一的日频窗口终点。标签同 resample("ME")（日历月末）。
        per = df.index.to_period("M")
        last = pd.Series(df.index, index=df.index).groupby(per).max()
        out = df.loc[last.to_numpy()]
        out.index = pd.DatetimeIndex(last.index.to_timestamp(how="end").normalize())
        return out
    elif method == "mean":
        return df.resample("ME").mean()
    elif method == "sum":
        return df.resample("ME").sum()
    else:
        raise ValueError(f"[loader] 不支持的采样方法: {method}")
