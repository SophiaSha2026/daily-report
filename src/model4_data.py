"""选股模型4 每日补数据（2026-12-07）。每一步单独一个子进程跑（model4_daily 给时限，教训 43）。

    python src/model4_data.py --step chips --target 2026-12-04   筹码集中度全市场重算（research/month_low_turn/chips_all.py）
    python src/model4_data.py --step index --target ...          上证 / 深成指 / 创业板指日线追加（新浪，akshare）
    python src/model4_data.py --step fh --target ...             十大流通股东：最近公告日往前 3 天起逐日补到今天
    python src/model4_data.py --step fin --target ...            财报季内重拉当季 / 上季东财业绩报表

数据都在 research 目录下（m4core 读它们，回测和每日清单同一份）。每步做完打印一行「ok ...」，
已经是最新的打印「ok 已最新」。失败非 0 退出，model4_daily 照常出清单，邮件里写明哪份数据没更新。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "research"
RAW = RES / "month_low_turn" / "raw"
IXF = RES / "value_chip_break" / "index_daily.csv"
FH = RES / "deepdata" / "raw" / "freeholders.parquet"
DEADLINE = {"0331": (0, "0430"), "0630": (0, "0831"), "0930": (0, "1031"), "1231": (1, "0430")}


def chips(target: str) -> None:
    c = pd.read_parquet(RAW / "chips.parquet", columns=["date"])
    if str(pd.to_datetime(c["date"]).max().date()) >= target:
        print("ok 已最新"); return
    r = subprocess.run([sys.executable, str(RES / "month_low_turn" / "chips_all.py")], cwd=ROOT)
    if r.returncode:
        raise SystemExit(r.returncode)
    c = pd.read_parquet(RAW / "chips.parquet", columns=["date"])
    mx = str(pd.to_datetime(c["date"]).max().date())
    if mx < target:
        raise SystemExit(f"筹码只到 {mx}，日线还没到 {target}")
    print("ok 筹码到", mx)


def index(target: str) -> None:
    old = pd.read_csv(IXF)
    old["date"] = pd.to_datetime(old["date"]).dt.strftime("%Y-%m-%d")
    if old.groupby("sym")["date"].max().min() >= target:
        print("ok 已最新"); return
    import akshare as ak
    fr = []
    for s in ["sh000001", "sz399001", "sz399006"]:
        x = ak.stock_zh_index_daily(symbol=s)
        x["date"] = pd.to_datetime(x["date"]).dt.strftime("%Y-%m-%d")
        x["sym"] = s
        fr.append(x[["date", "open", "high", "low", "close", "volume", "sym"]])
    new = pd.concat(fr)
    out = pd.concat([old, new], ignore_index=True).drop_duplicates(["sym", "date"], keep="last")
    out = out.sort_values(["sym", "date"])
    mx = out.groupby("sym")["date"].max().min()
    tmp = IXF.with_suffix(".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(IXF)
    if mx < target:
        raise SystemExit(f"指数只到 {mx}")
    print("ok 指数到", mx)


def fh(target: str) -> None:
    sys.path.insert(0, str(RES / "deepdata"))
    import fetch_dd as F
    cfg = dict(F.TABLES["freeholders"])
    parts = F.RAW / "freeholders" / "parts"
    have = pd.read_parquet(FH, columns=["NOTICE_DATE"])["NOTICE_DATE"].astype(str).str[:10].max()
    start = pd.Timestamp(have) - pd.Timedelta(days=3)
    today = pd.Timestamp(time.strftime("%Y-%m-%d"))
    got = {}
    for day in pd.date_range(start, today, freq="D"):
        ds_ = day.strftime("%Y-%m-%d")
        got[ds_] = F.pull_dc(cfg, ds_, ds_)          # 失败直接抛，整步失败、不写半截
    # 按公告日整天替换进月块：同一天重拉不会重复（merge 只是拼接，不去重）
    for mon, days in pd.Series(list(got)).groupby(lambda i: list(got)[i][:7]):
        p = parts / f"{mon}.parquet"
        x = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        if len(x):
            x = x[~x["NOTICE_DATE"].astype(str).str[:10].isin(set(days))]
        add = [got[d] for d in days if len(got[d])]
        y = pd.concat([x] + add, ignore_index=True) if add else x
        if len(y):
            y.to_parquet(p, index=False)
    F.merge("freeholders")
    print("ok 十大流通股东补到", today.date(), "，新拉", sum(len(v) for v in got.values()), "行")


def fin(target: str) -> None:
    """财报季（报告期结束后到法定截止日后 15 天）每天重拉一次该期东财业绩报表；不在季内就不拉。"""
    import akshare as ak
    today = pd.Timestamp(time.strftime("%Y-%m-%d"))
    stamp = RAW / f".fin_{today:%Y%m%d}"
    if stamp.exists():
        print("ok 今天拉过"); return
    done = []
    for y in (today.year - 1, today.year):
        for md, (add, dl) in DEADLINE.items():
            p = f"{y}{md}"
            end, dead = pd.Timestamp(p), pd.Timestamp(f"{y + add}-{dl[:2]}-{dl[2:]}")
            if not (end < today <= dead + pd.Timedelta(days=15)):
                continue
            df = ak.stock_yjbb_em(date=p)
            if len(df) < 100:
                raise SystemExit(f"{p} 只拉到 {len(df)} 行，不覆盖")
            f = RAW / f"yjbb_{p}.parquet"
            tmp = f.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(f)
            done.append(f"{p}:{len(df)}")
    stamp.write_text("ok", encoding="utf-8")
    print("ok 财报", "、".join(done) if done else "不在财报季，没拉")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["chips", "index", "fh", "fin"])
    ap.add_argument("--target", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import datasource
    datasource.http_timeout(30)          # akshare 裸调 requests 不带超时（教训 43）
    {"chips": chips, "index": index, "fh": fh, "fin": fin}[a.step](a.target)


if __name__ == "__main__":
    main()
