"""选股模型4 每日清单邮件（2026-12-07 用户：根据这个模型做一个工具，每天定点自动发邮件汇报）。

流程：等日线补到目标日（起涨预测 16:30 那次补）-> 补筹码 / 指数 / 十大流通股东 / 财报（model4_data.py，
各一个子进程带时限，失败照常出清单、邮件里写明）-> 全市场判一遍（research/value_chip_break/screen_now.compute，
判定唯一实现 m4core，回测和清单同一份）-> 存档 data/model4/YYYY-MM/model4_<日>.csv -> 等到北京 18:30 发信。

    python src/model4_daily.py                  手动：现在就跑（不等 18:30），发信
    python src/model4_daily.py --if-needed      计划任务 DailyReport-Local-Model4 用：发过 / 没到 18:00 / 日线没到 就退出 0
    python src/model4_daily.py --dry            试跑：全做，不发信、不记发过（SKIP_MAIL=1 同效）

目标日 = 最近一个已收盘交易日（local_run.target_date，和两条线同一份）。发过的标记 state/model4/sent_<日>.json，发过就不再发（手动也是），
真要重发加 --force 或删掉它。不推送（仓库是公开的，清单只留本机）。规则和回测结论见 research/models/选股模型4_低位价值筹码突破.md。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import subprocess
import sys
import time
import traceback
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import local_run as L  # noqa: E402  （它的 import 会把日志时间设成北京时间）

log = logging.getLogger("model4")
STATE = ROOT / "state" / "model4"
ARCH = ROOT / "data" / "model4"
VCB = ROOT / "research" / "value_chip_break"
START_AT = (18, 0)          # 计划任务这之前只退出（数据源和起涨预测错开）
SEND_AT = (18, 30)          # 用户要「定点」：早于 18:30 跑完就等到 18:30
STEPS = [("chips", "筹码集中度", 40), ("index", "指数", 5), ("fh", "十大流通股东", 20), ("fin", "财报", 20)]
SHOW = ["代码", "名称", "行业（东财）", "收盘", "历史位置%（60月低~高）", "穿越密集区日", "穿越日量比（/前20日均量）",
        "其余9条满足数", "差哪条", "PB", "年化ROE%", "毛利率%", "行业平均毛利率%", "股东户数变化%", "户均持股市值（万）",
        "十大流通股东占比%", "60日相对指数%"]
HEAD = {"历史位置%（60月低~高）": "位置%", "穿越密集区日": "穿越日", "穿越日量比（/前20日均量）": "量比",
        "其余9条满足数": "9条满足", "行业（东财）": "行业", "行业平均毛利率%": "行业毛利%", "股东户数变化%": "户数变化%",
        "户均持股市值（万）": "户均市值万", "十大流通股东占比%": "十大流通%", "60日相对指数%": "60日强于指数%"}


def bj(d: str, hm: tuple[int, int]) -> dt.datetime:
    return dt.datetime.fromisoformat(d).replace(hour=hm[0], minute=hm[1], tzinfo=L.now_bj().tzinfo)


def sent_path(d: str) -> Path:
    return STATE / f"sent_{d}.json"


def refresh(target: str) -> dict:
    """补数据，返回 {步骤名: 'ok ...' 或 '失败：...'}。失败不中断。"""
    st = {}
    for step, nm, mins in STEPS:
        t0 = time.time()
        try:
            r = subprocess.run([sys.executable, "src/model4_data.py", "--step", step, "--target", target],
                               cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=mins * 60)
            lines = [x for x in (r.stdout or "").splitlines() if x.strip()]
            ok = r.returncode == 0 and lines and lines[-1].startswith("ok")
            err = (r.stderr or "").strip().splitlines()[-1:] or [f"退出码 {r.returncode}"]
            st[nm] = lines[-1] if ok else f"失败：{err[0][:120]}"
        except subprocess.TimeoutExpired:
            st[nm] = f"失败：超过 {mins} 分钟"
        log.info("补数据 %s：%s（%.0f 秒）", nm, st[nm], time.time() - t0)
    return st


def screen(target: str):
    sys.path.insert(0, str(VCB))
    import screen_now
    t, out, ctx = screen_now.compute()
    last = ctx["mdays"][-1].strftime("%Y-%m-%d")
    if last != target:
        raise RuntimeError(f"日线最后一天是 {last}，不是目标日 {target}，不出清单（教训 22）")
    return t, out, ctx


def prev_list(target: str):
    import pandas as pd
    fs = sorted(p for p in ARCH.glob("*/model4_*.csv") if p.stem[7:] < target.replace("-", ""))
    if not fs:
        return None, ""
    x = pd.read_csv(fs[-1], dtype={"代码": str})
    return x, f"{fs[-1].stem[7:11]}-{fs[-1].stem[11:13]}-{fs[-1].stem[13:]}"


def is_main(o):
    return o["✓S"] & o["✓B2"] & (o["其余9条满足数"] >= 7)


def _tbl(df) -> str:
    if df is None or not len(df):
        return '<p class="rn">无</p>'
    cols = [c for c in SHOW if c in df.columns]
    h = "".join(f"<th>{HEAD.get(c, c)}</th>" for c in cols)
    rows = []
    for _, r in df[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            v = "" if (v is None or (isinstance(v, float) and v != v)) else v
            cls = ' class="c"' if c in ("代码", "名称") else (' class="rz"' if c == "差哪条" else "")
            cells.append(f"<td{cls}>{v}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{h}</tr>{''.join(rows)}</table>"


def build_mail(target: str, t, out, ctx, st: dict, late: str) -> tuple[str, str]:
    import pandas as pd
    from mailer import _CSS
    m = out[is_main(out)].sort_values(["其余9条满足数", "60日相对指数%"], ascending=False)
    near = out[out["✓S"] & out["✓B2"] & (out["其余9条满足数"] == 6)].sort_values("60日相对指数%", ascending=False)
    prev, pdate = prev_list(target)
    chg = ""
    if prev is not None:
        pm = set(prev.loc[is_main(prev), "代码"])
        now = set(m["代码"])
        nm = dict(zip(out["代码"], out["名称"]))
        new = [f"{c} {nm.get(c, '')}" for c in sorted(now - pm)]
        gone = []
        for c in sorted(pm - now):
            row = out[out["代码"] == c]
            why = row["差哪条"].iloc[0] if len(row) else "今天没参与判断（停牌 / ST 等）"
            gone.append(f"{c} {nm.get(c, prev.loc[prev['代码'] == c, '名称'].iloc[0])}（{why}）")
        chg = (f"<p>和 {pdate} 比：新进 {len(new)} 只{'：' + '、'.join(new) if new else ''}；"
               f"移出 {len(gone)} 只{'：' + '；'.join(gone) if gone else ''}</p>")
    bad = {k: v for k, v in st.items() if not v.startswith("ok")}
    fresh = [("日线", f"{ctx['mdays'][-1]:%Y-%m-%d}"), ("指数", f"{ctx['ix_last']:%Y-%m-%d}"),
             ("筹码集中度", f"{ctx['ch_last']:%Y-%m-%d}（判定用前一天）"),
             ("财报", f"最新一期 {t['period'].dropna().max()}"),
             ("股东户数", f"公告最晚 {pd.to_datetime(t['hd_pub']).max():%Y-%m-%d}"),
             ("十大流通股东", f"报告期最新 {t['top10_end'].dropna().max()}")]
    fresh_s = "；".join(f"{a} {b}" for a, b in fresh)
    warn = ""
    if bad:
        warn = ('<div class="warn">这些数据今天没补上，用的是上一份：'
                + "；".join(f"{k}（{v[3:]}）" for k, v in bad.items()) + "</div>")
    if late:
        warn += f'<div class="warn">{late}</div>'
    subj = f"[选股模型4] {target} 入选 {len(m)} 只" + (f"：{'、'.join(m['名称'].head(5))}" if len(m) else "")
    rule = ("条件：<b>S 历史位置 ≤ 30%</b>（近 60 个月低~高）+ <b>B2 缩量穿越密集区</b>（近 10 个交易日内收盘第一次站上"
            "前 120 日成交量加权价 80% 分位、当天量 ≤ 前 20 日均量，今天仍在上沿之上）必须满足；其余 9 条满足 ≥ 7："
            "F1 近 4 期净利为正且同比增长 / F2 毛利率 > 东财同行业平均 / F3 0 < PB < 3 / F4 年化 ROE ≥ 10% / "
            "H1 股东户数减少 / H2 筹码集中度全市场前 30% / H3 户均持股市值 ≥ 22 万 / H4 十大流通股东 ≥ 50% / "
            "B1 近 60 日强于对应指数。剔 ST。")
    bt = ("回测（2023-11 ~ 2026-12，300 万）：上榜次日买、固定持 60 天 343.2 万；21 日线规则（连续 3 天破线卖、"
          "站回再买、最多 5 只）281.2 万；同期全市场等权 375~407 万。")
    html = (f"<html><head><meta charset='utf-8'><style>{_CSS}</style></head><body>"
            f"<div class='meta'>数据：{fresh_s}。全市场参与 {len(out)} 只（剔 ST、上市不足 36 个月、当天停牌）。</div>"
            f"{warn}<h2>入选 {len(m)} 只（S + B2 + 9 条中 ≥ 7）</h2>{_tbl(m)}{chg}"
            f"<h2>差一点：S + B2 满足、9 条中 6 条（{len(near)} 只）</h2>{_tbl(near)}"
            f"<p class='rn'>位置 + 穿越都满足的共 {int((out['✓S'] & out['✓B2']).sum())} 只，"
            f"全部 {len(out)} 只的判定在附件 Excel。</p>"
            f"<p class='rn'>{rule}</p><p class='rn'>{bt}</p></body></html>")
    return subj, html


def xlsx(target: str, out) -> bytes:
    import io
    import pandas as pd
    b = io.BytesIO()
    with pd.ExcelWriter(b, engine="openpyxl") as w:
        out[is_main(out)].to_excel(w, sheet_name="入选", index=False)
        out[out["✓S"] & out["✓B2"]].sort_values("其余9条满足数", ascending=False).to_excel(
            w, sheet_name="位置+穿越都满足", index=False)
        out.to_excel(w, sheet_name="全部", index=False)
        w.book.properties.creator = "Sophia Sha"
    return b.getvalue()


def send(subj: str, html: str, att: bytes, target: str) -> None:
    from mailer import _conf, _send
    c = _conf()
    msg = EmailMessage()
    msg["Subject"] = subj
    msg["From"] = formataddr(("选股模型4", c["user"]))
    msg["To"] = ", ".join(c["to"])
    msg.set_content("请用支持 HTML 的邮件客户端查看。")
    msg.add_alternative(html, subtype="html")
    msg.add_attachment(att, maintype="application",
                       subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       filename=f"选股模型4_{target.replace('-', '')}.xlsx")
    _send(msg, c)


def run(a) -> int:
    from mailer import skip_mail
    target = a.target or L.target_date("breakout")
    now = L.now_bj()
    if sent_path(target).exists() and not a.dry and not a.force:
        log.info("目标日 %s 已经发过（%s），跳过；真要重发加 --force", target, sent_path(target).name)
        return 0
    if a.if_needed:
        if now < bj(target, START_AT):
            log.info("还没到 %s 的 %02d:%02d（北京），跳过", target, *START_AT)
            return 0
    ok, why = L.daily_ready(target)
    if not ok:
        log.info("日线还没补到 %s：%s。等起涨预测补完，下次触发再看", target, why)
        return 0 if a.if_needed else 1
    STATE.mkdir(parents=True, exist_ok=True)
    st = {} if a.skip_refresh else refresh(target)
    t, out, ctx = screen(target)
    f = ARCH / target[:7] / f"model4_{target.replace('-', '')}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(f, index=False, encoding="utf-8-sig")
    log.info("清单：入选 %d 只，存 %s", int(is_main(out).sum()), f.relative_to(ROOT))
    late = ""
    send_at = bj(target, SEND_AT)
    now = L.now_bj()
    if now - send_at > dt.timedelta(minutes=30):
        late = f"补发于 {now:%m-%d %H:%M}（北京），本该 {send_at:%m-%d %H:%M}，当时电脑没开或数据没到。"
    subj, html = build_mail(target, t, out, ctx, st, late)
    (STATE / "last_mail.html").write_text(html, encoding="utf-8")
    if a.dry or skip_mail():
        log.info("试跑 / SKIP_MAIL：不发信。预览 state/model4/last_mail.html。标题：%s", subj)
        return 0
    if a.if_needed and now < send_at:
        wait = (send_at - now).total_seconds()
        log.info("等到 %s 发信（%.0f 秒）", send_at.strftime("%H:%M"), wait)
        time.sleep(wait)
    send(subj, html, xlsx(target, out), target)
    sent_path(target).write_text(json.dumps({"date": target, "at": L.now_bj().isoformat(timespec="seconds"),
                                             "subject": subj, "refresh": st}, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    log.info("已发信：%s", subj)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--if-needed", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--force", action="store_true", help="目标日发过也再发一封")
    ap.add_argument("--skip-refresh", action="store_true", help="不补数据，直接用现有的判（调试用）")
    ap.add_argument("--target", default="")
    a = ap.parse_args()
    try:
        with L.file_lock("model4", timeout=5, max_age=3 * 3600):
            return run(a)
    except L.LockBusy as e:
        log.info("另一个选股模型4 在跑（%s），退出", e)
        return 0
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        log.error("出错：\n%s", tb)
        target = a.target or L.target_date("breakout")
        mark = STATE / f"alert_{target}.json"
        if not a.dry and not mark.exists():
            try:
                from mailer import send_alert
                send_alert(f"选股模型4 {target} 没出清单：\n\n{tb[-1500:]}", subject="[选股模型4] 出错")
                STATE.mkdir(parents=True, exist_ok=True)
                mark.write_text(json.dumps({"date": target}), encoding="utf-8")
            except Exception:  # noqa: BLE001
                log.exception("告警邮件也没发出去")
        return 1


if __name__ == "__main__":
    sys.exit(main())
