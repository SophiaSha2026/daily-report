"""
状态汇总：一次 HTTP 调用回答「今天这套东西到底跑没跑、有没有出事」。

设计动机
--------
2026-09-07 到 09-11，本地 push 连续失败五个交易日，没有任何人发现，
因为唯一的信号是日志里一行 warning。同期本地和云端各发各的邮件，
用户每天收到两封也没意识到是故障。

结论：**失败必须有一个能被界面查询的对象**，不能只写日志。
所以这里把四类信号收在一起，任何一条不正常，总览页就亮红：

    流程   今天各条线跑完没有（读各自的 run_meta.json）
    同步   上次 push 成没成（读 state/push_status.json）+ 本地和远端差几个 commit
    排期   计划任务是启用还是停用、上次跑的结果
    面板   两个面板各自是哪一天的

所有读取都必须容错：state/ 整个不存在也要能出页面，自测不许依赖 state/。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import datetime as dt
import threading
from pathlib import Path
from bjtime import BJ, last_closed, now_bj  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent

# 各条线的完成标记文件，和 local_run.py 的 FLOWS 保持一致。
# 这里重复一份而不是 import，是因为 GUI 不该因为 local_run 的依赖
# （akshare 之类）而起不来。字段少，漂了也一眼看得出来。
LINES = [
    # system 字段决定总览页归到哪一组。2026-09-27 早盘系统归档后仓库里只剩
    # 晚间系统这一个，别再加第二个。
    #
    # sent 字段回答的是另一个问题：「跑完了」不等于「发出去了」。
    # 两条线的 run_meta 都在扫描阶段就落盘，发信是下一个子进程，而「没发信
    # 也 return 0」的分支哪条线都有（教训 27）。以前界面对「run_meta 是今天、
    # 邮件没出去」的日子一律绿灯，用户看不出和正常日子的区别。
    #   ("exists", 模板) 文件存在就算发过，{d} 填目标日
    {"key": "breakout", "name": "起涨预测", "system": "晚间系统",
     "meta": "out_breakout/run_meta.json", "panel": "out_breakout/panel.html",
     "due": "17:00 后，最晚次日 08:30", "task": "DailyReport-Local-Evening",
     "sent": ("exists", "state/sent/breakout_{d}.json")},
    {"key": "pullback", "name": "长期调整突破", "system": "晚间系统",
     "meta": "out_pullback/run_meta.json", "panel": "out_pullback/panel.html",
     "due": "17:58，最晚次日 08:30", "task": "DailyReport-Local-Pullback",
     "sent": ("exists", "state/sent/pullback_{d}.json")},
]

# 和 local_run.SENT_REQUIRED 是同一张表的两份副本（理由同 LINES：控制台
# 不该因为 local_run 的依赖起不来）。漂了的话总览页和计划任务对「跑完了」
# 的判断会分家：一边绿灯一边还在重跑。selftest_gui 钉住两边相等。
SENT_REQUIRED = {"breakout", "pullback"}

# fail-open 的分支留下的错误对象：研究性步骤挂掉时把异常写进 run_meta 就继续
# 往下走（不该阻断业务），于是退出码 0、日期也对，总览页一路绿灯。失败必须有
# 一个能被界面查询的对象（教训 16）。run_meta 里带这个键就显示在那一行上；
# 两条晚间线目前都不写（失败直接非 0 退出）。归档前学习线用的
# panel_error / shadow_error 2026-09-27 删掉。
ERR_KEYS = ("error",)


def _utc_to_bj(s: str) -> str:
    """'2026-09-28 09:40'（UTC）-> '09-28 17:40'（北京）。认不出来就原样返回。"""
    try:
        t = dt.datetime.strptime(str(s), "%Y-%m-%d %H:%M") + dt.timedelta(hours=8)
        return t.strftime("%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(s or "")


def _mdhm(iso: str) -> str:
    """'2026-09-27T18:22:28+08:00' -> '09-27 18:22'。认不出来就原样返回。"""
    s = str(iso or "")
    if len(s) >= 16 and s[4] == "-" and s[10] in "T ":
        return f"{s[5:10]} {s[11:16]}"
    return s


def _json(rel: str) -> dict:
    try:
        return json.loads((ROOT / rel).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _git(*args: str) -> str:
    try:
        # GIT_OPTIONAL_LOCKS=0 是 git 给后台轮询准备的开关。总览页每 5 秒跑一次
        # `git status --porcelain`，而 status 每次都会创建 .git/index.lock
        # （3000 文件的仓库持锁约 20ms，实测 20/20 次命中；带上这个环境变量后
        # 0/20）。流程那边的 `git add` 撞上就 rc=128，产物推不上去。
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           timeout=15,
                           env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
        return (r.stdout or "").strip()
    except Exception:  # noqa: BLE001
        return ""


# 查计划任务要起一个 powershell.exe，约 0.5 秒。总览页每 5 秒刷一次，
# 每次都付这个代价不值，缓存 10 秒。
_task_cache: dict = {"at": 0.0, "data": {}}
_task_lock = threading.Lock()


def scheduled_tasks(force: bool = False) -> dict:
    """查 DailyReport-* 计划任务的启用状态和上次运行结果。

    用 PowerShell 出 JSON 而不是 schtasks：schtasks 的 LIST 输出字段名
    跟着系统显示语言走，中文系统上解析出来的键和英文系统对不上。
    """
    with _task_lock:
        if (not force and _task_cache["data"]
                and time.time() - _task_cache["at"] < 10):
            return _task_cache["data"]
    ps = (
        "$ErrorActionPreference='SilentlyContinue';"
        "Get-ScheduledTask -TaskName 'DailyReport-*' | ForEach-Object {"
        "  $i = $_ | Get-ScheduledTaskInfo;"
        "  [pscustomobject]@{"
        "    name=$_.TaskName; state=[string]$_.State;"
        # 年份的过滤放在这一侧：1999-11-30 的哨兵是本机时间，在这里判最直接。
        # 时刻一律转成 UTC 再出来，Python 那边换成北京时间（界面只用北京时间；
        # 以前印的是 Windows 报的本机美东时间，排期页要人自己加 12 小时）。
        "    last=if($i.LastRunTime -and $i.LastRunTime.Year -ge 2000)"
        "{$i.LastRunTime.ToUniversalTime().ToString('yyyy-MM-dd HH:mm')}else{''};"
        "    rc=$i.LastTaskResult;"
        "    next=if($i.NextRunTime)"
        "{$i.NextRunTime.ToUniversalTime().ToString('yyyy-MM-dd HH:mm')}else{''}"
        "  } } | ConvertTo-Json -Compress"
    )
    out = {}
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive",
                            "-Command", ps],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=25,
                           creationflags=getattr(subprocess,
                                                 "CREATE_NO_WINDOW", 0))
        data = json.loads((r.stdout or "").strip() or "[]")
        if isinstance(data, dict):
            data = [data]
        for d in data:
            # 从没跑过的任务，Windows 返回两个哨兵值而不是空：
            #   LastRunTime   = 1999-11-30 00:00（本机 208 个任务实测 80 个，
            #                   和 rc 哨兵 80/80 完全重合）
            #   LastTaskResult= 267011 = 0x41303 SCHED_S_TASK_HAS_NOT_RUN
            # 照原样显示就成了「11-30 00:00 / 错误码 267011」，看着像出过错。
            #
            # 只能按 rc 判，不能按 last 的 "11-30" 前缀判：上面的格式串里没有
            # 年份，真的 11 月 30 日跑过（"11-30 18:07"）也是这个前缀，
            # 会被一起清空，排期页从当天一直到 12-01 都显示「没跑过却成功」。
            if d.get("rc") == 267011:
                d["rc"] = None
                d["never"] = True
                d["last"] = ""
            d["last"] = _utc_to_bj(d.get("last", ""))
            d["next"] = _utc_to_bj(d.get("next", ""))
        out = {d["name"]: d for d in data}
    except Exception:  # noqa: BLE001
        out = {}
    with _task_lock:
        _task_cache.update(at=time.time(), data=out)
    return out


# ---------------------------------------------------------------------
#  计划任务面板（2026-10-15 用户：要能便捷地管理和查看计划任务的状态）
#
# 以前计划任务散在两处：启停按钮在「修」组最底下，状态表折叠在「排期」里，首页看不到。
# 现在一个区块：应该有哪些任务（从 tools/setup_tasks.ps1 的 $defs 读，脚本是唯一定义）、
# Windows 上实际注册了哪些、每个的状态 / 上次 / 结果 / 下次、最近几次敲门各是什么结果
# （读 tools/local_flow_<线>.log，run_local.cmd 每次敲门写一段），以及一句健康判断。
# 首页那颗灯读 headline。
# ---------------------------------------------------------------------
TASK_PREFIX = "DailyReport-Local-"
# Windows 计划任务的结果码里「不是失败」的几个：0 成功、267009 正在运行、
# 2147946720（0x800710E0）实例已在跑被忽略（IgnoreNew，正常）
TASK_RC_OK = {0, 267009, 2147946720}


def expected_tasks() -> list[dict]:
    """tools/setup_tasks.ps1 里 $defs 定义的任务：[{name, flow, desc}]。读不到返回空。"""
    try:
        src = (ROOT / "tools" / "setup_tasks.ps1").read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return []
    body = src.split("$defs = @{", 1)[-1]
    out = []
    for m in re.finditer(r'^\s{4}(\w+) = @\{(.*?)^\s{4}\}', body, re.S | re.M):
        flow = re.search(r'Flow = "(\w+)"', m.group(2))
        desc = re.search(r'Desc = "([^"]*)"', m.group(2))
        out.append({"name": TASK_PREFIX + m.group(1), "flow": flow.group(1) if flow else "",
                    "desc": desc.group(1) if desc else ""})
    return out


def task_history(flow: str, n: int = 8) -> list[dict]:
    """最近 n 次敲门：[{at, rc, kind, text}]，新的在前。kind = skip / ran / failed / running。

    run_local.cmd 每次写「[时刻] === run_local <线> ===」开头、「... exit=N ===」结尾的一段；
    里面有「跳过」的是秒退的敲门，有「本地全流程」的是真跑了一次。
    """
    p = ROOT / "tools" / f"local_flow_{flow}.log"
    if not flow or not p.exists():
        return []
    try:
        txt = p.read_text(encoding="utf-8", errors="replace")[-200_000:]
    except Exception:  # noqa: BLE001
        return []
    out = []
    for b in re.split(r"\n(?=\[[\d\-T:]+\] === run_local \w+ ===)", txt):
        m = re.match(r"\[([\d\-T:]+)\] === run_local \w+ ===", b.strip())
        if not m:
            continue
        e = re.search(r"=== run_local \w+ exit=(\d+) ===", b)
        rc = int(e.group(1)) if e else None
        sk = re.search(r"跳过[：:]?\s*(.*)$|，跳过|跳过", b, re.M)
        if rc is None:
            kind, text = "running", "在跑（或被打断）"
        elif rc != 0:
            kind, text = "failed", f"退出码 {rc}"
        elif "本地全流程" in b:
            kind, text = "ran", "跑完"
        elif flow in ("sync", "events") and not sk:
            kind, text = "ran", {"sync": "同步完", "events": "存完"}[flow]
        elif sk:
            line = next((ln for ln in b.splitlines() if "跳过" in ln), "")
            # 「08:30:03 起涨预测：目标日 2026-10-14 已经跑完，跳过」-> 「目标日 10-14 已经跑完」
            line = re.sub(r"^\S+\s+", "", line).split("：", 1)[-1]
            line = re.sub(r"20\d\d-", "", line.replace("，跳过", "").replace("跳过", "")).strip(" ，")
            kind, text = "skip", line[:30] or "跳过"
        else:
            kind, text = "skip", "没到时刻"
        out.append({"at": m.group(1)[5:16].replace("T", " "), "rc": rc, "kind": kind, "text": text})
    return out[::-1][:n]


def _sync_stale_min() -> int | None:
    """同步任务最近一次成功（exit=0）到现在多少分钟；没有同步日志就 None（不判）。"""
    p = ROOT / "tools" / "local_flow_sync.log"
    if not p.exists():
        return None
    try:
        txt = p.read_text(encoding="utf-8", errors="replace")[-100_000:]
        ts = re.findall(r"\[([\d\-T:]+)\] === run_local sync exit=0 ===", txt)
        if not ts:
            return None
        at = dt.datetime.fromisoformat(ts[-1]).replace(tzinfo=BJ)     # run_local.cmd 写的是北京时间
        return int((now_bj() - at).total_seconds() // 60)
    except Exception:  # noqa: BLE001
        return None


def tasks_panel() -> dict:
    """计划任务区块的全部数据 + 一句 headline（首页那颗灯）。"""
    reg = scheduled_tasks()
    exp = expected_tasks()
    names = [e["name"] for e in exp]
    L = _local_run()
    rows = []
    for e in exp + [{"name": k, "flow": "", "desc": "不在 tools/setup_tasks.ps1 里"}
                    for k in sorted(reg) if k not in names]:
        t = reg.get(e["name"])
        r = {**e, "registered": bool(t), "state": (t or {}).get("state", ""),
             "last": (t or {}).get("last", ""), "next": (t or {}).get("next", ""),
             "rc": (t or {}).get("rc"), "never": bool((t or {}).get("never")),
             "history": task_history(e["flow"])}
        done = [h for h in r["history"] if h["kind"] != "running"]
        off = (getattr(L, "STOPPED", {}) or {}).get(e["flow"], "") if L else ""
        if off and not t:
            r["health"], r["why"] = "ok", f"{off} 起停用，已注销"
        elif not t:
            r["health"], r["why"] = "bad", "没注册（跑 tools/setup_tasks.ps1）"
        elif r["state"] == "Disabled":
            r["health"], r["why"] = "warn", "已停用，不会自动跑"
        elif r["rc"] is not None and r["rc"] not in TASK_RC_OK:
            r["health"], r["why"] = "bad", f"上次结果码 {r['rc']}"
        elif done and done[0]["kind"] == "failed":
            # 看最近一次「跑完的」敲门：最新那次还在跑时，前一次的失败不能被它盖住
            r["health"], r["why"] = "bad", f"上次敲门失败（{done[0]['text']}）"
        elif not r["next"] and r["state"] != "Running":
            r["health"], r["why"] = "warn", "没有下次运行时间"
        else:
            r["health"], r["why"] = "ok", ""
        rows.append(r)
    bad = [r for r in rows if r["health"] != "ok"]
    if not rows:
        head = "查不到计划任务"
    elif not bad:
        head = f"{len(rows)} 个计划任务正常"
    else:
        head = "计划任务：" + "；".join(f"{r['name'].replace(TASK_PREFIX, '')} {r['why']}" for r in bad[:2])
    return {"head": head, "ok": bool(rows) and not bad, "rows": rows}


# 总览页每 5 秒刷一次，但 git fetch 是要打网络的，不该跟着刷。
# ahead/behind 本身是本地计算，快，每次都算。
_fetch_at = {"t": 0.0}


def sync_status() -> dict:
    """仓库同步状况。这是 09-07 那次失联唯一能提前发现的地方。"""
    push = _json("state/push_status.json")
    if time.time() - _fetch_at["t"] > 60:
        _git("fetch", "-q", "origin", "main")
        _fetch_at["t"] = time.time()
    ahead = _git("rev-list", "--count", "origin/main..main")
    behind = _git("rev-list", "--count", "main..origin/main")
    dirty = _git("status", "--porcelain")
    # index.lock 也算卡住：被 taskkill /F 打断的 git 会把它留下，之后每一次
    # add/commit 都 rc=128，而流程日志只会说「没有需要提交的产物」。
    stuck = [d for d in ("rebase-merge", "rebase-apply", "MERGE_HEAD",
                         "CHERRY_PICK_HEAD", "index.lock")
             if (ROOT / ".git" / d).exists()]

    problems = []
    if push and not push.get("ok"):
        problems.append(f"上次推送失败：{(push.get('detail') or '')[:120]}")
    # 断网检测（2026-10-09 断网 30 小时，界面照样显「推送正常」，AI 复盘抓到的）。
    # 2026-10-11 第一版拿 push_status 的时间判陈旧，是错的：push_status 只有流程推送时才写，
    # 同步任务只拉不推，白天没有流程时超过 90 分钟必然误报（10-15 首页整天红着「推送失败」）。
    # 现在看同步任务最近一次成功的时间：它全天每 30 分钟一次，90 分钟没成功一次才是真的连不上
    stale_min = _sync_stale_min()
    if stale_min is not None and stale_min > 90:
        problems.append(f"同步任务 {stale_min // 60} 小时 {stale_min % 60} 分没成功过（常见原因是断网或机器睡着）")
    if ahead.isdigit() and int(ahead) > 0:
        problems.append(f"本地有 {ahead} 个 commit 没推上去")
    if behind.isdigit() and int(behind) > 0:
        problems.append(f"远端有 {behind} 个 commit 没拉下来")
    if stuck:
        problems.append(f"仓库卡在 {'/'.join(stuck)} 中间状态，"
                        f"下次推送/同步会自动清理（也可以点「重试推送」）")
    return {
        "ok": not problems,
        "problems": problems,
        "ahead": ahead or "?", "behind": behind or "?",
        "dirty": len([x for x in dirty.splitlines() if x.strip()]),
        # push_status 的 at 是北京时间的 ISO 串（local_run 写），界面只印「月-日 时:分」
        "last_push": _mdhm(push.get("at", "")),
        # 同步一直没成功也算不正常：首页那颗「推送正常」的绿点读的就是这个字段
        "last_push_ok": (push.get("ok") if push else None) and not (stale_min is not None and stale_min > 90),
        "sync_stale_min": stale_min,
        "last_push_msg": push.get("msg", ""),
    }


# 交易日历：只读 local_run 落盘的缓存 state/trade_dates.json，**绝不在
# 控制台进程里 import akshare**。2026-09-15 实测：/api/status 被两个线程
# 同时打，两边同时 import akshare -> py_mini_racer 的 V8 进程级 FATAL
# （Check failed: !IsConfigurablePoolInitialized()），整个控制台直接没了，
# 历史教训 19 的翻版。缓存没有就按周一到周五（fail-open）。
_td_cache: dict = {"at": 0.0, "s": set()}
_td_lock = threading.Lock()


def _trade_dates() -> set:
    with _td_lock:
        if time.time() - _td_cache["at"] <= 600:
            return _td_cache["s"]
        prev = _td_cache["s"]
        f = ROOT / "state" / "trade_dates.json"
        s: set = set()
        keep = False
        try:
            # 不用 f.exists() 开路：Path.exists() 会把 stat 的 OSError 吞成
            # False，而写方是 tmp + os.replace（datasource.trade_dates），
            # Windows 上换名那一瞬间读方拿到的正是 OSError。于是「文件其实在」
            # 被当成「文件没有」，空集压 10 分钟，这 10 分钟里控制台按
            # 「周一到周五」算目标日，节假日前后就和调度器对不上。
            raw = f.read_text(encoding="utf-8")
            try:
                fresh = time.time() - f.stat().st_mtime < 14 * 86400
            except OSError:
                fresh = True        # 内容都读出来了，问不出修改时刻就当它新
            if fresh:
                s = set(json.loads(raw))
        except FileNotFoundError:
            pass                    # 真没有这个文件：合法降级，不是故障
        except Exception:  # noqa: BLE001
            keep = True             # 读到半截 JSON / 读不出来：别盖掉好结果
        if s:
            _td_cache.update(at=time.time(), s=s)
        else:
            # 空集只压 60 秒（读一个 123KB 的文件几乎不要钱），不是 10 分钟。
            _td_cache.update(at=time.time() - 540, s=prev if keep else set())
        return _td_cache["s"]


def target_date(key: str) -> str:
    """这条线该产出哪一天。判定只有 bjtime.last_closed 一份；控制台只读日历缓存文件
    （不能 import akshare，教训 19）。key 留着，调用方按线问。"""
    return last_closed(_trade_dates(), now_bj())


def _sent_ok(ln: dict, d: str) -> bool | None:
    """目标日这条线的邮件真发出去了没有。不发信的线返回 None。

    证据只认 state/sent/<线>_<目标日>.json（local_run.push_marker 在子进程落了
    mail_sent.json 之后才写；试跑的 dry 分支不写，所以它同时也是「不是试跑」
    的证据）。
    run_meta 一律更早落盘，拿它当发信证据就是教训 27 那条「退出码 0 不等于
    做了事」的界面版。
    """
    spec = ln.get("sent")
    if not spec:
        return None
    kind, rel = spec
    if kind == "json":
        return _json(rel).get("date") == d
    return (ROOT / rel.format(d=d)).exists()


def line_status(tasks: dict) -> list[dict]:
    out = []
    L = _local_run()
    for ln in LINES:
        meta = _json(ln["meta"])
        d = target_date(ln["key"])
        sent = _sent_ok(ln, d)
        # 「跑完了」必须和计划任务用同一个函数判：以前这里只比日期，
        # 真跑完之后再点一次试跑，run_meta 被标成 dry，控制台说「已跑完」
        # 而计划任务下一次敲门就整条重跑重发。目标日由这里算好传进去
        # （local_run.target_date 会 import akshare，教训 19）。
        dry = bool(meta.get("dry")) and meta.get("date") == d
        done = meta.get("date") == d and not meta.get("dry")
        # local_run 起不来时的兜底也要带上 sent 那道门，否则「送信挂了」
        # 的那天两条路一条红一条绿，而界面显示的是哪一条全看 import 成没成。
        if done and ln["key"] in SENT_REQUIRED:
            done = bool(sent)
        if L:
            try:
                done = bool(L.done_for(ln["key"], d))
            except Exception:  # noqa: BLE001
                pass
        err = next((f"{k}: {meta[k]}"[:160] for k in ERR_KEYS if meta.get(k)), "")
        panel = ROOT / ln["panel"]
        try:
            pdate = _json(ln["meta"]).get("date") or ""
            # 面板文件时间也按北京时间印（以前是本机美东时间，和页面其它时间不是一个口径）
            pmtime = (dt.datetime.fromtimestamp(panel.stat().st_mtime, tz=BJ)
                      .strftime("%m-%d %H:%M")) if panel.exists() else ""
        except Exception:  # noqa: BLE001
            pdate, pmtime = "", ""
        t = tasks.get(ln["task"] or "", {})
        since = (getattr(L, "START", {}) or {}).get(ln["key"], "") if L else ""
        out.append({
            "key": ln["key"], "name": ln["name"], "due": ln["due"],
            "system": ln["system"], "since": since,
            "before_start": bool(since) and d < since,
            "done": done, "dry": dry, "sent": sent, "error": err,
            "date": meta.get("date", ""), "target": d,
            # 起涨预测的 run_meta 记的是 n_a（清单 A 只数），长期调整突破记 n
            "n": meta.get("n", meta.get("n_a")), "panel_date": pdate, "panel_mtime": pmtime,
            "task": ln["task"], "task_state": t.get("state", ""),
            "task_last": t.get("last", ""), "task_rc": t.get("rc"),
            "task_next": t.get("next", ""),
        })
    return out


def breakout_model() -> dict:
    """起涨预测的模型状态。晚间系统的自学习是否在正常转，看这个。

    不 import breakout.daily（那会连带拉起 lightgbm/pandas，控制台就起不来了），
    直接读它写的 json。字段漂了这里会返回 exists=False，界面上看得见。
    """
    f = ROOT / "state" / "breakout" / "model.json"
    if not f.exists():
        return {"exists": False}
    try:
        m = json.loads(f.read_text(encoding="utf-8"))
        age = (now_bj().date()
               - dt.date.fromisoformat(m["fit_date"])).days
        return {"exists": True, "fit_date": m["fit_date"], "age_days": age,
                "n_feats": len(m.get("feats", [])),
                "train_cut": m.get("train_cut", ""),
                "days_to_refit": max(30 - age, 0)}
    except Exception:  # noqa: BLE001
        return {"exists": False}


def breakout_perf() -> dict:
    """起涨预测邮件里印的成绩，读它的来源 out_breakout/window_grid.json（W5 行），
    和 export.STREAK_PERF 同源，界面上不再手抄数字（2026-09-16 审计 S13）。"""
    f = ROOT / "out_breakout" / "window_grid.json"
    try:
        g = json.loads(f.read_text(encoding="utf-8"))
        rows = {}
        for r in g.get("grid", []):
            if r.get("kind") == "W5" and "连续≥" in r.get("label", ""):
                k = int(r["label"].split("连续≥")[1][0])
                rows[k] = r
        return {"exists": bool(rows), "hit_all": round(100 * rows[1]["hit"], 1),
                "hit2": round(100 * rows[2]["hit"], 1), "n_all": rows[1]["n"],
                "n2": rows[2]["n"], "base": round(100 * float(g.get("base", 0)), 2),
                "days": g.get("days")}
    except Exception:  # noqa: BLE001
        return {"exists": False}


def pullback_hist() -> dict:
    """长期调整突破的历史频率（run_meta 里扫描时现算的 hist），首页和总览读它。"""
    h = (_json("out_pullback/run_meta.json").get("hist") or {})
    return {"exists": h.get("n") is not None, **h}


# 触发规则，给排期页显式列出来。时刻一律写北京时间：本机计划任务的触发器是
# 按 UTC 锚定的（tools/setup_tasks.ps1 写死 08:30Z / 09:40Z，
# StartBoundary 带偏移就不跟夏令时走），所以北京时刻是固定的，漂的是美东墙钟。
# 开跑窗口也是北京时间（local_run.FLOWS 判的就是北京时间）。
# 规则本身在 src/local_run.py（本机）和 tools/evening_check.py（云端）里，
# 这里只是把它们用人话写出来。
RULES = {
    "breakout": {
        "local_when": "手动：北京 16:00 起到次日 08:30 随时点。"
                      "自动：计划任务北京 16:30 起每 30 分钟敲（08:30Z 锚定），16:30 起没手点就跑；"
                      "机器睡着就等醒了补，登录时也敲一次",
        "target_rule": "最近一个已收盘（15:05 后）的交易日。北京 09-15 早上补跑出的是 09-14 的清单",
        "steps": "同步仓库 -> 推 claim -> 腾讯快照追加目标日日线（追加不到就不出清单）-> "
                 "重算特征（约 13 分钟）-> 打分、风险剔除 -> 市场环境 + 清单真值 -> "
                 "面板 + 发信 -> 推 sent + 产物",
        "cloud": "evening_check.yml：cron 20:30 北京 + Worker 20:45 派发。云端算不了这条线"
                 "（特征表 2.5GB 在本机，新浪源云端不通），只看 origin/main 有没有目标日的 sent 标记，"
                 "没有就发一封「本机没跑」提醒，同一天只发一次。",
    },
    "pullback": {
        "local_when": "手动：北京 16:00 起到次日 08:30 随时点（17:58 前点也要等到 17:58 才发）。"
                      "自动：计划任务北京 17:40 起每 15 分钟敲（09:40Z 锚定），17:40 起没手点就跑；"
                      "机器睡着就等醒了补，登录时也敲一次",
        "target_rule": "同起涨预测：最近一个已收盘的交易日",
        "steps": "同步仓库 -> 推 claim -> 日线补到目标日（起涨预测在补就等它）-> "
                 "扫描三段形态、核减持 / 定增（十几秒）-> 等到 17:58 -> 面板 + 发信 -> 推 sent + 产物",
        "cloud": "同一封 evening_check 提醒：20:30 北京看 origin/main 有没有目标日的 "
                 "state/sent/pullback_<日>.json，没有就在提醒里写上这条线。云端算不了（日线在本机）。",
    },
}

# --if-needed 的几道检查，顺序就是 local_run.if_needed_skip 里的顺序
IF_NEEDED = [
    "北京时间周末：两条线的窗口都跨午夜，北京周六凌晨正是补周五清单的时段，这一道实际不挡",
    "目标日在这条线上线之前（{start}）：跳过，不补上线前的日子",
    "这条线正在跑（state/lock 或进程表）：跳过",
    "目标日已经跑完（run_meta 日期 == 目标日，且有 sent 标记）：跳过",
    "不在开跑窗口：只拉一次远端，不跑",
    "还没到自动开跑时刻：只拉一次远端，等手动",
    "都通过：先拉远端再核对一次（另一台机器可能已经跑完推上去），然后开跑",
]

PRIORITY = [
    "1. 手动：控制台点按钮，开跑窗口内随时。",
    "2. 本机自动：到了自动开跑时刻还没手点，计划任务自己跑（每 15~30 分钟敲一次，机器睡着就等醒了补）。",
    "3. 云端：本机根本没跑（没开机）。两条线云端都算不了，北京 20:30 发一封提醒，开机后自动补。",
]

MANUAL_RULE = ("控制台按钮和计划任务走同一个入口、同一把锁，谁先起谁跑。手点不看开跑窗口、"
               "不看自动时刻，只看两样：已经在跑（锁）就直接退出；目标日已经发过信也直接退出"
               "（看 state/sent/<线>_<目标日>.json，确要重发就删掉它）。"
               "带「会发邮件」的按钮点了就真的发，点前会弹确认。")


def _local_run():
    try:
        import sys
        # 总览页每 5 秒调好几次，无条件 insert 会让 sys.path 一直长下去
        p = str(ROOT / "src")
        if p not in sys.path:
            sys.path.insert(0, p)
        import local_run
        return local_run
    except Exception:  # noqa: BLE001
        return None


def trigger_verdict(key: str, done: bool, target: str,
            dry: bool = False, sent: bool | None = None) -> str:
    """现在这一刻触发这条线，会发生什么。逐条复述 local_run.main 的判断。

    dry/sent 不参与 local_run 的跑/跳判断，但排期页上必须说出来：
    只试跑过的那一天，计划任务到点仍会真跑并发信；run_meta 是今天而没有
    发信记录的那一天，计划任务反而会跳过（已跑完），邮件其实没出去。
    """
    L = _local_run()
    # 周末拦截只管目标日是「今天」的线。两条线的窗口都跨午夜，北京周六
    # 00:00~08:30 正是补周五清单的时段，不能一刀切说「周末不跑」。
    if L and key in getattr(L, "FLOWS", {}) and L.weekend_skip(key):
        return "北京周末，这条线的目标日是今天，触发了也跳过"
    if L:
        try:
            other = L.running_instance(key)
            if other:
                since = str(other.get("at", ""))[11:16]
                return (f"正在跑（pid {other.get('pid')}"
                        + (f"，{since} 起" if since else "") + "），再触发直接退出")
        except Exception:  # noqa: BLE001
            pass
    off = (getattr(L, "STOPPED", {}) or {}).get(key, "") if L else ""
    if off:
        return f"{off} 起已停用，触发了也跳过（local_run.STOPPED）"
    since = (getattr(L, "START", {}) or {}).get(key, "") if L else ""
    if since and target and target < since:
        return f"{since} 起才发清单，目标日 {target} 不补，触发了也跳过"
    if done:
        s = f"目标日 {target} 已跑完，再触发直接退出"
        if sent is False:
            s += ("；但没有发信记录，这一天的邮件不是本机发的"
                  "（看 state/sent/<线>_<目标日>.json）")
        return s
    if dry:
        return (f"目标日 {target} 只试跑过，不算跑完："
                f"计划任务到点会真跑并发信")
    if L:
        try:
            if not L.in_window(key):
                lo, hi = L.FLOWS[key][2:4]
                return (f"不在开跑窗口 {lo[0]:02d}:{lo[1]:02d}-{hi[0]:02d}:{hi[1]:02d}（北京），"
                        f"计划任务只拉远端不跑；手动也不建议")
            if not L.auto_due(key):
                auto = L.FLOWS[key][4]
                return (f"手动窗口内：等你在控制台点；{auto[0]:02d}:{auto[1]:02d}（北京）"
                        f"还没点，计划任务就自动跑")
        except Exception:  # noqa: BLE001
            pass
    return "过了自动开跑时刻、目标日还没跑：计划任务下一次敲就开跑（手动也可以）"


def window_text(key: str) -> str:
    L = _local_run()
    if not L or key not in L.FLOWS:
        return "?"
    lo, hi = L.FLOWS[key][2:4]
    s = f"北京 {lo[0]:02d}:{lo[1]:02d}-{hi[0]:02d}:{hi[1]:02d}"
    return s + ("（跨午夜到次日）" if hi < lo else "")


def auto_text(key: str) -> str:
    L = _local_run()
    if not L or key not in L.FLOWS or len(L.FLOWS[key]) < 5:
        return "?"
    a = L.FLOWS[key][4]
    return f"北京 {a[0]:02d}:{a[1]:02d}"


def rules_status(lines: list[dict]) -> dict:
    now = now_bj()
    out = []
    for ln in lines:
        r = RULES.get(ln["key"], {})
        out.append({
            "key": ln["key"], "name": ln["name"], "task": ln["task"],
            "local_when": r.get("local_when", ""),
            "window": window_text(ln["key"]),
            "auto_from": auto_text(ln["key"]),
            "target_rule": r.get("target_rule", ""),
            "target": ln.get("target", ""),
            "done": ln.get("done"), "dry": ln.get("dry"), "sent": ln.get("sent"),
            "verdict": trigger_verdict(ln["key"], bool(ln.get("done")),
                               ln.get("target", ""),
                               dry=bool(ln.get("dry")), sent=ln.get("sent")),
            "steps": r.get("steps", ""),
            "cloud": r.get("cloud", ""),
        })
    L = _local_run()
    # 上线日从 local_run.START 现拼，改了那边这里跟着变（不写死日期）
    start = "、".join(f"{L.FLOWS[k][1]} {v} 起" for k, v in
                     (getattr(L, "START", {}) or {}).items() if k in L.FLOWS) if L else ""
    return {
        "now": f"北京 {now.strftime('%m-%d %H:%M')}",
        "lines": out,
        "if_needed": [x.format(start=start or "没有设上线日") for x in IF_NEEDED],
        "priority": PRIORITY,
        "manual": MANUAL_RULE,
        "worker": "Cloudflare Worker daily-report-trigger，每天 20:45 北京派发 "
                  "evening_check.yml；改它要重新 deploy。",
    }


# 云端该开着的托底 workflow（带 cron 的）。多了是没停干净，少了是托底没开。
# pages.yml 是推送触发的，不带 cron，不在这张表里。
CLOUD_FALLBACK = {
    "evening_check.yml": "晚间提醒（本地没跑起涨预测 / 长期调整突破就发邮件）",
}


def overview() -> dict:
    tasks = scheduled_tasks()
    lines = line_status(tasks)
    sync = sync_status()
    bj = now_bj()
    weekend = bj.weekday() >= 5

    # 云端哪些 workflow 在自动跑。读远端 main 上的文件而不是工作区：
    # 改完 workflow 忘了推是很容易犯的错。
    # 该开着的只有晚间提醒这一条，别的还带 cron 就是没停干净，总览页亮黄。
    cloud = _git("grep", "-c", "^  *- cron:", "origin/main",
                 "--", ".github/workflows")
    live = {}
    for x in cloud.splitlines():
        # 形如 origin/main:.github/workflows/evening_check.yml:1
        parts = x.strip().split(":")
        if len(parts) >= 3:
            live[parts[-2].rsplit("/", 1)[-1]] = int(parts[-1] or 0)
    unexpected = sorted(k for k in live if k not in CLOUD_FALLBACK)
    missing = sorted(k for k in CLOUD_FALLBACK if k not in live)
    cloud_live = [f"{k}: {v} 个 cron 还开着" for k, v in live.items()
                  if k in unexpected]

    return {
        "bj": bj.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": "一二三四五六日"[bj.weekday()],
        "weekend": weekend,
        "lines": lines,
        "sync": sync,
        "tasks": tasks,
        "cloud_cron_live": cloud_live,
        "rules": rules_status(lines),
        "cloud_fallback": {
            "on": [f"{k}：{CLOUD_FALLBACK[k]}" for k in CLOUD_FALLBACK
                   if k in live],
            "missing": [f"{k}：{CLOUD_FALLBACK[k]}" for k in missing],
            "unexpected": unexpected,
        },
        "model": breakout_model(),
        "breakout_perf": breakout_perf(),
        "pullback_hist": pullback_hist(),
        "generated": dt.datetime.now().strftime("%H:%M:%S"),
    }
