"""
子进程任务管理：启动一条流程，把它的输出实时喂给界面。

为什么是轮询而不是 SSE
----------------------
界面每秒拉一次 /api/job/<id>?from=N 取增量。SSE 看着更时髦，但它要求
连接一直挂着，而 http.server 的每个连接占一个线程，浏览器标签页一多
或者用户合上笔记本再打开，挂死的连接就攒起来了。轮询是无状态的，
断了下次接着拉，offset 自己带着。

为什么子进程必须设 PYTHONUNBUFFERED
-----------------------------------
长期调整突破扫描完要等到 17:58 才发信，中间几十分钟只有每分钟一行输出。
Python 发现 stdout 不是终端就切成块缓冲（4KB），这几行会一直卡在
缓冲区里，界面上看着就像进程死了。早盘竞价线（已归档）自旋等 09:14 时
踩过，表现是「跑起来之后半小时没动静」。

GUI 手动跑 vs 计划任务自动跑
----------------------------
这里管的是**手动**跑：进程是 GUI 的子进程，关掉 GUI 就断。自动跑归
计划任务（DailyReport-Local-*），和 GUI 无关，界面只读它们写的
tools/local_flow_<flow>.log。两边靠 local_run.py 的 --if-needed 幂等互不打架。
"""
from __future__ import annotations

import itertools
import json
import os
import re
import subprocess
import sys
import threading
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PY = sys.executable

# 界面上能点的动作。cmd 是相对 ROOT 的命令行，danger 决定按钮是不是红的。
#
# 「发信」那一列是给人看的，不是开关：真正决定发不发的是 SKIP_MAIL
# 环境变量和各流程自己的 dry 分支。写在这里是为了让人点之前就知道
# 这一下会不会有邮件飞出去。
ACTIONS: dict[str, dict] = {
    # group 详细控制台左栏的三组：跑 / 查 / 修（2026-10-11 控制台瘦身，以前是
    #       「1 晚间系统 / 2 辅助工具 / 3 检查」）。组的先后按组里最小的 no
    # no    同组内的排序键，不再印在界面上。1=跑 2=查 3=修；正式和试跑同号，
    #       按这张表里的先后排（正式在前）
    # what  一句人话，说清楚点了会发生什么。界面上只印 name 和这一句，
    #       desc 收进鼠标悬停提示
    # mail  会不会真的往外发邮件。这一列是给人看的，不是开关
    #
    # 和计划任务走同一个入口（local_run.py --flow breakout）：补当天日线、
    # 重算特征、打分、发信、推仓库，一步不少。以前这里直接调 daily.py，
    # 不补数据，2026-09-14 用户点了一下，把 09-11 的清单又发了一遍。
    "breakout": {
        "no": "1-1", "name": "起涨预测", "group": "跑",
        "cmd": ["src/local_run.py", "--flow", "breakout"],
        "mail": True, "danger": True,
        "what": "把最近一个收盘日可能要涨的股票发到你邮箱",
        "desc": "补最近一个交易日的日线 -> 重算特征（约 13 分钟）-> 打分 -> "
                "剔掉 ST、有减持、有解禁、有增发的 -> 清单 A（接近起涨）和 "
                "清单 B（可能见顶）-> 面板 + 邮件。收盘后到次日开盘前都能跑，"
                "结果一样。已经在跑、或目标日已经跑完并发过信，都直接退出。",
    },
    "breakout_dry": {
        "no": "1-1", "name": "起涨预测（试跑）", "group": "跑",
        "cmd": ["src/local_run.py", "--flow", "breakout", "--dry"],
        "mail": False, "danger": False,
        "what": "跑一遍看看会选出哪些股票，不发邮件",
        "desc": "和上面一样，但不发信、不上传。",
    },
    "bk_refit": {
        "no": "1-4", "name": "模型自学", "group": "跑",
        "cmd": ["src/breakout/daily.py", "--stage", "refit"],
        "mail": False, "danger": False, "hidden": True,
        "what": "用最新数据重新训练起涨预测的模型",
        "desc": "平时不用点：每天跑的时候发现模型超过 30 天会自己重训。"
                "这里是「我现在就想让它重学一遍」的入口。约 5 分钟。",
    },
    "pullback": {
        "no": "1-2", "name": "长期调整突破", "group": "跑",
        "cmd": ["src/local_run.py", "--flow", "pullback"],
        "mail": True, "danger": True,
        "what": "横盘、首阳、缩量调整之后二次进攻的股票，17:58 发到你邮箱",
        "desc": "日线补到最近一个收盘日（起涨预测在补就等它）-> 全市场扫三段形态（几秒）-> "
                "北京 17:58 发邮件（17:58 前点也等到 17:58，过了就立即发）。"
                "三年回测平均每月一两次，空榜是常态，空榜也发信写明。"
                "目标日已经发过信直接退出，不会重发。",
    },
    "pullback_dry": {
        "no": "1-2", "name": "长期调整突破（试跑）", "group": "跑",
        "cmd": ["src/local_run.py", "--flow", "pullback", "--dry"],
        "mail": False, "danger": False,
        "what": "扫一遍看看今天有没有，不发邮件、不等 17:58",
        "desc": "和上面一样，但不发信、不上传，面板照样生成。",
    },
    "model4": {
        "no": "1-3", "name": "选股模型4", "group": "跑",
        "cmd": ["src/model4_daily.py"],
        "mail": True, "danger": True,
        "what": "低位价值筹码突破：按模型4 筛全市场，清单发到你邮箱",
        "desc": "日线补到最近一个收盘日才跑 -> 补筹码 / 指数 / 十大流通股东 / 财报 -> 全市场判一遍 -> "
                "邮件（入选、新进移出、差一条、Excel 附件）。约 3 分钟，点了立即发，不等 18:30。"
                "目标日已经发过信直接退出，不会重发。",
    },
    "model4_dry": {
        "no": "1-3", "name": "选股模型4（试跑）", "group": "跑",
        "cmd": ["src/model4_daily.py", "--dry"],
        "mail": False, "danger": False,
        "what": "筛一遍看看今天选出哪些，不发邮件",
        "desc": "和上面一样，但不发信，预览在首页「选股模型4面板」。",
    },
    "pullback_backtest": {
        "no": "1-8", "name": "长期调整突破·回看三年", "group": "跑",
        "cmd": ["src/pullback_backtest.py", "--grid"],
        "mail": False, "danger": False,
        "what": "按现在的规则把三年全市场扫一遍：多久出一次、卡在哪一步",
        "desc": "和每天发的清单用同一个判定函数。另外把几个阈值各拧一格"
                "（横盘振幅、调整天数、第二根的涨幅要求……）对比频率。约半分钟，只读。",
    },
    # 这个按钮以前走 --stage sina，而那是**首次回填**的断点续传：
    # done_sina.json 里已完成的票一根都不拉（2026-09-16 实测 5515/5548 已
    # done），点了退出码 0、日志「日线合并完成」，一根新 K 线都没有，
    # 用户在「日线只到 X」的时候点它纯属白等（教训 22 的同一处）。
    # 每日增量是 --stage update，和计划任务、两条晚间线走的是同一条。
    "bk_backfill": {
        "no": "1-5", "name": "补数据", "group": "跑",
        "cmd": ["src/breakout/backfill.py", "--stage", "update"],
        "mail": False, "danger": False,
        "what": "把最近一个收盘日的日线追加进去，两条晚间线都要用",
        "desc": "腾讯快照追加目标日那一根，秒级；昨收对不上的票整段重拉；"
                "缺不止一个交易日会自动改走全量刷新（约 70 分钟）。"
                "从没回填过请先点「全量回填」。",
    },
    "bk_refresh": {
        "no": "1-6", "name": "全量回填", "group": "跑",
        "cmd": ["src/breakout/backfill.py", "--stage", "refresh"],
        "mail": False, "danger": False,
        "what": "重新下载全市场三年日线",
        "desc": "首次回填或数据坏了才用，约 70 分钟。中断了再点会接着跑。",
    },
    "bk_build": {
        "no": "1-7", "name": "算特征", "group": "跑",
        "cmd": ["src/breakout/build.py"],
        "mail": False, "danger": False,
        "what": "把日线算成起涨预测模型能用的数据",
        "desc": "筹码分布、量价指标、股东人数等，再按当天全市场排名归一。"
                "约 13 分钟，产出 426 万行 x 87 个指标。",
    },
    # 2026-10-13：「AI 分析一只股票」按钮删掉，升级成 AI 讨论窗口（/chat，src/ai_chat.py），
    # 首页「AI 讨论」进去，第一轮就是原来那次分析。tools/ai_analyze.py 留着给命令行和讨论备材料。
    "ai_cli_update": {
        "no": "3-8", "name": "更新 Claude 命令行", "group": "修",
        "cmd": ["src/ai_usage.py", "--update"],
        "mail": False, "danger": False,
        "what": "把本机的 claude 命令行升到最新，顺便重新识别能用的模型和推理等级",
        "desc": "AI 讨论窗口的模型下拉框读本机 claude 本体里的模型表，升级后新模型自动出现。几十秒。",
    },
    "learn_now": {
        "no": "1-5", "name": "现在重学", "group": "跑",
        "cmd": ["tools/refit_chain.py", "--with-refit"],
        "mail": False, "danger": False, "hidden": True,
        "what": "用最新数据重训起涨预测的模型，再重算邮件里的准确率和板块系数",
        "desc": "不在按钮栏显示，由「学习」卡片里的「现在重学」触发。重训（含验收）-> 月度重估链，约 20 分钟。",
    },
    "ai_apply": {
        "no": "3-9", "name": "落地 AI 提案", "group": "修",
        "cmd": ["tools/ai_review.py", "--apply"], "arg": "proposal",
        "mail": False, "danger": False, "hidden": True,
        "what": "用户批准一个 AI 提案后，把它落地（参数走白名单再跑月度重估；带改动的代码提案改文件、"
                "跑三条自测 + pyflakes、不过就撤回、过了本地提交；不带改动的只记待办）",
        "desc": "不在按钮栏显示，由「学习」卡片或 AI 讨论窗口里提案旁边的「批准」触发。",
    },
    "bk_arena": {
        "no": "2-4", "name": "比模型", "group": "查",
        "cmd": ["src/breakout/arena.py"],
        "mail": False, "danger": False,
        "what": "试几种模型，看哪个预测得准",
        "desc": "线性模型 / 树模型 / 序列模型在 2025-03..12 上比（2026-09-12 的旧协议，"
                "结论是树模型，生产在用）。新实验走 src/breakout/evalkit.py 的开发集协议。"
                "读不到封存的那 9 个月数据。约 25 分钟。",
    },
    "refresh_meta": {
        "no": "3-1", "name": "更新股票名单", "group": "修",
        "cmd": ["src/refresh_meta.py"], "mail": False, "danger": False,
        "what": "重新下载全市场股票代码表",
        "desc": "新股上市后补进来。每周一次就够。",
    },
    "sync": {
        "no": "3-2", "name": "同步远端产物", "group": "修",
        "cmd": ["src/local_run.py", "--sync"],
        "mail": False, "danger": False,
        "what": "把 GitHub 上的最新产物拉到本机",
        "desc": "计划任务每 30 分钟会自动拉一次，这里是手动入口。几秒钟。",
    },
    "build_site": {
        "no": "3-3", "name": "重建网页", "group": "修",
        "cmd": ["src/build_site.py"], "mail": False, "danger": False,
        "what": "把两个面板打包成网站目录（本机预览用）",
        "desc": "手机上看的网站由 GitHub 在每次推送后自动发布，平时不用点。",
    },
    "bk_chain": {
        "no": "1-3", "name": "月度重估", "group": "跑",
        "cmd": ["tools/refit_chain.py"],
        "mail": False, "danger": False, "hidden": True,
        "what": "重算邮件里印的准确率、板块系数和分数分档",
        "desc": "逐月滚动成绩表 -> 收缩板块系数 -> 分数分档 -> 改写邮件常量 -> 按板块命中率 -> 自测，"
                "约 15 分钟。模型到期那天流程会自己跑；手改了 state/breakout/overrides.json "
                "之后点一次。",
    },
    "selftest_breakout": {
        "no": "2-1", "name": "检查起涨预测", "group": "查",
        "cmd": ["src/selftest_breakout.py"], "mail": False, "danger": False,
        "what": "确认起涨预测没被改坏，特别是没偷看未来数据",
        "desc": "筹码算法的六条数学性质、涨跌标注、偷看未来检测、"
                "当天排名是否抹掉了大盘涨跌。",
    },
    "selftest_pullback": {
        "no": "2-2", "name": "检查长期调整突破", "group": "查",
        "cmd": ["src/selftest_pullback.py"], "mail": False, "danger": False,
        "what": "确认长期调整突破的每条规则都还在起作用",
        "desc": "每条准入规则各一个用例（横盘、首阳、调整、二次进攻、股本跳变）"
                "+ 产物和发信接线，条数在自测输出里。",
    },
    "probe": {
        "no": "2-3", "name": "检查数据源", "group": "查",
        "cmd": ["tools/probe.py"], "mail": False, "danger": False,
        "what": "看看行情数据下载得通不通",
        "desc": "逐个探测数据源。东方财富连不上不影响出榜，只是慢一点。",
    },
}


# 按钮 -> 它会和哪几条线抢文件。那几条线在跑时这些按钮被拒。
# 补数据 / 全量回填会重写 data/breakout/daily.parquet，两条晚间线都在读它
# （写锁在 backfill 里，这里是让人点之前就知道「它会自己做这一步」）。
CONFLICTS = {"bk_backfill": ("breakout", "pullback"),
             "bk_refresh": ("breakout", "pullback"),
             "bk_build": ("breakout",), "bk_refit": ("breakout",),
             "bk_chain": ("breakout",), "learn_now": ("breakout",), "ai_apply": ("breakout",)}
FLOW_NAMES = {"breakout": "起涨预测", "pullback": "长期调整突破"}


def _flow_of(key: str) -> str:
    """这个按钮起的是哪条线（`local_run.py --flow X`），不是就返回空串。"""
    cmd = ACTIONS.get(key, {}).get("cmd", [])
    if len(cmd) >= 3 and cmd[0] == "src/local_run.py" and cmd[1] == "--flow":
        return cmd[2]
    return ""

_seq = itertools.count(1)


class Job:
    """一次运行。输出攒在内存里，界面按 offset 拉增量。"""

    def __init__(self, key: str, args: list[str] | None = None) -> None:
        act = ACTIONS[key]
        self.id = f"j{next(_seq)}"
        self.key = key
        self.args = list(args or [])
        self.name = act["name"] + (f"（{' '.join(self.args)}）" if self.args else "")
        self.started = dt.datetime.now()
        self.finished: dt.datetime | None = None
        self.rc: int | None = None
        self.lines: list[str] = []
        self._lock = threading.Lock()

        env = {
            **os.environ,
            # 见模块 docstring：不设这两个，自旋等待期间界面上看着像死了
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
        }
        self.proc = subprocess.Popen(
            [PY, *act["cmd"], *self.args], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for ln in self.proc.stdout:
            with self._lock:
                self.lines.append(ln.rstrip("\n"))
                # 跑一整条线大约几百行，10000 行的上限只在出错刷屏时
                # 才会碰到。砍头保尾：出问题时最后那几行才是有用的。
                if len(self.lines) > 10000:
                    del self.lines[:2000]
        self.rc = self.proc.wait()
        self.finished = dt.datetime.now()

    @property
    def running(self) -> bool:
        return self.rc is None

    def tail(self, start: int) -> tuple[int, list[str]]:
        with self._lock:
            return len(self.lines), self.lines[start:]

    def stop(self) -> None:
        """终止。先 terminate，两秒不走再 kill。

        子进程自己还会起孙进程（local_run.py 用 subprocess 跑各阶段），
        terminate 只杀得掉直接那一层。所以 Windows 上走 taskkill /T
        把整棵树端掉，否则 pullback.py 会变成孤儿，继续等到 17:58 发信。
        """
        if not self.running:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                           capture_output=True)
        else:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._drop_lock()

    def _drop_lock(self) -> None:
        """终止之后把这条线的进程锁清掉。

        taskkill /F 是 TerminateProcess，local_run.py 里 `finally: release_lock`
        根本不会执行，state/lock/<flow>.json 留在原地。PID 一旦被系统复用
        （实测释放句柄后十几秒就可能重新分配），这条线在锁的有效期内
        （3~4 小时）会被 --if-needed 和手动入口一致跳过。
        GUI 明知是自己杀的，按 pid 核对后直接清掉。
        """
        flow = _flow_of(self.key)
        if not flow:
            return
        p = ROOT / "state" / "lock" / f"{flow}.json"
        try:
            if json.loads(p.read_text(encoding="utf-8")).get("pid") == self.proc.pid:
                p.unlink()
        except Exception:  # noqa: BLE001
            pass

    def brief(self) -> dict:
        return {
            "id": self.id, "key": self.key, "name": self.name,
            "running": self.running, "rc": self.rc,
            "started": self.started.strftime("%H:%M:%S"),
            "secs": int(((self.finished or dt.datetime.now())
                         - self.started).total_seconds()),
            "lines": len(self.lines),
        }


class Registry:
    """所有跑过的任务。进程活着期间的历史，不落盘。"""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def start(self, key: str, args: list[str] | None = None) -> tuple[Job | None, str]:
        if key not in ACTIONS:
            return None, f"未知动作 {key}"
        # 只有声明了 arg 的按钮才收参数，而且格式钉死：参数要拼进命令行，不能让页面随便传
        args = [str(x) for x in (args or [])]
        want = ACTIONS[key].get("arg")
        if want == "code":
            if len(args) != 1 or not re.fullmatch(r"\d{6}", args[0]):
                return None, "要一个 6 位股票代码"
        elif want == "proposal":
            if len(args) != 1 or not re.fullmatch(r"[A-Za-z0-9_\-]+", args[0]):
                return None, "要一个提案 id"
        elif args:
            return None, f"{ACTIONS[key]['name']}不收参数"
        # 会和正在跑的流程抢同一批文件的按钮，流程在跑时不让点。
        # 「补数据」直接起 backfill.py，和流程里的补数据是同一步，流程正在跑
        # 时再点一下，两个进程抢着重写 daily.parquet。
        for clash in CONFLICTS.get(key, ()):
            try:
                import sys
                p = str(ROOT / "src")
                if p not in sys.path:
                    sys.path.insert(0, p)
                import local_run
                other = local_run.running_instance(clash)
            except Exception:  # noqa: BLE001
                other = None
            if other:
                tail = ("等它跑完再点" if key in ("ai_apply", "learn_now")
                        else "它会自己做这一步，先别点")
                return None, (f"{FLOW_NAMES.get(clash, clash)}正在跑"
                              f"（pid {other.get('pid')}），{tail}")
        with self._lock:
            flow = _flow_of(key)
            for j in self._jobs.values():
                if not j.running:
                    continue
                if j.key == key:
                    return None, f"{ACTIONS[key]['name']}已经在跑了（{j.id}）"
                # 同一条线的两个按钮（「起涨预测」和「起涨预测（试跑）」）
                # 命令行都是 --flow breakout，落到同一把进程锁上。以前这里
                # 只挡同 key，两个一起点就是两个实例互相看见、双双退出 0，
                # 谁都不跑。
                if flow and _flow_of(j.key) == flow:
                    return None, (f"同一条线不能同时起两个："
                                  f"{ACTIONS[j.key]['name']}正在跑（{j.id}）")
            j = Job(key, args)
            self._jobs[j.id] = j
            return j, ""

    def get(self, jid: str) -> Job | None:
        return self._jobs.get(jid)

    def all(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.started, reverse=True)

    def running_keys(self) -> set[str]:
        return {j.key for j in self._jobs.values() if j.running}
