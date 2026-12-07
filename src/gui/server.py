"""
本地控制台的 HTTP 服务。零第三方依赖，只用标准库。

为什么不上 Flask/FastAPI
------------------------
CLAUDE.md 的规矩是依赖分线管理（起涨预测要 lightgbm/torch，长期调整突破
只要 requirements.txt）。控制台是两条线共用的，给它引一个 Web 框架，等于给
每条线都加了依赖。标准库的 ThreadingHTTPServer 在单用户本机场景下完全够用——
这里的并发上限是「一个人开了几个标签页」。

两道防护
--------
绑 127.0.0.1 只挡住了别的机器，挡不住本机浏览器里的恶意页面：

  1. Host 头白名单。防 DNS rebinding：攻击者把自己的域名解析到
     127.0.0.1，受害者浏览器就能以同源身份访问这个服务。只认
     localhost / 127.0.0.1 就断了这条路。
  2. 写操作要 token。启动时随机生成，只出现在打印的 URL 里。
     读接口不要求，这样面板 iframe 不用到处带 token。

这不是过度设计：这个服务的写接口能发邮件、能推 git、能改计划任务。
"""
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from . import simple, status
from .chat import PAGE as CHAT_PAGE
from .jobs import ACTIONS, Registry
from .ui import PAGE

ROOT = Path(__file__).resolve().parent.parent.parent
# 固定 token 便于脚本化和调试；不给就每次随机，这是默认。
TOKEN = os.environ.get("GUI_TOKEN") or secrets.token_urlsafe(16)
REG = Registry()

ALLOWED_HOSTS = {"localhost", "127.0.0.1", "[::1]"}

# 面板文件：界面上用 iframe 嵌这两个。键要和前端对得上。
# 2026-09-27 早盘选股 / 参数自学 / 学习会诊三个面板随早盘系统归档，
# 会诊提案的批准接口（/api/council/decide）一起删掉。
PANELS = {
    "breakout": ("out_breakout/panel.html", "起涨预测面板"),
    "pullback": ("out_pullback/panel.html", "长期调整突破面板"),
    # 选股模型4 没有单独的面板，最近一次生成的邮件正文就是它（src/model4_daily.py 写）
    "model4": ("state/model4/last_mail.html", "选股模型4面板"),
}

# 面板 iframe 里的自刷新脚本轮询的 stamp 文件名 -> 它在哪个目录
STAMPS = {"stamp-pullback.txt": "out_pullback", "stamp-breakout.txt": "out_breakout"}


def _retry_push() -> dict:
    """「重试推送」。09-07 那次失联之后必须有一个不用开终端的出口。

    这里一条 git 命令都不自己拼，整个推送走 local_run.push_main。三个理由，
    都是这个按钮以前真的坏在上面：
      1. 它只有 fetch + push。09-07 那次是本地 22 个 commit、远端 25 个的
         **分叉**，push 每次都 non-fast-forward，按多少下结果一样 —— 按钮
         对自己的设计场景无效。push_main 失败时会 fetch + merge -X ours 再试。
      2. 它不写 state/push_status.json，推成功之后同步卡片继续红、继续说
         「上次推送失败」，红灯从此不可信（教训 16 的反面）。
      3. 有流程正在跑时它照样动工作区。sync_repo 早就有 any_flow_running
         守卫，这里没有。
    """
    import sys as _sys
    _p = str(ROOT / "src")
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
    import local_run           # 顶层只 import 标准库，不会把 akshare 拉进来
    busy = local_run.any_flow_running()
    if busy:
        return {"ok": False, "busy": True,
                "error": f"{local_run.FLOWS[busy][1]} 正在跑，等它推完再试"}
    try:
        with local_run.git_lock(timeout=30):
            local_run._git_unstick()
            ok, log_txt = local_run.push_main("manual push [gui]")
        return {"ok": ok, "log": log_txt}
    except local_run.GitBusy as e:
        return {"ok": False, "busy": True,
                "error": f"有流程正在用 git（{e}），等它跑完再点"}


class Handler(BaseHTTPRequestHandler):
    server_version = "AshareConsole/1.0"

    # 默认实现会把每个请求打到 stderr，界面每秒轮询一次会把控制台刷爆
    def log_message(self, *_args) -> None:  # noqa: D102
        pass

    # ---------------- 基础设施 ----------------
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ALLOWED_HOSTS

    def _auth_ok(self, q: dict) -> bool:
        given = (q.get("token", [""])[0]
                 or self.headers.get("X-Token", ""))
        return secrets.compare_digest(given, TOKEN)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # 面板是本地文件，浏览器缓存了就看不到新的一天
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError):
            pass  # 用户切走了标签页，正常

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _html(self, text: str) -> None:
        self._send(200, text.encode("utf-8"), "text/html; charset=utf-8")

    # ---------------- 路由 ----------------
    def do_GET(self) -> None:  # noqa: N802
        if not self._host_ok():
            return self._json({"error": "host not allowed"}, 403)
        u = urlparse(self.path)
        q = parse_qs(u.query)
        p = u.path

        # 首页是傻瓜页（2026-09-18 用户要求：一个按钮、跑了没、多久没跑、
        # 进度条，字越少越好，全部北京时间）。原来那个详细控制台挪到 /full。
        if p == "/":
            return self._html(simple.PAGE.replace("__TOKEN__", TOKEN))

        if p == "/full":
            return self._html(PAGE.replace("__TOKEN__", TOKEN))

        if p == "/chat":
            return self._html(CHAT_PAGE.replace("__TOKEN__", TOKEN))

        if p == "/api/tasks":
            # 计划任务区块（gui/status.tasks_panel）：应有哪些、实际注册了哪些、状态、最近几次敲门
            return self._json(status.tasks_panel())

        if p == "/api/learn":
            # 「学习」卡片（gui/learn.py）+ 最近一次 AI 复盘 + 用量。只读
            from . import learn
            out = learn.summary()
            try:
                sys.path.insert(0, str(ROOT / "tools"))
                import ai_review as AR
                import ai_usage as AU
                out["alert"], out["usage"] = AR.latest_alert(), AU.totals()
            except Exception as e:  # noqa: BLE001
                out["alert"], out["usage"], out["error"] = {}, {}, str(e)
            return self._json(out)

        if p == "/api/chat/models":
            import ai_usage as AU
            return self._json(AU.models())

        if p == "/api/chat/list":
            import ai_chat as AC
            kind = q.get("kind", [""])[0]
            code = q.get("code", [""])[0]
            return self._json({"sessions": AC.sessions(kind if kind in AC.KINDS else "",
                                                        code if re.fullmatch(r"\d{6}", code) else ""),
                               "first_ask": AC.FIRST_ASK.get(kind, "")})

        if p.startswith("/api/chat/s/"):
            import ai_chat as AC
            try:
                s = AC.load(p.rsplit("/", 1)[-1])
            except ValueError:
                s = None
            return self._json(s) if s else self._json({"error": "没有这个讨论"}, 404)

        if p == "/api/proposal":
            pid = q.get("id", [""])[0]
            if not re.fullmatch(r"[A-Za-z0-9_\-]+", pid):
                return self._json({"error": "id 不合法"}, 400)
            sys.path.insert(0, str(ROOT / "tools"))
            import ai_review as AR
            j = AR._json(AR.PROPOSALS / f"{pid}.json")
            return self._json({k: j.get(k) for k in ("id", "status", "note", "commit", "files")} if j
                              else {"error": "没有这个提案"}, 200 if j else 404)

        if p == "/api/simple":
            return self._json(simple.snapshot())

        if p == "/api/status":
            return self._json(status.overview())

        if p == "/api/actions":
            return self._json({
                "actions": [{"key": k, **{x: v for x, v in a.items()
                                          if x != "cmd"}}
                            for k, a in ACTIONS.items()],
                "running": sorted(REG.running_keys()),
                "jobs": [j.brief() for j in REG.all()[:20]],
            })

        if p.startswith("/api/job/"):
            j = REG.get(p.rsplit("/", 1)[-1])
            if not j:
                return self._json({"error": "no such job"}, 404)
            start = int(q.get("from", ["0"])[0])
            total, lines = j.tail(start)
            return self._json({**j.brief(), "next": total, "new": lines})

        # 面板 iframe 里的自动刷新脚本会轮询 stamp 文件。它用的是相对
        # 路径，而 iframe 的地址是 /panel/<key>，所以请求落在
        # /panel/stamp.txt 上 —— 没有这条路由的话每 15 秒一个 404，
        # 控制台的网络面板会被刷屏。
        if p.startswith("/panel/stamp"):
            name = p.rsplit("/", 1)[-1]
            src = STAMPS.get(name)
            if not src:
                return self._json({"error": "no such stamp"}, 404)
            f = ROOT / src / "stamp.txt"
            txt = f.read_text(encoding="utf-8") if f.exists() else ""
            return self._send(200, txt.encode("utf-8"),
                              "text/plain; charset=utf-8")

        if p.startswith("/panel/"):
            key = p.rsplit("/", 1)[-1]
            if key not in PANELS:
                return self._json({"error": "no such panel"}, 404)
            rel, name = PANELS[key]
            f = ROOT / rel
            if not f.exists():
                return self._html(
                    f'<body style="background:#14161a;color:#8f9aa8;'
                    f'font:14px sans-serif;padding:40px;text-align:center">'
                    f'{name}还没有生成过<br><br>'
                    f'<span style="font-size:12px">跑一次对应的流程就会有</span>'
                    f'</body>')
            return self._html(f.read_text(encoding="utf-8"))

        if p == "/api/predict":
            # 单只股票预测（2026-10-07 用户要求）：只读，不改任何产物，所以不要 token。
            # 代码只认 6 位数字，直接拼进命令行也不会有注入
            code = (q.get("code", [""])[0] or "").strip()
            if not re.fullmatch(r"\d{6}", code):
                return self._json({"ok": False, "error": "代码要是 6 位数字"}, 400)
            try:
                r = subprocess.run(
                    [sys.executable, str(ROOT / "tools" / "predict_one.py"), code, "--json"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=180, cwd=str(ROOT),
                    # 子进程不设这两个就按本机代码页（GBK）打印，这边按 utf-8 读成乱码
                    env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                line = (r.stdout or "").strip().splitlines()
                out = json.loads(line[-1]) if line else {"ok": False, "error": "没有输出"}
            except subprocess.TimeoutExpired:
                out = {"ok": False, "error": "超过 180 秒没算完"}
            except Exception as e:  # noqa: BLE001
                out = {"ok": False, "error": str(e)}
            return self._json(out)

        # /api/ai（复盘 + 待批提案 + 用量）2026-10-13 并进 /api/learn
        if p == "/api/logfile":
            # 计划任务自动跑的输出，每条线一个文件（tools/local_flow_<flow>.log，
            # 一个文件被长流程占着时别的任务写不进去）。GUI 手动跑的日志走
            # /api/job/<id>。按最近改动排，每个只取尾巴。
            files = sorted((ROOT / "tools").glob("local_flow*.log"),
                           key=lambda f: f.stat().st_mtime, reverse=True)
            parts = []
            for f in files:
                try:
                    txt = f.read_text(encoding="utf-8", errors="replace")
                except Exception:  # noqa: BLE001
                    continue
                parts.append(f"===== {f.name} =====\n{txt[-15000:]}")
            return self._json({"text": "\n\n".join(parts)
                               or "（还没有自动运行过）"})

        if p == "/api/config":
            try:
                txt = (ROOT / "config.yaml").read_text(encoding="utf-8")
            except Exception as e:  # noqa: BLE001
                txt = f"读不到 config.yaml: {e}"
            return self._json({"text": txt})

        return self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if not self._host_ok():
            return self._json({"error": "host not allowed"}, 403)
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if not self._auth_ok(q):
            return self._json({"error": "bad token"}, 403)

        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:  # noqa: BLE001
            body = {}
        p = u.path

        if p == "/api/run":
            j, err = REG.start(body.get("key", ""), body.get("args") or [])
            if not j:
                return self._json({"error": err}, 409)
            return self._json(j.brief())

        if p == "/api/stop":
            j = REG.get(body.get("id", ""))
            if not j:
                return self._json({"error": "no such job"}, 404)
            j.stop()
            return self._json(j.brief())

        if p == "/api/task":
            return self._task(body)

        if p == "/api/chat/new":
            # AI 讨论（src/ai_chat.py）。新开一场不花钱，发第一句才调 claude
            import ai_chat as AC
            try:
                s = AC.new_session(str(body.get("kind", "")), str(body.get("code", "")).strip())
            except ValueError:
                return self._json({"error": "讨论对象不对（股票要 6 位代码）"}, 400)
            return self._json(s)

        if p == "/api/chat/send":
            import ai_chat as AC
            try:
                s, err = AC.send(str(body.get("sid", "")), str(body.get("message", "")),
                                 str(body.get("model", "")), str(body.get("effort", "")))
            except ValueError:
                return self._json({"error": "会话 id 不对"}, 400)
            return self._json(s) if s else self._json({"error": err}, 409)

        if p == "/api/push":
            r = _retry_push()
            return self._json(r, 409 if r.get("busy") else 200)

        if p == "/api/proposal":
            # 用户批准 / 拒绝一个 AI 提案（带 token 的写操作）。批准 = 起一个任务跑
            # tools/ai_review.py --apply <id>：param 走白名单写 overrides 再跑重估链，
            # code 只记待办，流程只记录。AI 自己永远不会走到这里（第 0 节拍板）
            pid, action = str(body.get("id", "")), str(body.get("action", ""))
            if not re.fullmatch(r"[A-Za-z0-9_\-]+", pid) or action not in ("approve", "reject"):
                return self._json({"error": "id 或 action 不合法"}, 400)
            try:
                sys.path.insert(0, str(ROOT / "tools"))
                import ai_review as AR
                if action == "reject":
                    j = AR.set_status(pid, "rejected", "用户在控制台拒绝")
                    return self._json({"ok": bool(j), "status": "rejected"} if j else {"error": "没有这个提案"}, 200 if j else 404)
                j = AR.set_status(pid, "approved", "用户在控制台批准")
                if not j:
                    return self._json({"error": "没有这个提案"}, 404)
                job, err = REG.start("ai_apply", [pid])
                if not job:
                    # 起不来（起涨预测在跑等）就退回待批，别让提案卡在「已批准」没人落地
                    AR.set_status(pid, "pending", f"没落地：{err}")
                    return self._json({"error": err}, 409)
                return self._json({"ok": True, "status": "approved", "job": job.brief()})
            except Exception as e:  # noqa: BLE001
                return self._json({"error": str(e)}, 500)

        return self._json({"error": "not found"}, 404)

    def _task(self, body: dict) -> None:
        """启用/停用一个计划任务。只认 Windows 实际报出来的 DailyReport-* 任务。

        两道，缺一不可：
          1. 正则：名字要拼进 PowerShell 的**单引号字符串**，而单引号是那种
             字符串里唯一的转义点，一个 `'` 就出来了。实测
             `DailyReport-x'; Write-Output INJECTED-$PID; '` 通过了原来的
             startswith 检查，第二条语句真的执行，而且因为最后一段
             `'' | Out-Null` 成功，退出码 0、接口回 ok:true、界面 toast「已改」，
             完全静默。
          2. 白名单：只放行 scheduled_tasks() 实际列出来的键。用它而不是
             LINES 的 task 字段，是因为本机还有 Local-Sync 这种不属于任何
             一条线的任务，界面给每个都画了按钮。
        """
        name = str(body.get("name", ""))
        if (not re.fullmatch(r"DailyReport-[A-Za-z0-9_-]+", name)
                or name not in status.scheduled_tasks()):
            return self._json({"error": "只允许操作 DailyReport-* 任务"}, 403)
        # action：enable / disable / run（立即敲一次 = Start-ScheduledTask，和到点触发走同一个入口，
        # run_local.cmd 带 --if-needed，不在窗口或已跑完照样秒退）。旧调用只传 enable 布尔，兼容
        action = str(body.get("action") or ("enable" if body.get("enable") else "disable"))
        verbs = {"enable": "Enable", "disable": "Disable", "run": "Start"}
        if action not in verbs:
            return self._json({"error": "action 只能是 enable / disable / run"}, 400)
        verb = verbs[action]
        r = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             f"{verb}-ScheduledTask -TaskName '{name}' | Out-Null"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            return self._json({"error": (r.stderr or "失败")[:300]}, 500)
        status.scheduled_tasks(force=True)
        return self._json({"ok": True})


class _Server(ThreadingHTTPServer):
    """端口独占。

    http.server 默认 allow_reuse_address=1，在 Windows 上那是 SO_REUSEADDR ——
    **允许第二个进程绑同一个端口**，而且不报错。2026-09-18 实测三个控制台
    同时在听 8765，请求落在最老那个（旧代码）上：双击图标开「新的」，看到的
    永远是旧页面，gui.cmd 里「端口被占」那句提示也永远不会出现。
    Windows 上关掉复用、改成 SO_EXCLUSIVEADDRUSE，第二个就会老老实实地绑不上。
    """
    allow_reuse_address = os.name != "nt"

    def server_bind(self) -> None:
        import socket
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET,
                                   socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _port_owner(port: int) -> int:
    """谁在听 127.0.0.1:port。netstat 是系统自带的，不用装 psutil。"""
    try:
        r = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True,
                           text=True, errors="replace", timeout=15,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for ln in r.stdout.splitlines():
            parts = ln.split()
            if (len(parts) >= 5 and parts[1].endswith(f":{port}")
                    and parts[3].upper() == "LISTENING"):
                return int(parts[4])
    except Exception:  # noqa: BLE001
        pass
    return 0


def _cmdline(pid: int) -> tuple[str, int]:
    """(命令行, 父进程号)。读不到返回 ("", 0)。"""
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}';"
             f"\"$($p.ParentProcessId)|$($p.CommandLine)\""],
            capture_output=True, text=True, errors="replace", timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        ppid, _, cmd = r.stdout.strip().partition("|")
        return cmd, int(ppid or 0)
    except Exception:  # noqa: BLE001
        return "", 0


def _take_over(port: int) -> bool:
    """端口被一个**旧的控制台**占着 -> 关掉它，换成这一个。

    傻瓜式要求「双击图标 = 最新版」。只动命令行里有 gui\\__main__.py 的进程
    （别的程序占了端口就不碰，照旧报错）；不带 /T，旧控制台手动起的流程是它的
    子进程，不跟着死（首页的「在跑」看的是进程锁，不依赖哪个控制台起的）。
    旧控制台那个 cmd 黑窗口一起关掉，免得它停在「按任意键继续」。
    """
    pid = _port_owner(port)
    if not pid or pid == os.getpid():
        return False
    cmd, ppid = _cmdline(pid)
    if "gui" not in cmd.replace("\\", "/") or "__main__" not in cmd:
        return False
    print(f"  关掉旧的控制台（pid {pid}），换成这一个", flush=True)
    kw = {"capture_output": True, "timeout": 20,
          "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    subprocess.run(["taskkill", "/PID", str(pid), "/F"], **kw)
    if ppid:
        pcmd, _ = _cmdline(ppid)
        if "gui.cmd" in pcmd:
            subprocess.run(["taskkill", "/PID", str(ppid), "/F"], **kw)
    import time
    time.sleep(1.0)
    return True


def serve(port: int = 8765, open_browser: bool = True) -> None:
    try:
        import ai_chat
        ai_chat.recover()           # 上一个控制台里没回完的讨论标回空闲
    except Exception:  # noqa: BLE001
        pass
    try:
        httpd = _Server(("127.0.0.1", port), Handler)
    except OSError:
        if not _take_over(port):
            raise
        httpd = _Server(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/?token={TOKEN}"
    # flush 是必须的：从 .cmd 起或者被重定向时 stdout 是块缓冲，
    # 不 flush 的话用户盯着一个空窗口，拿不到带 token 的 URL。
    print("A股流水线 控制台", flush=True)
    print(f"  {url}", flush=True)
    print("  Ctrl+C 退出（退出会中断正在手动跑的流程，计划任务不受影响）",
          flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
        httpd.shutdown()
