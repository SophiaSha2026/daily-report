# CLAUDE.md

A股晚间选股流水线。**本地为主，云端托底**（2026-09-15 起）：所有流水线在本机跑，
云端只在本机没跑的时候发提醒（协议见「本地为主、云端托底」一节）。每个交易日
收盘后发两封邮件：起涨预测（17:00 后）、长期调整突破（17:58），GitHub Pages 面板
在本机推送后由 `pages.yml` 发布。

主界面是本地控制台 `tools/gui.cmd`（桌面「A股流水线」），
自动跑靠 Windows 计划任务 `DailyReport-Local-*`（定义在 `tools/setup_tasks.ps1`）。

**2026-09-27 早盘系统（早盘选股 + 参数自学 + 学习会诊）整体归档**到
`archive/morning/`（用户：「北京时间早上的这部分功能以后不再需要」）。它的代码、
产物、配置、workflow 全在那里，不会被执行；恢复步骤和它专属的硬约束 / 领域知识见
`archive/morning/RESTORE.md` 和 `archive/morning/CLAUDE_morning.md`。同一天
形态线换成「长期调整突破」新规则，旧版在 `archive/pullback_v1/`。

**2026-12-07 长期调整突破停用**（用户：「停止长期调整突破这个模型和日报告」）。代码、面板历史、
`data/pullback/` 都留着；停用靠 `local_run.STOPPED`（唯一一份）：计划任务闸门第一道就跳过、手动真跑直接退出 0
不发信（试跑照常，留给自测 / e2e）、云端 `evening_check` 不为它提醒、控制台卡片和计划任务区块显示「已停用」。
计划任务 `DailyReport-Local-Pullback` 已注销（导出在 `archive/DailyReport-Local-Pullback_20261207.xml`），
`setup_tasks.ps1` 默认不再注册它。**恢复**：删掉 `STOPPED` 里那一项，再
`tools/setup_tasks.ps1 -Only Pullback`。下面关于长期调整突破的排期、17:58 发信等描述是停用前的状态。

**2026-12-07 加「选股模型4」每日清单邮件**（用户：根据选股模型4 做个工具，每天定点发邮件汇报）。
- `src/model4_daily.py`：等日线补到目标日（起涨预测 16:30 那次补）-> `src/model4_data.py` 四步补数据（筹码 / 指数 /
  十大流通股东 / 财报季的业绩报表，各一个子进程带时限，失败照出清单、邮件里写明）-> `research/value_chip_break/screen_now.compute`
  （判定唯一实现 `m4core.py`，回测和清单同一份，别另写）-> 存 `data/model4/YYYY-MM/model4_<日>.csv` -> 北京 **18:30** 发信
  （HTML 表 + Excel 附件；入选 / 新进移出 / 差一条 / 各数据截止日）。
- 计划任务 `DailyReport-Local-Model4`：周一~周五 10:00Z（北京 18:00）起每 30 分钟，14h；`run_local.cmd model4` ->
  `--if-needed`（发过 / 没到 18:00 / 日线没到 就退出 0）。发过标记 `state/model4/sent_<日>.json`，重发删它。出错发一封告警
  （`state/model4/alert_<日>.json` 防重复）。
- **只留本机、不推送**：`data/model4/`、`state/model4/` 在 .gitignore（仓库公开）。云端不托底，没进 evening_check。
- m4core 读的数据在 research 目录（month_low_turn/raw、deepdata/raw、value_chip_break/index_daily.csv），月K 文件没覆盖到的走完月
  用日线合成（m4core.load_ctx），不用每月拉 baostock。规则、回测结论：`research/models/选股模型4_低位价值筹码突破.md`。

## 一个系统（仓库里就这一个，别再分出第二个）

| 系统 | 包含 | 发信时间 | 计划任务 |
|---|---|---|---|
| **晚间系统** | 起涨预测 | 每交易日 17:00 后，最晚次日 08:30 | `DailyReport-Local-Evening`（08:30Z 周一~周五起 16h，= 北京 16:30 起） |
| | 长期调整突破 | 每交易日 **17:58**，没开机就开机后补发，最晚次日 08:30 | `DailyReport-Local-Pullback`（09:40Z 周一~周五起 15h，= 北京 17:40 起） |

另有 `DailyReport-Local-Sync`（每 30 分钟只拉远端）和 `DailyReport-Local-Events`（北京 20:00 起，
每日存档会过期的事件数据，2026-10-15 加）。云端：`pages.yml` 推送触发
发布面板；`evening_check.yml` 北京 20:30 看两条线目标日发了没有，没发就一封提醒
（云端算不了这两条线，数据都在本机）。

### 名称对照（界面上只用「统一名称」，别用代号）

| 统一名称 | 内部代号 | 归属 |
|---|---|---|
| **起涨预测** | breakout / 爆发线 | 晚间系统 |
| **长期调整突破** | pullback / 形态线 | 晚间系统（2026-09-27 新规则，替换回调形态） |
| **控制台** | GUI | 桌面「A股流水线」，所有东西的唯一入口 |
| 早盘选股 / 参数自学 / 学习会诊 | auction / learn / council | 已归档（archive/morning/） |
| 回调形态 | pullback v1 | 已归档（archive/pullback_v1/） |

术语也统一，界面和对用户的说明里不许出现下面左边那列：

| 别说 | 说 |
|---|---|
| holdout | 封存数据 / 从没用过的那几个月 |
| 擂台 | 模型对比 |
| IC | 相关性 |
| 走向前 | 逐月滚动测试 |
| 横截面百分位 | 当日全市场排名 |
| L0 / L1 / L2 | 线性模型 / 树模型 / 序列模型 |
| 幂等 | 跑过就不再跑 |
| S / T（形态代码里的变量名） | 首阳 / 二次进攻那天 |

## 沟通约定

- 中文回复。简洁，不要客套和铺垫。
- **核实优于断言**。涉及第三方 API 的参数名、字段索引、行为，先查文档或实测，
  不要凭记忆写。这个项目已经因为凭记忆写参数名踩过坑（见「历史教训」）。
- 发现我之前的判断有错，直接说错在哪，不要绕。
- **分工（2026-10-16 用户定）**：涉及数学、逻辑、算法、ML 架构的部分（实验设计、统计检验、
  泄漏 / 前视推理、模型结构、特征口径的数学推导），交给 Opus 子代理、推理等级 high
  （Agent 工具 `model: "opus"`、`effort: "high"`）。**2026-11-22 用户定：不再用 Fable，一律用 Opus。**
  普通的设计、探索、写代码、取数、跑流程由主会话做。

## 仓库

`SophiaSha2026/daily-report`（public）。Pages: `https://sophiasha2026.github.io/daily-report/`

## 文件地图

仓库里跑着**两条互不相干的流水线**，共用数据源、日线表、邮件底层和 Pages 站点：

- **起涨预测**（收盘后）：候选池按近 20 日涨幅取前 10 -> 清单 A（冲高密度清单）/ 清单 B（可能见顶）。
  2026-10-19 起由规则排序（daily.RANK_RULE，用户 2026-10-17 拍板，确认集 2026-01..08 15.2% 对模型 9.3%）；
  LightGBM 照常打分，落影子清单 shadow_model_<日>.parquet，不进邮件
- **长期调整突破**（收盘后，17:58 发）：横盘 -> 首阳 -> 缩量调整 -> 二次进攻，纯规则

改其中一条不要顺手动另一条。两条线真正共用的只有 `data/breakout/daily.parquet`
（起涨预测维护，长期调整突破只读）和它的写锁。

```
config.yaml              长期调整突破的全部阈值（pullback 段）。起涨预测的常量在
                         src/breakout/daily.py 和 state/breakout/，不在这里。
                         早盘那些段原样在 archive/morning/config.yaml
src/
  datasource.py          数据源层：腾讯批量行情、代码表、交易日历、
                         limit_pct / limit_price（涨停价口径的唯一实现）。历史日线不在这里，
                         在 breakout/backfill.py；早盘专用的快照 / 三路日线 2026-09-27 删掉
  mailer.py              SMTP 发信底层 + send_alert + skip_mail（SKIP_MAIL 的唯一判定）
  panel_style.py         两个面板共用的 PANEL_CSS / REFRESH_JS（2026-09-27 从已归档的
                         ths_export.py 抽出来）
  bjtime.py              北京时间 now_bj / today_bj 和「最近一个已收盘交易日」last_closed 的唯一实现
                         （2026-10-10 前各有 8 份和 4 份）。不 import 重模块，控制台和云端都用
  ai_usage.py            claude.exe 的统一调用（run_claude：模型、推理等级、schema、只读工具、多轮会话、
                         流式进度）和用量记账（state/ai_usage.jsonl，日 / 月警戒线只提示不拦截）；
                         models() 扫本机 claude 本体和 --help 得到可用模型和推理等级（state/ai_models.json 缓存）。
                         导入时自己 localenv.load()，AI_MODEL 才生效。AI 只分析不排序（硬约束 1）
  ai_chat.py             AI 讨论（2026-10-13）：一只股票 / 起涨预测清单 / 长期调整突破清单 / 学习状态，
                         多轮（claude --session-id / --resume），每轮 schema 强制 reply + panel（结论 / 重点 /
                         要点 / 原因），用户要改代码或参数时给 changes -> 存成待批提案。会话 state/ai_chat/（gitignore）
  localenv.py            tools/local.env -> os.environ。本机每个入口先调一次，
                         否则 SMTP 凭证静默缺失
  local_run.py           本地一键全流程。--flow breakout / pullback / --sync，
                         --if-needed 幂等（计划任务反复重试要靠它）。
                         file_lock 一份实现：git_lock（git 工作区）、data_lock（日线表）
  build_site.py          把两个面板打包成 _site（入口 index.html + 两个面板），pages.yml 调它
  refresh_meta.py        刷新代码表 cache/codes.csv（行业板块那半随早盘归档）
  ── 长期调整突破（2026-09-27）──
  pullback.py            主流程 --stage scan / send。prepare -> find_events（回测和生产
                         同一个判定函数）-> rank。规则和每个阈值的来历在模块 docstring
  pullback_export.py     面板（清单 A + 清单 B + 剔了谁 + 以前成立过的，收起来）+ 邮件。
                         面板顶上日期下拉看近 10 天（output.panel_days）的清单，
                         读 data/pullback/ 存档（pullback.recent_lists），只进面板不进邮件
  corp_events.py         股东减持 / 定向增发（东财公告 + 减持记录 + 预案正文的定价方式），
                         按公告日判不偷看；缓存 data/pullback/corp/（gitignore）。
                         减持判据 reduce_hits 两条线共用：长期调整突破逐只查（要回看定增），
                         起涨预测 recent_reduction_reasons 全市场拉一次
  pullback_backtest.py   三年回看：频率、卡在哪一步、旋钮对比（--grid）。调 find_events，
                         不另写判据（selftest_pullback 用 AST 钉住）
  selftest_pullback.py   离线自测：每条硬规则一个用例 + 产物 / 发信接线
  ── 起涨预测（2026-09-12 起）──
  breakout/backfill.py   回填三年日线。主源新浪（多进程），腾讯兜底。
                         --stage update 每日增量（腾讯快照，秒级），refresh 全量重拉。
                         写 daily.parquet 的入口全在 data_lock 里，合并后原子换名
  breakout/chips.py      筹码分布**自算**，六项一致性检验钉住
  breakout/label.py      起涨/见顶标注。和 features 物理隔离，防前视偏差
  breakout/features.py   三层变换（横截面百分位->中性化->正交）+ 六组特征
  breakout/fselect.py    四道筛。**别改回 select.py**，和标准库冲突
  breakout/build.py      组装训练表
  breakout/model.py      L0 逻辑回归 / L1 LightGBM（生产）/ L2 GRU。fit 默认**按月等权**
                         （month_weights，2026-10-06 实验 15：924 那两个月占训练正样本
                         近半，等权后验证集前 10 命中 9.95% -> 13.53%），model.json 记
                         weighting，口径不一致 load_or_fit 自动重训
  breakout/validate.py   走向前 + 验收表；validate.pick 是选票规则的唯一实现
  breakout/arena.py      模型对比（2026-09-12 旧协议，验证集 2025-03..12）+ 训练表读取 load()。
                         封存数据的纪律在这里用代码强制；新实验走 evalkit
  breakout/daily.py      每日流程：规则排序（rule_frame 算 20 日涨幅 / 长停牌，select_a 按 RANK_RULE 选票，
                         select_shadow 落模型影子清单；overrides.json 的 rank_rule=model 退回模型）-> 风险剔除 -> 清单A/B。
                         重训验收 accept_model（新模型
                         不如旧的就保留旧的，state/breakout/refit_status.json）、打分分布漂移
                         drift_note（state/breakout/score_stats.jsonl），两者都印在邮件抬头
  breakout/export.py     面板 + 邮件。run_meta 的 rule=ret20 时印规则那套（RULE_PERF 三段成绩、RULE_FACTS 三句事实，
                         来源 research/rulecore/report.md），没有 rule 的旧清单照模型样式印
  breakout/truth.py      历史清单的真值（之后 20 根涨没涨）+ 同期全市场基准
  breakout/regime.py     每日市场环境指标 state/regime_daily.jsonl（含滚动 20 根基准率）
                         truth / regime 以前只有学习会诊在算，2026-09-27 起
                         local_run.flow_breakout 每天发信前算（truth_and_regime）
  breakout/board_adj.py  板块校正因子的经验贝叶斯收缩（生产在用，state/breakout/board_adj.json）
  breakout/evalkit.py    评估制度（2026-10-07，docs/breakout_plan_2026-10.md 第 1 节）：开发集 2024-06..2025-12
                         逐月走向前、确认集 2026-01..08 每季度只看一次（out_breakout/confirm_used.json）、
                         预登记、按天聚类 / 按天按月配对、过线判定。新实验一律走它。2026-10-16 起过线 v3
                         （docs/design_2026-10-16.md 7.2）：NW t（滞后 20）>= c + 块自举 p + 去最好月 + 合并与按天同号 +
                         任意连续 3 月滚动差 >= -5pp + 空榜 + 筛选集 2022-01..2024-05 同号（没给记「无」，不能过线）；
                         族门槛 c = 并集上界（有序列的臂按族内最大 t 零分布、没序列的按 Bonferroni，连续不跳变），主族现 3.07；
                         v2 / v3 两套每次都算，正式判定看 prereg.json 的 gate_version（之前登记的按 v2）。
                         登记簿 data/breakout/raw/exp/ledger.jsonl（每个臂、每次事后加看都计数；kind=backfill 的序列补登行不计数，
                         research/stats/backfill_ledger.py 补了 61 条）
  breakout/buyable.py    买得到口径的标签 y_open（次日开盘起算、一字板不可买），不进模型指纹，
                         从 daily.parquet 现算并缓存 raw/labels_open.parquet。邮件成绩 2026-10-07 起按它印
  breakout/exp_window.py 生产用的实验脚本：逐月滚动成绩表 + 收缩板块系数（STREAK_PERF 来自 W5 行，
                         买得到口径；W5close 行是收盘口径，给 CLOSE_PERF）
  breakout/exp_calib.py  生产用：分数分档（BASE 的来源）。这两个由 tools/refit_chain.py 调
  breakout/exp_time.py / exp_acc.py / exp_w1.py / exp_w2.py / exp_cont.py / exp_diag.py / exp_w3.py
                         实验 15~21 的复现脚本，结论在 docs/breakout_log.md，生产不调。
                         更早的 exp_* 2026-10-08 搬到 archive/breakout_experiments/
  selftest_breakout.py   离线自测
  ── 控制台（GUI）──
  gui/simple.py          首页：一屏，两条线各一张卡片（状态词 / 上次跑通 / 目标日 / 清单只数 / 一个按钮）
                         + 查一只股票 + 一行系统状态（下次开机 / 插电 / 推送）+ 一张小图。中文 150 字以内，
                         只用统一名称（2026-10-11 瘦身）。详细控制台在 /full
  gui/server.py          HTTP 服务。标准库 ThreadingHTTPServer，零第三方依赖。
                         Windows 上端口独占（SO_EXCLUSIVEADDRUSE），双击图标会顶掉旧控制台
  gui/ui.py              详细控制台（HTML/CSS/JS 都在这个字符串里）：左栏按钮分「跑 / 查 / 修」三组，
                         右边一个「状态」页（当前任务输出 + 折叠的排期 / 日志 / 配置），中文 320 字
  gui/chat.py            AI 讨论页 /chat：左聊天、右结构化结论 + 改动提案（批准 / 拒绝）、模型和推理等级下拉
  gui/learn.py           「学习」卡片：模型年龄 / 到期 / 重训验收 / 验证集和实发效果 / 漂移 + 等你决定的事
                         （AI 提案同意 / 不同意、到期时现在重学 = 按钮 learn_now）。首页和 /full 都有
  gui/jobs.py            按钮表 ACTIONS（group = 跑 / 查 / 修，no 只排序不显示，hidden 不画）+ 子进程任务
  gui/status.py          状态汇总：流程 / 同步 / 排期 / 面板四类信号；tasks_panel 是计划任务区块
                         （应有的任务从 tools/setup_tasks.ps1 读、实际注册的、最近几次敲门、健康判断，
                         /api/tasks；启用 / 停用 / 敲一次走 /api/task）。断网看同步任务最近一次成功，不看推送时间
  selftest_gui.py        控制台和编排层的接线自测
.github/workflows/       只有 evening_check 带 cron
  pages.yml              9-发布面板：推送了 out_breakout / out_pullback 的面板就发布
  evening_check.yml      8-晚间托底检查 20:30 BJT，两条线缺哪条就提醒哪条
  refresh_meta.yml       3-刷新代码表（手动）
                         （冒烟测试 smoke_test 测的是早盘在 runner 上用的源，随早盘归档）
tools/external-trigger/  Cloudflare Worker（worker.js + wrangler.toml 的 crons）：20:45 BJT 派发 evening_check。第三层触发，
                         停一条线要连它一起停（历史教训 24）
tools/setup_tasks.ps1    本机四个计划任务的唯一定义
tools/archive_events.py  每日存档器（2026-10-15）：涨停六池 + 千股千评三张表这些只给近期的数据存到
                         data/events/<项>/YYYY-MM/<日>.parquet（gitignore），状态 state/events_status.json。
                         北京 15:55~18:30 不发请求；日期对不上目标日不算存过；计划任务 DailyReport-Local-Events
tools/evening_check.py   晚间托底检查（只在云端跑）
tools/e2e_check.py       端到端运行时测试（联网、分钟级，试跑不发信不推送）
tools/probe.py           数据源可达性探针（控制台「检查数据源」）：晚间线实际连的五个主机 +
                         依赖 + SMTP 登录
tools/rebuild_all.py     起涨预测口径改动之后的重建重训：建特征表 -> 重训 -> refit_chain
tools/refit_chain.py     月度重估链（教训 36 那条流水一条命令）：成绩表 -> 提升网格 -> 分档 ->
                         邮件常量 -> 按板块命中率 -> 自测。模型到期那天 flow_breakout 打分前自动跑，
                         控制台「月度重估」手动跑
tools/update_perf.py     按实验产物改写 export.py 的成绩常量（只认收缩那一臂、买得到口径）
tools/rerun_breakout.py / resend_breakout.py   起涨预测重算 / 补发历史清单
tools/dump_st.py         当前 ST 名单 -> cache/st_codes.json（回测剔 ST 用）
tools/audit_repo.py      仓库审计：死模块 / 死函数 / 别名属性 / 重复实现 / 没人读的产物 / 文档漂移 /
                         配置键 / 依赖 / gitignore / 按钮和工作流接线。零输出才算干净，大改后必跑
tools/ai_analyze.py      单股 AI 分析：python tools/ai_analyze.py 300829。本机备好 K 线事实 / 模型分数 / 股东户数 /
                         减持定增 / 市场环境，Claude 联网查新闻后给立场、置信度、依据、风险（schema）。
                         只给人看，不进清单邮件模型。--materials 只打印材料，AI 讨论第一轮用它
                         （控制台的「AI 分析」按钮 2026-10-13 升级成 AI 讨论）
tools/ai_review.py       Claude 复盘：--daily 每日（起涨预测发信后 local_run 调，fail-open）、--weekly、
                         --diff 改动前复核、--list / --apply 提案（param 走白名单 + 重估链；code 带 edits 的
                         改文件 -> 三条自测 + pyflakes -> 不过撤回、过了本地提交，不带的只记待办）。
                         产物 state/ai_review/，latest_alert.json 进邮件抬头和控制台
tools/predict_one.py     单只股票预测：python tools/predict_one.py 600000。用生产模型 + 特征表给一只票
                         打分（分数 / 名次 / 够不够格 / 近 20 天分数 / 历史命中率）。控制台首页
                         「查一只股票」和 /api/predict 调它（2026-10-07）
cache/                   codes.csv（代码表）、st_codes.json
data/breakout/           daily.parquet（三年日线，gitignore）、train.parquet（特征表，
                         gitignore）、YYYY-MM/breakout_*.parquet（每日清单 A，入库）
data/pullback/YYYY-MM/   长期调整突破每日清单 pullback_<日>.parquet（A）/ pullback_b_<日>.parquet（B），
                         空榜也落空文件。面板的日期下拉读它，本机没跑的那天就没有
out_breakout/            起涨预测当日产物
out_pullback/            长期调整突破当日产物：panel.html stamp.txt selected.json（清单 A）
                         list_b.json（清单 B）history.json run_meta.json mail_sent.json
                         长期调整突破.txt / 长期调整突破B.txt（同花顺自选股，GBK + CRLF）
                         （watch.json「调整中」观察名单 2026-09-28 起不再出）
state/                   breakout/（模型、overrides、board_adj、update_status）、
                         claim/ sent/ alert/ 标记、regime_daily.jsonl、
                         push_status.json（gitignore）、lock/<线>.json 进程锁（gitignore）、
                         lock/daily_update.json 日线写锁
archive/morning/         早盘系统归档（不执行）。RESTORE.md 先读
archive/pullback_v1/     回调形态 v1 归档（不执行）
archive/breakout_experiments/  起涨预测实验 2~14 的旧脚本和产物（不执行，README 有对照表）
docs/                    breakout_design.md（最初设计）、breakout_log.md（实验 1~21 全记录）、
                         breakout_plan_2026-10.md（稳定化计划和过线标准）、
                         github_survey_2026-10.md（开源量化仓库调研和可借鉴清单）、plan_2026-10-15.md（全面改进方案和拍板）、
                         handoff_2026-10-18.md（最近一次交接：进度、待办、修复清单、踩过的坑）、
                         survey_precision_2026-10-18.md（精确率文献 / GitHub 调研）
research/                研究脚本和报告（不进生产）：stats 统计复核、announce 公告诊断、altpath 换条路、
                         datasrc 数据源普查、features 特征深挖、ai_debate、leak 泄漏检验。大数据见 research/.gitignore
tools/gui.cmd            控制台入口（桌面快捷方式指向它）
tools/run_local.cmd      计划任务调的本地流程入口，带 --if-needed
```

## 改动前必须跑

```bash
python src/selftest_pullback.py   # 长期调整突破：每条硬规则一个用例 + 产物 / 发信接线 + 单一实现的 AST 钉子
python src/selftest_gui.py        # 控制台 + 编排层：按钮接线、流程表一致性、开跑窗口、计划任务排期、
                                  #   两道防护、两条线的流程门、早盘归档停干净没有
python src/selftest_breakout.py   # 起涨预测：筹码六项一致性、标签、前视偏差、横截面百分位、选票规则
python -m pyflakes src tools      # 静态检查，必须零输出（pip install pyflakes）
python tools/e2e_check.py         # 端到端运行时测试（联网、分钟级，不发信不推送）
```

三条自测是**离线**的，钉的是接线和不变量；`tools/e2e_check.py` 是**运行时**的，
真起子进程把每条线跑一遍（各条线走 `--dry`，跳过发信和推送），检查「跑起来会发生什么」：
退出码、产物日期对不对得上目标日、`--if-needed` 的判定、进程锁挡不挡得住第二个进程、
控制台两道防护、SKIP_MAIL 九个取值。改了流程编排（local_run / 各线主脚本 / 控制台）
就该跑它一次。e2e 的试跑会把两条线的产物写成 `dry`，要提交的话先 `git checkout` 回去
（`state/breakout/model.txt` 靠 `.gitattributes` 的 `-text` 才不会被 checkout 改成 CRLF，
那条规则别删，见教训 41）。

每条自测跑完自己会打印「断言失败 N 个」，**以那一行为准**。

起涨预测要额外装 `lightgbm torch`（见 `requirements-breakout.txt`）。
`requirements.txt` 不许为某一条线乱加依赖 —— 依赖分线管理。

三条自测都是离线的（不联网、不碰 `state/` 和生产目录，产物一律写临时目录），
加起来二十秒量级。**改哪条线就跑哪个，改共用代码全跑。**
跑完 `git status` 必须和跑之前一模一样（历史教训 17）。

`selftest_gui.py` 钉的是**接线**不是界面：`gui/status.py` 的 `LINES` 和
`local_run.py` 的 `FLOWS` 是同一张表的两份副本，漂了的话总览页会长期显示
「未完成」而流程其实跑完了；两道防护（Host 白名单、写操作 token）失效也是
静默的，界面上完全看不出来。
pyflakes 报「赋值了没用」不是风格问题，是**接错线的信号**：2026-09-04 闸门 3
那次就是 `bp` 算了没传、传的是阈值（历史教训 11）。

联网测试在**本机**跑：控制台「检查 -> 检查数据源」就是 `tools/probe.py`。
写代码的沙箱访问不了国内行情源，那里只能跑上面三条离线自测。

## 硬约束（改代码时不要破坏）

编号沿用归档前的：2、3、7、8、9 是早盘系统专属，随归档搬到
`archive/morning/CLAUDE_morning.md`，不重排，历史教训里引用的还是原编号。

### 1. 排序 100% 确定性，LLM 不参与

两条线都不用 LLM：长期调整突破是纯规则，起涨预测是模型分数 + 规则。
不可复现的排序无法回测、无法归因。（早盘归档前 LLM 只写两句文案，那套约束在
archive/morning/CLAUDE_morning.md。）

### 4. `fetch_quotes` 的 workers 不要超过 5

腾讯免费接口并发一高就限流。实测 5 路把 1600 只从 17.2s 压到 3.6s，够用了。

### 5. 东财在 GitHub runner 上整站不可用，不要把它当唯一路径

2026-08-23 那轮只是 `clist/get` 批量接口被掐；2026-08-24 复测，东财
**全线**不通：批量快照、单只日线（push2his）、板块列表、公告接口
全部 `RemoteDisconnected` / `ConnectionReset`。

**这不是永久结论，是会来回变的。** 所以代码里东财一律「优先 + 重试 + 兜底」，
不许写成唯一路径。晚间两条线现在的取数（2026-09-27 早盘归档后）：

| 用途 | 主源 | 兜底 |
|---|---|---|
| 当天 K 线追加（起涨预测维护，长期调整突破只读） | 腾讯批量快照 + `cache/codes.csv`；除权票整段重拉新浪 | 追加不到目标日就不出清单（教训 22） |
| 三年日线全量重拉 | 新浪 `stock_zh_a_daily`（多进程，教训 19） | 腾讯日 K（北交所没有） |
| 股东户数 | 东财 datacenter（`stock_zh_a_gdhs`），一天刷一次 | 失败沿用上一份 |
| 代码表 | `cache/codes.csv` | 新浪 hs_a 分页 -> akshare 两个接口 |

归档前早盘还有「个股日线东财主、腾讯辅、熔断回探」和「行业成分东财 -> 同花顺 -> 新浪」
两条链，代码 2026-09-27 删掉 / 归档（archive/morning/RESTORE.md）。

### 5b. 各数据源主机的可达性（2026-08-24 实测）

**出口 IP 决定成败**，同一个域名在 GitHub runner 和你本机结果可以相反。
下表是两边分别实测的结果，改数据源前先查这张表：

| 主机 | 用途 | GH runner | 美东家宽 |
|---|---|---|---|
| `qt.gtimg.cn` | 腾讯批量行情 | ✓ | ✓ |
| `web.ifzq.gtimg.cn` | 腾讯日 K | ✓ | ✓ |
| `finance.sina.com.cn` | 交易日历 txt | ✓ | ✓ |
| `vip.stock.finance.sina.com.cn` | 新浪分页行情/行业 | ✗ 返回空体 | ✓ |
| `push2*.eastmoney.com` | 东财全部接口 | ✗ | ✗ |
| `q.10jqka.com.cn` | 同花顺行业 | ✓ 但**只认真浏览器** | ✓ 同左 |

2026-09-12 为爆发线补测的几条（都在本机）：

| 接口 | 给什么 | 本机 | 备注 |
|---|---|---|---|
| 新浪 `stock_zh_a_daily` | OHLCV + 成交额 + **换手率** + **逐日流通股本** | ✓ | 字段最全。内部用 py_mini_racer，**不能多线程**，见教训 19 |
| 腾讯 `fqkline/get` | 只有 OHLCV 六个字段 | ✓ 但有配额 | 800 根 = 3.28 年；北交所**一根都没有** |
| 东财 `push2his/kline/get` | 日线 | ✗ | 被掐 |
| 东财 `push2his/fflow/daykline` | 资金流 | ✓ | 只有 120 天。**同一主机不同路径，可达性相反** |
| 东财 `gdhs_detail_em` | 股东户数（2013 起） | ✓ | 含户均持股、总市值 |
| 东财 `gbjg_em` | 历史股本变更 | ✓ | 新浪那份更好用，这个是备份 |
| 东财 `qbzf_em` | 全市场增发，含锁定期 | ✓ | |
| 巨潮 `stock_hold_change_cninfo` | **股本变动**（定期报告 / 回购 / 限售股上市），**不是减持** | ✓ | 这一行以前写成「全市场减持」，是错的，见教训 40 |
| 东财 `RPT_SHARE_HOLDER_INCREASE`（datacenter-web） | 股东增减持记录，带公告日 | ✓ | 2026-09-28 实测，`DIRECTION="减持"` 过滤 |
| 东财公告列表 `np-anotice-stock` / 正文 `np-cnotice-stock` | 按股票查公告，带细类标签；正文每页 5000 字 | ✓ | 减持公告、定增各阶段、预案定价方式都从这里判（`corp_events.py`） |

**东财是按接口路径限流，不是按主机。** `push2his` 的 kline 三次重试全部
`ConnectionError`，同主机的 `fflow/daykline` 却正常返回 —— 「东财不通」
这句话在这个项目里从来都不够精确，必须逐路径实测。

**北交所只有新浪给得了历史日线。** 腾讯完全不支持（实测 `v_pv_none_match`，
920 段和 83/87/88/43 老段都不认），东财的 kline 路径被掐。
新浪 `stock_zh_a_daily` 用 `bj` 前缀实测 9/9 全通。

同花顺那条要单独说：它挡的是**客户端指纹**，不是 IP。用 requests 带上
akshare 自带 ths.js 算出的 v cookie，照样 403 Nginx forbidden；同一台机器、
同一个出口 IP，在真实浏览器会话里 fetch 同一个 URL 直接 200。
GitHub runner 上用 Playwright 起 chromium 也一样能过（早盘的板块表就是这么抓的，
见 `archive/morning/src/refresh_sector.py`）。

推论：**`cache/` 里的东西可以在本地生成后提交进仓库**，不必要求 runner
自己能拉到。`codes.csv`、`st_codes.json` 就是这么来的。

（5c「新浪 `newSinaHy` 行业表是过期的」只和早盘的板块打分有关，搬到
`archive/morning/CLAUDE_morning.md`。）

### 6. 腾讯字段只用低位索引

只信 index ≤ 38 的字段。涨停价一律由昨收自行推算（`limit_price()`），
不要读高位字段——历史上调整过顺序。
读到最高位的是 `breakout/backfill._snap_row`：index 33/34（最高/最低，解析不了
那只票这次不追加）和 38（换手率，用来核单位和流通股本；空串按 0，只是跳过核对）。

## 历史教训

这些都是这个项目里真实踩过的坑，不要重犯：

1. **凭记忆写 API 参数名** — `prompt_file` 在 claude-code-action v1 里根本不存在，
   写上去会直接报 unknown input。任何第三方 action 的参数先查文档。
2. **测试用编造的连号代码** — 用 `sh600000..600799` 测吞吐，一半代码不存在，
   得到「1600 → 1070」误判成限流。测试数据必须用真实代码表。
   **2026-09-12 又犯了一次**：查北交所日线时凭记忆写了 `832735`/`430139`/
   `873169` 这些老代码段，三个源全部失败，于是下结论「北交所历史日线拿不到」。
   实际上 `cache/codes.csv` 里的北交所全是 **920xxx 段**（2024 年启用的
   北交所专属代码段，338 只稀疏分布在 920000~920992），用真实代码重测
   新浪 **9/9 全通**，历史 77~1388 行。
   教训升级：**测试对象必须从代码表里取，不能凭记忆写** ——
   凭记忆写的代码失败时，你分不清是源不支持还是代码不存在。
3. **把两个同名机制搞混** — 通达信「扩展数据」和「自定义数据」是两回事，
   前者不能外部导入。查证前不要下结论。
4. **假设某产品有对标功能** — 因为通达信有自定义数据导入，就假设同花顺也有。
   它没有。
5. **过早断言不可行** — 一开始判断 OAuth 在非交互环境走不通，是错的。
   `claude setup-token` 生成的长期 token 正是为 CI 设计的。
6. **把一次网络失败当成永久结论** — 「东财单只接口正常」是 08-23 的观测，
   08-24 就全线不通了。数据源可达性是会漂的，代码要按「随时可能不通」写，
   文档里的结论要标日期。
7. **只上传 artifact，不提交入库** — 盘前把 `universe.parquet` 传成 artifact，
   但竞价是另一个 job、另一次 checkout，根本读不到，每天都会走
   「候选池缺失」分支。跨 job 传状态要么提交进仓库，要么显式 download-artifact。
8. **幂等检查放在错误的时间点** — 竞价三个 cron 入口查的是
   `data/auction_<date>.parquet`，而那个文件 09:25:45 才落盘，
   08:47/08:59/09:11 三个 job 全都查不到，会并行跑完各发一封邮件。
   已加 `concurrency` 串行组。
9. **占位符混进业务计数** — 板块缓存缺失时 sector 填「未分类」，
   它会被 `f_sector` 当成一个几百只成分的巨型板块，给每只都打满分，
   白送 15 分权重。占位符必须显式排除在计数之外。
10. **改阈值顺手改掉了打分口径** — 用户只要求把量比上限从 19 放宽到 50，
    但 `f_volume` 的衰减分母写的是 `(hi - sat)`，抬高上限把衰减速率一起
    压平了：量比 19 的得分从 0.61 变成 0.89，量比 25/35 从「直接出局」
    变成 0.83/0.74，「越极端越警惕」这层意思被悄悄抹掉。
    **区间边界是准入条件，曲线形状是偏好强度，两者必须解耦。**
    同一次改动还暴露了 `f_gap` 两臂共用 `max()` 归一的老问题。
    已加 `selftest.py::check_curves` 断言。
11. **把阈值当统计量传进闸门**（2026-09-04 全仓 debug）— `gate.evaluate` 按位置
    接收 `boot_p`，调用方传成了 `g["bootstrap_p"]`，闸门 3 变成 `0.9 >= 0.9`
    永远通过，四次点火都没发现，因为它输出的「P=0.900」看起来完全合理。
    真正算出来的 `bp` 一直没人用，pyflakes 一行就能指出来。
    统计量一律**关键字传入**，`selftest_learn.check_wiring` 用 AST 钉住调用方。
12. **守卫认数据模式，不认数据来源** — 抢救日守卫（>50% 行 T1=T2=T3 整天丢弃）
    是为在线快照写的；回填表的 T1/T2/T3 是代理值，单价竞价天然三者相等，
    正常日就有 39%，三天到 51~55% 被当抢救日丢了（含 2025-04-08 这种极端日）。
    开关由调用方按来源决定：`neutralize(..., salvage_guard=False)`。
13. **fail-open 路径的接线没人测** — `report.send` 把 `(conf, subject, html)`
    按位置塞给 `mailer._send(msg, conf)`，异常被吞成一行 warning，
    参数变更邮件永远发不出去。凡是「失败不阻断」的分支，必须有假 SMTP
    之类的接线测试，否则它坏了没人知道。
14. **触发提前量要和 job 超时一起算** — 本机备份触发 07:00 BJT 派发（登录触发
    还能更早，实测 06:57），job 自旋到 09:27:30 发信要 150 分钟，超时正好 150，
    几秒之差就在发信前被杀。派发脚本加 07:30~09:16 窗口，超时放到 175。

15. **失败恢复路径本身要能从失败中恢复**（2026-09-07 ~ 09-11 失联五天）—
    `push_all` 的重试循环是 `pull --rebase` 然后 `push`，重试三次。
    第一次冲突把仓库停在 rebase-merge 中间状态**没人清理**，此后每天
    每一次 pull 都直接报 "already a rebase-merge directory" 秒退，
    三次重试全是空转。它不是错了一天，是错了之后再也好不了。
    而且 `pull --rebase` 没带 `--autostash`，盘前刚写完
    `cache/universe.parquet` 工作区是脏的，rebase 根本不会开始。
    **重试之前先清残留**（`git_commit_push` 进场就 `_git_unstick`），
    否则「重试三次」只是看起来有容错。

16. **失败只写日志等于没写** — 同一件事连错五个交易日没有任何人发现，
    因为唯一的信号是 `log.warning` 一行。同期本地和云端各发各的邮件，
    用户每天收到两封也没意识到是故障。
    凡是 fail-open 的分支（教训 13 是同一个毛病的另一面），
    **失败必须留下一个能被界面查询的对象**：现在是
    `state/push_status.json`，控制台总览页读它，红了一眼就看见。

17. **自测写进了生产目录** — `selftest.py` 把 `watchlist.ebk`、
    `外部数据(字符串,数值)_1.txt`、`preview.html` 直接写进 `out/`，
    用的却是 17 个用例里编造的代码（历史教训 2）。跑一次自测，当天真实的
    榜就被假数据覆盖：`watchlist.ebk` 是给同花顺导入的自选股，
    `out/*.txt` 还会被 `build_site.py` 发布到 Pages。
    同一个函数里 `panel.html` 一直写在临时目录并注明「那是当天的生产
    产物」，说明作者清楚这条线，只是另外三个文件漏了。
    **自测的所有产物一律写临时目录。** 验收方法是跑完六条自测后
    `git status` 必须和跑之前一模一样。

18. **模块名和标准库撞车**（2026-09-12）— `src/breakout/select.py` 和标准库的
    `select` 同名。Python 会把**脚本所在目录**放进 `sys.path[0]`，于是
    `akshare -> curl_cffi -> from select import select` 导入了我那个文件，
    整个 akshare 起不来，报的还是个看不懂的 ImportError。
    已改名 `fselect.py`。新建模块前先跑一句：
    `python -c "import sys;print('名字' in sys.stdlib_module_names)"`。

19. **第三方库不是线程安全的**（2026-09-12）— 新浪日线接口内部用
    `py_mini_racer` 跑 JS 解密，多线程并发调用直接让 V8 **进程级 FATAL 崩溃**
    （`Check failed: !IsConfigurablePoolInitialized()`），不是抛异常，
    try/except 接不住。改用多进程，每个进程一个独立 V8。
    凡是底层带 C 扩展或嵌入式解释器的库，上并发前先查线程安全。

20. **限流是累积配额，不是瞬时速率**（2026-09-12）— 腾讯日 K 在本机短时间
    打 500+ 请求后限流数十分钟。第一版回填给每只各自退避重试 4 次
    （每次 25s 超时），结果一批 120 只跑满一小时还拉不到东西 —— 因为
    120 只各自把 4 次重试跑了个遍，全在撞同一堵墙。
    **限流要全局熔断**（连续失败到阈值就整体停下等配额），不是逐个重试。

21. **末尾裁剪的范围写错了会静默清空整列**（2026-09-12）— `label_top` 里
    `y[n-horizon:] = nan`，horizon = window×3 = 60。序列短于 60 天时
    **整个数组**都成了 NaN，见顶标签一个都出不来，而且不报错。
    自测的「见顶标签有命中」就是为了钉住这个。
    凡是 `arr[n-k:]` 这种写法，先想清楚 k > n 时会发生什么。

22. **「补数据」那一步其实什么都没补**（2026-09-15 发现）— 晚间流程第 2 步调
    `backfill.py --stage sina`，而那个 stage 是按 `done_sina.json` 断点续传的
    一次性回填：全部代码都 done 之后它只把旧分片重新合并一遍，一根新 K 线
    都不拉。要不是 09-14 机器没开机，当天 16:30 就会拿 09-11 的数据重算、
    把 09-11 的清单再发一遍，而且 run_meta 日期对不上「今天」，每 30 分钟
    重试一次就重发一次。现在 `--stage update` 走腾讯批量快照追加当天一根
    （秒级，单位按板块核对、除权整段重拉），追加不到目标日就**不出清单**。
    流程里每一步「跑完了」都要有产物日期的核对，不能只看退出码。

23. **两个入口各起一个实例**（2026-09-14）— 用户 08:43 在控制台点了「早盘选股」，
    08:45 计划任务也到点起了一个，`--if-needed` 只查「跑完没」不查「在跑没」。
    两个进程各采各的样、各发各的信，两封一模一样的邮件同一秒到。
    现在 `state/lock/<flow>.json` 是进程锁，任何入口都先拿锁。

24. **停一条线要把三层触发都停干净**（2026-09-12 ~ 09-14）— 本地化时注释掉了
    GitHub cron、停用了本机的派发任务，但 Cloudflare Worker
    （`tools/external-trigger/`）没动，它每天 17:05 BJT 继续派发已经取消的
    形态扫描，09-14 还发了一封形态邮件。控制台以前只查 workflow 文件里有没有
    cron，看不见 Worker。凡是「从外面戳 workflow_dispatch」的东西，都记在
    OPERATIONS.md 第五节，停线时对着那张表逐个关。

25. **低频数据按报告期对齐就是偷看**（2026-09-15）— 股东户数的可用日写成
    「报告期 + 15 天」，实测 68208 条公告里 99.7% 晚于这个日子：中位滞后
    50 天，年报里的户数要到次年四月底才公开。模型平均提前一个多月「知道」
    户数变化，而这一组特征重要性排第二。数据本身没错，错的是**时间**，
    所以 check_lookahead 那种「纯噪音标签学不会」的测试抓不住它。
    东财的表里本来就有「公告日期」列，现在按它对齐；selftest_breakout
    用一条假公告钉住「公告前看不到、公告当天起可用」。
    同一处还有个更隐蔽的：`gdhs_stale_days` 拿 merge_asof 之后左表的日期
    减自己，**永远是 0**，一个常数特征在筛选那一步被静默丢掉，没人发现
    「数据有多旧」这个信息从来没进过模型。凡是 merge_asof，右表的键要另存
    一列再用。

26. **准入条件写在配置里、印在面板上，却没有一处代码执行它**（2026-09-15 全面
    审计）— `min_auc_amount_wan`（竞价额 ≥ 300 万）只被拿去数板块成员，
    `hard_reject` 里没有它，17 个交易日里 6 只低于 300 万的票进过前 10，
    面板准入行还写着「竞价额 ≥ 300 万」。同一批查出的还有：`limit_pct` 漏了
    北交所 920 段（按 10% 算，假涨停判据、斜率归一全错）；抢救模式把
    `auc_ratio_min` 置 0 后 `f_volume` 除零，抢救模式从没跑通过；公告黑名单
    传的日期带横杠，接口按 8 位切，返回全库 500 页白跑十几分钟，然后匹配的
    列还是「名称」，从上线起一次都没命中。**每条准入/剔除规则都要有一个
    自测用例真的碰到它**，selftest 的 `mk()` 默认值绕开了所有这些线。

27. **退出码 0 不等于做了事** — enrich 有四条「没发信但 return 0」的分支，
    local_run 只看退出码就推 `sent` 标记，云端据此让位，结果谁都没发。
    现在真发出去才落 `out/mail_sent.json`，标记只认它。同类：试跑（--dry）
    照写 `run_meta.json`，计划任务据此判「今天跑完了」整天跳过 —— 现在
    run_meta 带 `dry` 字段。

28. **机器睡着再醒来，等待循环会「立即执行」** — `sleep_until` 到点已过只打一行
    warning 就放行，笔记本 09:00 合盖 09:40 醒来会拿连续竞价当竞价采样发出去
    （违反硬约束 3）。现在 T1~T4 采样前都判一次 09:30，过了就放弃并告警。

29. **read_json 会把 "002652" 读成 2652** — 清单经 to_json 落盘再 read_json，
    代码列被推断成整数，邮件里丢前导零。没暴露只因两次真实运行全是
    688/920/600 段。读回来一律 `dtype={"code": str}` 再 zfill(6)，自测钉住
    往返。同类的静默变形：`count_streak` 按自然日跳周末，每个法定假日让
    连续天数整榜归零（现在按交易日历回数）。

30. **回测口径和生产口径差一点，成绩就不是同一件事** — 走向前的训练集紧挨
    测试月的 20 天里，标签是用测试月的最高价算的，没净化（生产的
    `TRAIN_END_GAP=25` 是净化过的）；筹码网格用整段序列的 min/max，格宽
    由未来最高价决定；回填表的 `sector_members` 数整个候选池而线上数过了
    初筛的（回填里 94.6% 的行 f_sector 饱和，线上 26.9%）；vscore 对 NaN
    量能不剔除而 score.py 剔除，404 天里 159 天的目标函数和参数无关。
    这些没有一个会报错。每次改口径，把「回测/训练用的量」和「生产用的量」
    并排写出来对一遍。

31. **让 LLM 深挖要给它预算，也要给它收尾的机会**（2026-09-16 学习会诊上线）—
    Opus max 拿到「把这个角度挖到底」的指令会一路查下去：第一次冒烟跑到 41 轮
    还在查数据，`--max-turns` 一到就 `error_max_turns`，十分钟 $5.2 的分析
    一个字都没留下。光调大步数没用，它会填满任何预算。两手都要有：
    提纲里写死「最多 25 次工具调用，第 20 次后开始写结论」，代码里步数到顶
    或看门狗超时都 `--resume` 同一个会话再问一次「不许再查，现在就按 schema 输出」。
    主审的超时还要按「想多久」算而不是「查多久」：它不查数据，420 秒照样被杀。

32. **自动实验要能识别「什么都没测」**（2026-09-16）— 会诊的特征消融跑了两次
    十分钟的空转：一次是 `_known_features()` 里 import 失败返回空集，
    校验写成 `if known and ...` 被静默跳过，于是拿一个根本不存在的特征名去消融；
    两次的结果都和基线**逐位相同**，而过闸判据是「不比基线差」，于是空转被
    判成「通过」。凡是 A/B 实验，先断言「A 和 B 真的不一样」（这里是入模列数
    变了没有、成绩是不是逐位相同），否则「通过」只证明了实验没做。

33. **同一天的票不是独立观测**（2026-09-16 会诊的统计视角指出）— 17 个交易日、
    451 只过准入的票，按票数算标准误等于假装有 451 个独立样本，六个维度乘以
    五个分档，总有一个「显著」。板块和大盘是当天所有票的共同因子，正确的做法是
    **先按天求均值、再对天求标准误**。证据包里每个切片都带 `se_day_clustered`
    和 `n_days`，就是为了不让下一轮分析再被这个骗一次。

    **这一条当晚就自己被自己骗了一次，值得记下来。** 上面这段原本写的是
    「量能维度的价差 −0.91 个百分点，按票数算约 2.0 个标准误（像是真的），
    按天聚类只有 1.5 个」。那个 1.5 = 0.913 / 0.613，**分子是把 451 行池化
    求的均值，分母是按天聚类的标准误**，两个不同的估计量相除。诚实的按天配对
    结果是 −0.520 ± 0.613（t=0.85）；而「按票数算 2.0 个标准误」也不对，
    Welch 两样本给的是 1.83。

    所以这条教训升级成两句：

    - **标准误按天聚类**（原来那句）。
    - **点估计必须来自同一条按天序列**。只堵分母不堵分子，比值照样没有意义：
      2026-09-16 晚实测，六个维度里 gap / sector / continuity 三个的**符号**
      在两种算法下相反（gap 池化 +0.451、按天 −0.647），而当天六路 LLM 里有
      两路就是照着池化的符号下的结论。分档表同病：gap_pct 3-4 档池化 +0.093、
      按天 −0.836。
    - 附带一个同源问题：分组（高三分之一 vs 低三分之一）要**按天切**。
      按全样本切的话，某天可能只出高组不出低组，板块维只剩 12 天、连续性只剩
      6 天能配成对，17 天的数据配出 6 个点还叫「按天聚类」。

    现在 `evidence.py` 里点估计一律取按天序列的均值，池化值另起 `_pooled`
    后缀保留（它回答的是另一个问题），t 值在证据包里直接算好，
    `selftest_learn.check_estimator_pairing` 用 AST 钉住「凡是带
    `*_se_day_clustered` 的记录，配对的点估计必须引用按天序列」。

34. **同一个概念有两份实现，迟早分叉**（2026-09-16 全仓审计，155 条里最密的一类）—
    教训 30 说的是「口径差一点成绩就不是同一件事」，这一条说的是**为什么会差**：
    训练侧写一份、生产侧写一份，两边都能跑、都不报错，然后各自演化。
    这一轮抓到四处，形态一模一样：

    - **撮合价取错列。** 回填拿 `stk_auction_o` 的 `close` 当撮合价，而那根 bar
      是「09:25 撮合价 -> 09:30 之后」：`open` == 日线开盘 99.4%，`close` 只有 56%
      （219 万行）；对线上真采样更是只有 42.7% 对得上。按 `close` 算出来的
      `gap_pct` 混了开盘后的涨跌，和标签 `r = close/open − 1` 直接相关。
      修法：只 merge `open` 和 `amount`，撮合之后的四列**一列都不进表**
      （留着就会有人再用），外加 `check_auction_price` 当哨兵（不一致率
      0.23%，超 1% 就抛）。
    - **轨迹造代理值。** 回填拿竞价段的 开盘/vwap/收盘 顶替 T1/T2/T3，
      实测代理值和线上真值没有关系：`corr(slope)` −0.03、`corr(dive)` +0.008、
      `monotonic` 一致率 50%（抛硬币），尾盘跳水 ≥2pp 线上 4.53% vs 回填 0.126%；
      而它和当天 open->close 收益相关 **+0.15** —— 因为它算的就是开盘后的涨跌，
      是标签的一部分。修法：宁可给中性值也不给假信号，`t1=t2=t3=gap_pct`、
      `slope=dive=0`、`monotonic=False`，和线上 `traj_ok=False` 同一口径；
      并且 `sources.restrict_box` 把 trend/volume 两维在箱里钉死，
      优化器一步都迈不出去。
    - **候选池两套规则。** 生产是「昨日涨停 / 昨涨≥5% / 昨日换手≥5% / 昨日成交额
      前 600」，回填把「换手≥5%」换成了一条生产根本没有的 `amount_ratio_5d≥1.5`：
      8 个重叠日两个池子**日均只重合 70%**，回填 24.0% 的行靠那条独有规则进池，
      而生产每天约 21% 的准入候选靠换手率进池、回填里没有同类样本。
      优化器的「当天竞争对手集合」和生产不是一个集合，学出来的权重就不是给
      生产用的。修法：两边共用 `premarket.include_mask`，阈值一律从 config 取。
    - **「前 10 名」两套定义。** 生产是 `score.py::rank` + `run_auction.select`
      （未被硬性排除**且** `round(score,1) >= min_score`，再取前 `top_n`），
      学习线只用 `~rej` 取前 K：404 天里 97 天（23.5%）两张榜不是同一批票，
      在线 17 天里 4 天不同（09-11 池 10 只 / 实发 5 只，09-14 15/8，09-16 12/6）。
      起涨预测那条线是同一个病的另一半：验收走 `daily_topn`（每天固定前 10、
      无 97 分门槛、无板块系数、无风险剔除），生产走 `stage_scan`，同一份逐月
      滚动打分前者 11.16%（n=2070）、后者 12.64%（n=783），板块最强/最弱从
      1.63「通过」变成 6.20「重度不通过」——一个假阴一个假阳。
      修法：`optimize.production_order`（早盘）、`validate.pick`（起涨）
      各自是唯一的一份实现，生产和验收都调它。

    还有一个更小但更典型的样本：「稳步抬升」。生产写
    `t1 <= t2 + 0.05 <= t3 + 0.10`，回填写严格 `T1<=T2<=T3`，同一列两种定义
    拼进一张训练表。那 0.05 还是个**按价格漂**的容差：18 个快照日里 461 行
    （占 `monotonic=True` 的 5.51%）靠它白拿 +0.15 趋势分，10 元票回落一个 tick
    就出局、100 元票回落 5 个 tick 仍算「稳步抬升」。现在只有
    `score.is_monotonic` 一份实现，`MONO_EPS=1e-9` 只吸收浮点噪声。

    **判据很简单：同一个名词在两个文件里各算一遍，就是一个待修的 bug，
    哪怕今天两边算出来一样。** 修法一律是抽出唯一实现两边共用，再用自测
    钉住（`selftest_train` 和 `selftest_breakout` 里那几条 AST 断言就是干这个的）。

35. **规则指纹漏掉一维，防呆就是摆设**（2026-09-16 晚，批准第一条会诊提案当场
    引爆）— `export.py` 开头写着「不能拿旧规则的成绩给新规则背书」，
    并且真的有一道防呆：规则和成绩表实测的那条不一样时，邮件打星号并写明。
    但那道防呆比的是 `(SCORE_MIN, CAP_A)` 两个数，而当天批准的是
    **板块系数** `BOARD_ADJ.star` 1.27 -> 1.0 —— 它一个字都没碰那两个数，
    却把 162 个出榜日里的 77 天换成了另一批票（名额 696 -> 566，科创席位
    211 -> 37）。防呆判「同一条规则」，邮件照常声明「口径和每天发的清单一致」。

    **判据：凡是会改变「谁上榜」的维度，都必须进规则指纹。** 分数线和上限
    只是收紧放宽（同一个排序上切一刀），板块系数是**重排**，危害大得多，
    反而是它没进去。现在 `run_meta` 落 `board_adj`，`export._same_rule()`
    拿它和 `window_grid.json` 里那一跑的系数比，`truth.validation_by_board`
    的缓存也按规则失效（以前只看文件时间，改系数既不动 parquet 也不动缓存，
    按板块加权的期望会永远停在旧系数上）。

    同一轮还暴露了两件连带的：

    - `tools/update_perf.py` 的默认臂是 `rolling`。生产用的是 fixed，
      一次例行「刷新常量」就把另一套策略的数字写进了邮件（当天真发生了）。
      默认改成 fixed，并加守卫：产物的板块系数和生产对不上就拒绝写。
    - 满员日/非满员日那两组常量一直是人手算了手填的，规则一换没人会想起来
      重算（教训 34 的又一例）。现在并进 `update_perf.cap_split()`，
      从 STREAK_PERF 的同一份缓存算。
    - `STREAK_PERF[4]` 这种按下标取也是同类：新规则下连续 5 天一个样本都没有，
      成绩表从 5 档变成 4 档，下标 4 会静默取到另一档。改成 `perf_row(k)` 按
      连续天数查。自测里写死「p=0.800 的科创票该上榜」也是同病 —— 那是
      star=1.27 才成立的，改系数后测试红了而规则一个字没变。

36. **「批准一个提案」不是一次写文件，是一条流水**（同上）— 会诊批准把
    `BOARD_ADJ` 写进 `state/breakout/overrides.json` 之后，生产当场生效，
    而成绩常量、按板块命中率缓存、邮件文案、实验日志全部还停在旧规则上。
    批准这类覆盖必须连带跑完：`exp_window.py --refit` -> `tools/update_perf.py`
    -> `truth.validation_by_board(refresh=True)` -> 自测对账 -> 文档。
    少跑任何一步都不会报错，只会让邮件里的数字悄悄属于另一套规则。
    （2026-09-27 起「批准」这条路随学习会诊归档，只剩手改 overrides.json，
    手改也是同一条流水。）

37. **停一个系统之前，先查它顺手替别人做了什么**（2026-09-27 归档早盘系统）—
    早盘那条 `auction.yml` 是全仓库**唯一**发布 Pages 的 workflow，起涨预测的
    面板一直是它每天早上顺手发上去的；`state/regime_daily.jsonl` 和
    `state/breakout/truth.json` 的**唯一**写者是学习会诊（每周一次），而起涨预测
    邮件里的「近期全市场基准」和控制台首页的清单图读的就是它们。只停早盘不接手，
    这两件事都不会报错：Pages 上的起涨预测面板从此停在归档那天，邮件里的基准
    一周比一周旧。查法是反过来列：**留下的线读的每一个产物，写者是谁**。
    现在 Pages 由 `pages.yml` 推送触发发布，truth / regime 由 `local_run.flow_breakout`
    每天发信前算（`truth_and_regime`，fail-open）。

38. **补跑逻辑要有下界：新线上线那天，计划任务会把「上线前的交易日」当成漏发**
    （2026-09-27）— 长期调整突破的计划任务是周日注册的，那一刻目标日（最近一个已收盘
    交易日）是 09-24，窗口开着、没有 sent 标记，登录触发一敲就会把 09-24 的清单当成
    漏发补一封。不是 bug 的 bug：每一道判断都对，只是没人想过「这条线在 09-24 还不存在」。
    现在 `local_run.START = {"pullback": "2026-09-28"}`，计划任务不补这之前的日子，
    手动照跑；控制台显示「09-28 起每天」而不是「没跑」，排期页的检查清单从它现拼；
    云端 `evening_check` 也读同一份（`start_dates()`），不为上线前的日子发提醒。
    任何「没跑就补 / 没发就提醒」的逻辑，都要先问一句它从哪天起才该有。

39. **模型指纹连 docstring 都算**（2026-09-27）— 起涨预测的 `feature_fingerprint`
    对 `features.py chips.py label.py build.py` 四个文件取 `ast.dump` 摘要：`#` 注释
    不进 AST，但 docstring 进，任何一行代码（哪怕只是日志格式）也进。清理残留时改了
    chips.py docstring 里一句过时的话、给 build.py 加了日志时区设置，指纹就变了，
    e2e 的试跑当场把模型重训了一遍（fit_date 从 09-17 跳到 09-28）。已撤回：两个文件
    还原，更正改用 `#` 注释，build.py 的日志时间留本机时间（selftest_gui 写明例外）。
    这四个文件只在真要改特征口径时动；动了就按教训 36 那条流水走。

40. **数据源表里的一行说明写错了，下游照着用了半个月**（2026-09-28）— 5b 那张表把巨潮
    `stock_hold_change_cninfo` 写成「全市场减持，带公告日」，实际是**股本变动**表
    （5649 行的「变动原因」是定期报告、回购、限售股上市，没有一条减持）。起涨预测的
    `risk_filter` 照着它做「近 30 天有减持公告」：只认变动原因带「减」字的行，于是从上线起
    一只减持的票都没剔过，邮件却一直写着「风险剔除（ST / 减持 / 解禁）」（教训 26 同一类）。
    长期调整突破加减持剔除时拉数据核对才发现，新写的 `corp_events.py` 用东财的减持公告和
    减持记录；用户同意后起涨预测也改用同一份判据（`recent_reduction_reasons`，全市场
    30 天拉一次，十来个请求）。换源当天拿 09-24 的清单 A 回头核，10 只里就有 1 只
    （300829，09-24 公告股东减持结果）按规则该剔而没剔。selftest_breakout 用 AST 钉住
    「不再调用 stock_hold_change_cninfo」。
    **表里写的是「用途」，用之前拉一次看看列和取值**，别只看名字和说明。

41. **恢复产物的那一下把模型文件弄坏了**（2026-09-28）— 这台机器 `core.autocrlf=true`，
    `git checkout HEAD -- state/breakout` 会把文本文件的换行改成 CRLF。JSON、HTML 无所谓，
    LightGBM 的 `model.txt` 不行：换行一变就 `Model format error, expect a tree here`，
    起涨预测打不了分。e2e 试跑后按惯例 checkout 回去，模型就这么坏了，而且不报错，
    要等下一次打分才炸（当天是验证减持换源时的试跑先炸出来的，正式运行还没碰到）。
    修法：按仓库里的 LF 原样写回（逐字节比对 blob），`.gitattributes` 给 model.txt 标
    `-text`（git 进出都不转换换行），selftest_breakout 用 `git check-attr` 钉住。
    **凡是被原生库按行解析的文件，都不能交给 autocrlf。**

42. **重试读的是旧账，等于没重试**（2026-09-29）— 中秋后第一个交易日 09-28，30 只票
    除权除息，要从新浪整段重拉；16:30 起涨预测跑的时候新浪还没出当天 K 线，这 30 只加上
    27 只上市不满 60 天的新股（新浪整段重拉要 ≥60 根，天天都算没拉到）共 57 只记进
    `update_status.json` 的 short，超过 50 只的上限，不出清单。这一步没错。错在后面：
    每 30 分钟的重试进 `stage_update`，看到日线已覆盖、当天的账已经在了，**直接 return**，
    流程读的还是 16:30 那份 57 只，一整夜 32 次重试全是同一个结果，清单到次日 08:10
    手动跑才出来（那时 30 只一次就全拉到了）。现在账上有 short 就只重拉那几只、拉到的从账上
    划掉；还没拉到的不落分片（`refetch_codes(only_complete=True)`），否则新的整段分片会把
    快照补的当天那根清掉。selftest_breakout 钉住「重试真的重拉」。
    和教训 15 同一类：**重试之前先问一句，这次重试和上次有哪一点不一样。**

43. **一个请求挂住，整条线跟着挂一夜**（2026-09-29）：16:30 起涨预测补日线，从新浪整段
    重拉 43 只，进程池里一个 akshare 请求没带 timeout（`stock_zh_a_daily` 裸调
    `requests.get`），连接半死就一直等。`ProcessPoolExecutor.map` 不返回，backfill 不退出，
    local_run 的 `py()` 陪着等，一共 14 小时，清单次日 06:31 手动重跑才发出去。
    三道本该兜底的都没兜住：计划任务 `IgnoreNew`，3 小时内不起新实例；3 小时后起了，
    run_local.cmd 往被占着的日志里 `>>` 失败，python 根本没启动，退出码还是 0（实测）；
    就算起了，进程表里那个卡死的 local_run 一直算「在跑」，锁过期也没用。
    长期调整突破等了 45 分钟自己补了日线，照常发出，所以只丢了一条线。
    现在每一层都有尽头：第三方库的 requests 补默认超时（`ds.http_timeout`，30 秒）；
    新浪进程池每只最多等 10 分钟，等不到就结束池子、按没拉到算（`backfill._sina_map`）；
    `py()` 每一步有时限（`local_run.STEP_LIMIT`，AST 钉住每次调用都带），超时结束整棵
    进程树；`_git` 180 秒；整条流程总时限 `MAX_RUN`（两条线都是 6 小时；起涨预测 2026-10-11 从 5 改 6，
    加了重估链和 AI 复盘两步，`arm_deadline` 到点结束自己）；下一次触发看到跑超了 `MAX_RUN` 的同线实例就
    结束它、接手（`take_over_stuck`）；run_local.cmd 写不进主日志就换 `_busy.log`。
    同一天还改了两处「开着机也不出清单」：新股不再算进 50 只的上限（09-28 的 57 只里
    27 只是新股）；补跑到目标日次日 07:00 还超上限，就把没补齐的剔出清单照发
    （`SHORT_LATE`，邮件抬头印「日线没补齐不参与 N 只」）。用户的要求是
    「只要开机，就发清单」。
    教训 15 说失败恢复要能从失败中恢复；这一条是另一面：**「卡住」不是失败，
    不会触发任何重试，必须有一道时限把它判成失败，而且下一个实例要能接手。**

44. **路径写成模块常量，自测改不到它**（2026-10-07 ~ 10-08）— 重训验收的状态文件写成
    `REFIT_STATUS = STATE / "refit_status.json"`，导入时就定死。自测照惯例把 `daily.STATE`
    换成临时目录，这个常量还指着生产目录，于是自测里 7 列假数据的「验收不过」写进了生产文件、
    被流程提交，10-08 的起涨预测邮件抬头误印「沿用旧模型」。教训 17 的又一例，形态更隐蔽：
    自测**有**重定向，只是没覆盖到。现在凡是写 `state/` 的路径一律写成函数（调用时按 STATE 算），
    selftest_breakout 钉住「生产的状态文件没被自测碰过」。

45. **兜底只认一条路，另外两条路照样丢**（2026-10-16）— 除权票新浪还没出当天 K 线时，
    stage_update 用快照补一根（教训 42 那套）。但进整段重拉的不止除权：停牌缺口、股本漂移两条路
    **不 continue**，快照那根已经进了 `_upd`，重拉没到目标日时 `_ref` 分片照样整段权威把它清掉，
    而兜底只查除权那条路的 pend。当天 8 只票（002683 300148 ...）就这样从候选池静默消失；
    前一天刚上线的 merge_check（AI 提案 2026-10-09-daily-3）当场抓到。现在兜底行取「pend 或已追加的快照行」，
    selftest_breakout 的 check_update_gap_refetch 用晚一秒落盘的假 `_ref` 分片钉住（同一秒落盘时文件名按字母序
    ref < upd，测试会假通过）。**凡是「整段权威」的覆盖，要列出所有会走到它的入口，逐个问一句当天那根还在不在。**

### 本地为主、云端托底（2026-09-15 起）

用户方针（2026-09-15 定）：**手动 > 本机自动 > 云端。** 控制台手点随时优先；
到了自动开跑时刻（起涨预测 16:30、长期调整突破 17:40，北京）没手点，计划任务
自己跑；两条线云端都算不了（数据在本机），本机根本没跑的话云端 20:30 只发提醒。
全部细节在 OPERATIONS.md 第三节，协议在 `src/local_run.py` 模块注释，控制台
「排期」页显式列出规则和当下判定。要点：

```
tools/gui.cmd          控制台，桌面「A股流水线」指向它。手动跑用这个
tools/setup_tasks.ps1  四个计划任务的唯一定义，改排期改它再重跑
DailyReport-Local-Evening    起涨预测。08:30Z 周一到周五起每 30 分钟，共 16h（北京 16:30 起）
DailyReport-Local-Pullback   长期调整突破。09:40Z 周一到周五起每 15 分钟，共 15h（北京 17:40 起）
DailyReport-Local-Sync       每天每 30 分钟只拉远端
DailyReport-Local-Events     12:00Z 每天起每 30 分钟，共 12h（北京 20:00~次日 07:30），存事件数据
```

- **目标日**：两条线都是最近一个已收盘交易日，窗口跨午夜到次日 08:30
  （`local_run.FLOWS`，上界小于下界即跨午夜，第五项是自动开跑时刻）。
  机器整天没开、美东晚上才醒也能补出当天清单。`local_run.START` 是每条线的
  上线日，之前的交易日计划任务不补（教训 38）。
- **17:58**：长期调整突破扫描几秒钟，跑完 `pullback.stage_send` 按墙钟等到
  `config.yaml` 的 `pullback.send_at`；晚于它才跑完（没开机）就立即发，晚 15 分钟以上
  邮件顶部写「补发于」。试跑（`--dry`）带 `--no-wait` 不等。
- **进程锁** `state/lock/<flow>.json`：控制台按钮和计划任务同一入口，后来者退出 0。
  2026-09-14 两边各起一个竞价线，发了两封一样的邮件。
- **卡死看门狗**（教训 43）：每一步子阶段有时限（`STEP_LIMIT`），整条流程有总时限
  （`MAX_RUN`，必须盖得住各步时限之和，selftest_gui 钉住）。跑超 `MAX_RUN` 的旧实例
  不算「在跑」，下一次触发结束它并接手；run_local.cmd 写不进主日志时换
  `tools/local_flow_<线>_busy.log`（再不行换带时间戳的）。
- **日线写锁** `state/lock/daily_update.json`：两条线都会去补 `data/breakout/daily.parquet`
  （`backfill.py --stage update`，merge / refresh / sina 三个入口也拿同一把）。
  长期调整突破先看补到没有（`daily_ready`，和起涨预测同一份闸），起涨预测在跑就等它，
  都没补就自己补一次。合并后的日线表先写临时文件再换名，读的一方看不到半截文件。
- **云端**：`evening_check.yml` 20:30 查 origin 上两条线目标日的 sent 标记，
  缺哪条就在一封提醒里写哪条；`pages.yml` 推送触发发布面板。
- **三层触发都要管**：GitHub cron、本机计划任务、Cloudflare Worker
  （`tools/external-trigger/`）。停一条线要三处都停。

跨时区排期的坑，改时刻前先算一遍（2026-09-16 实测纠正）：

- **计划任务的时刻是绝对锚定的，北京时刻不会漂。** `New-ScheduledTaskTrigger -At`
  会把**注册那一刻**的 UTC 偏移烘进 StartBoundary，微软文档说带偏移就无视本机
  时区和夏令时设置。所以漂的是美东墙钟，北京时刻稳定。**真正的坑是「换个季节重跑
  setup_tasks.ps1，北京时刻会整体差一小时」** —— 脚本现在一律按 UTC 写
  （08:30Z / 09:40Z / 04:15Z，+8 就是北京），注册季节影响不到排期。
- `DaysOfWeek` 按**本机**日期数。08:30Z / 09:40Z 在美东是同一天凌晨，北京日期和
  美东日期同一天，写 Monday~Friday；换成跨 UTC 午夜的时刻（比如归档前早盘的 22:00Z）
  就要改成 Sunday~Thursday。

反复重试是因为笔记本可能整段时间不在线（2026-08-27 漏发过一次）。
重试安全的前提是 `local_run.py --if-needed` **幂等**。闸门（`if_needed_skip`）：
周末（两条线窗口都跨午夜，实际不挡）/ 上线日之前 / 已经在跑 / 目标日跑完了 /
不在开跑窗口或没到自动开跑时刻。节假日不单独挡：目标日就是节前最后一个交易日，
早就跑完了。

- **「跑完了」的判据**：`run_meta.json` 的日期对得上**且**有
  `state/sent/<线>_<目标日>.json`（两条线都在 `SENT_REQUIRED` 里）。试跑不写 sent 标记，
  所以真跑完再点一次试跑、run_meta 被标成 dry，也还认得出是跑完了。

**同一天不会重复发信**：`flow_breakout` 和 `flow_pullback` 进场先看 `done_for`，
跑完并发过信就直接退出 0。真要重发，删掉 `state/sent/<线>_<日>.json`。

**两条线共用一个 git 工作区**，所以 pull / commit / push 全部包在
`git_lock()`（`state/lock/git.json`）里；推送冲突走 `merge -X ours`，
**不再用 `rebase --autostash`** —— 锁串得住 git 命令，串不住对方正在写的产物，
autostash 会把对方没提交的当天面板还原成前一天，而推送只报「没有需要提交的产物」。
同一个工作区也是开发用的：`DailyReport-Local-Sync` 每 30 分钟 `pull --rebase --autostash`
一次，大改动做到一半别放着过夜。

推送必须自愈，见历史教训 15。`state/push_status.json` 记录上次推送
成没成，控制台总览页读它——失败要有一个**能被界面查询的对象**，
只写日志等于没写。

`SKIP_MAIL=1` 环境变量让 send 阶段生成全部产物但不发邮件，本地试跑用它。判定只有
一份实现 `mailer.skip_mail()`：**只认 `1` / `true`（不分大小写，两端空白忽略）**，
`0` / `false` / `yes` / `no` / 空 / 不设 一律照发。2026-09-16 前四处各写各的，
往 `tools/local.env` 里写一行 `SKIP_MAIL=0` 想「明确开启发信」，三条线会全部静音。

计划任务一律经 `tools/headless.vbs` 起（wscript 无控制台），
直接指到 cmd.exe 会闪黑框，任务设隐藏也没用。

### 外部调度器一律当成不可靠

GitHub cron 实测连续两天严重延迟或整段丢失（08-24 延迟 97 分钟，
08-25 前四班全部未触发）。设计原则：

- **job 内自旋等待到精确时刻**，触发时刻只决定「来不来得及」，不决定采样时刻
- **提前量堆在最早那个入口上**，不是靠加入口个数。平台拥堵时所有 schedule
  事件一起顺延，一堆挤在一起的入口等于一个入口
- **本机计划任务是主力触发**（`tools/setup_tasks.ps1`），跨时区排期两个坑：
  计划任务的时刻是绝对锚定的（StartBoundary 烘进了注册那一刻的 UTC 偏移），
  所以北京时刻不漂、但换季重跑注册脚本会整体差一小时 —— 现在一律按 UTC 写；
  跨 UTC 午夜的时刻，美东的星期几和北京的星期几差一天（归档前的早盘就是这样）

## 长期调整突破的领域知识（2026-09-27）

### 用户的规则和量化口径

用户原话三段（「最好」的都只排序，不决定入选）：

| 段 | 用户原话要点 | 量化（config.yaml pullback 段） |
|---|---|---|
| 横盘 | 3 个月以上，低成交量、窄幅震荡 | 首阳前 60 个交易日：收盘价最高/最低 ≤ 1.30；首阳量 ≥ 这 60 日均量 × 3，且大于其中任何一天 |
| 首阳 | 倍量（≥ 前一日 1.5 倍）涨停（沪深主板）；或 ≥10% 且 1.5 倍量（科创/创业/北交所） | 主板 60/00 涨停；30/68/8/4/9 段涨幅 ≥10%；量 ≥ 前一日 × 1.5 |
| 调整 | 随后两到三个交易日开始缩量调整（最好缩至首阳一半以下），不跌破首阳最低点或开盘价 | 2~10 个交易日；每天量 < 首阳、均量 ≤ 首阳 80%；最低价 ≥ 首阳最低价；收盘 ≤ 首阳最高价 |
| 二次进攻 | 再来一根倍量大阳线突破前高（量最好超过首阳），收盘超过首阳最高价 | 调整后**第一次**收盘站上首阳最高价那天：同样的大阳线定义 + 量 ≥ 前一日 × 1.5 |
| 剔除（2026-09-28） | 剔除近期有股东减持或者定向增发的股票（定增价格已经确定的除外） | 往前 90 天有减持公告 / 减持记录；往前两年有没发完、没终止、竞价定价的定增。按公告日判 |
| 清单（2026-09-28） | 只有满足条件时才列入，否则宁可为空；入选的加上前期调整的天数 | 「调整中」观察名单去掉；每只带前期调整天数（首阳前收盘价待在 30% 振幅里的交易日数） |
| 两份清单（2026-09-28 下午） | 清单 A 走完横盘 → 首阳 → 缩量调整 → 二次进攻；清单 B 二次进攻前，走完横盘 → 首阳 → 缩量调整 | B：缩量调整满 2 天、均量 ≤ 首阳 80%、到目标日还在 10 天窗口里、没收盘站上首阳最高价；剔除同 A |

几处必须由我们来定、而用户可能会问的：

- **「低成交量」对首阳说话**。和「此前 120 日」比会漏掉长期地量的票（601326 横盘日均
  换手 0.5%，因为更早更冷清被判不合格），和全市场比会系统性排除小盘。用户的意思是
  「冷清很久、突然放量」，所以量化成「首阳量 ≥ 横盘均量 3 倍且是 3 个月来最大量」。
- **「最低点或开盘价」取最低点当硬门槛**：开盘价 ≥ 最低价恒成立，「或」取宽的那个；
  不破开盘价放进加分项（`adjust.floor: open` 是更严的开关）。
- **第二根大阳线和首阳同一个定义**（用户原话「以此为基准：第一根大阳线」「再次来一根」）。
  代价是主板第二根也要涨停，频率偏低；`trigger.big: loose` 放宽成「涨幅 ≥5% 的阳线」，
  回看从 54 次变成 109 次（剔除减持 / 定增之后）。
- **「量超首阳」只排序**：用户两次都写的是「量能最好超过」。改成硬条件的话三年 66 次
  （剔除前）只剩 35 次。
- **「近期减持」取 90 天、含减持计划**：预披露、进展、结果公告都算，交易所的减持记录也算；
  公司卖回购股、「期限届满未实施减持」「承诺不减持」不算。
- **「定增价格已经确定」**：已经发完（发行结果 / 上市公告书 / 竞价结果），或者锁价
  （董事会决议公告日定价、直接写死价格）。还在走流程又是竞价定价的才剔；认不出定价方式
  按价格没定处理。北交所上市的公开发行方案、年度「授权简易程序定增」不是定增。
- **第一次站上首阳高点就是考卷**。那一天量不够、不是大阳线，这段形态就作废，
  不等下一次 —— 否则「突破」可以在任何一次反弹上补认，调整期就没有了意义。

### 频率：大多数交易日是 0 只

2023-08 ~ 2026-09（749 个交易日）按默认口径、剔除减持 / 定增之后回看 54 次，有成立的
交易日 50 天，平均每月约 1.5 次；板块分布 创业板 20 / 北交所 14 / 主板 11 / 科创板 9。
剔除前是 66 次：10 次近 90 天有股东减持，2 次有竞价中的定增（2026-09-28）。
**清单 B 大多走不到清单 A**：三年里进过 B 的 1133 次只有 66 次（5.8%）后来走完二次进攻，
其余多是跌破首阳最低价（446）或 10 天到期（274）。这个比例印在清单 B 下面，别让人把 B 当 A。
09-24 那天 A 0 只、B 6 只；每天新进 B 的约 1.5 只，在榜几天，所以 B 一般是个位数。
日线表更早那段（2023-01 起）只有两三百只票有数据，频率的分母从全市场覆盖齐了
那天起算（`pullback.coverage_start`），以前按全表 905 天算是每月 1.6 次，摊薄了两成。
主板少，是因为主板两根都要涨停，另外三个板块只要 ≥10%。
**空榜是常态，这一点必须写在邮件和面板里**，否则用户会以为流水线坏了。
「之后 20 天怎么走」只是描述（样本内、阈值看过这段历史才定），面板里标了，
不要把它写成预期收益。

### 数据：读本机三年日线，不联网逐只拉

`data/breakout/daily.parquet` 是新浪前复权 + 腾讯快照每日追加，全市场 5500 只 × 三年，
一次读进来 1 秒，整张表扫一遍形态几秒钟。所以回测和生产是同一个函数在同一张表上跑
（`find_events`），生产只取「二次进攻日 == 目标日」的那几行，面板里「三年同口径 N 次」
也从同一次调用里数出来。两个前复权的坑：

- **涨停判定要容 ±1 分**。复权段（最近一次除权之前）的价格被整体缩放再四舍五入，按昨收
  重算的涨停价会差 1 分。全表实测收在最高价、离涨停价「高 1 分」2634 次、「低 1 分」
  2524 次，几乎对称 —— 几乎全是舍入，真「差一分没封住」可以忽略。判据是
  「收在最高价且不低于涨停价 1 分以上」。
- **送转让成交量不可比**。复权只调价格不调量，10 送 10 之后每天的量天然翻倍，会伪造
  「倍量」。流通股本一天变 20% 以上（`guard.os_jump_max`）出现在首阳、调整期、二次进攻
  任何一天，这段就作废；横盘期里的不管（送转只会让横盘均量偏大，是保守的一侧）。
  第一版连横盘期一起挡，把 300461（2026-01-23 标准形态）误杀了。
- **停牌不是缩量调整**。首阳前一天到推荐日之间只要缺了一个开市日（停牌），这段作废；
  首阳是复牌第一天也不算（「倍量」比的是停牌前那根）。开市日 = 有 K 线的票不少于
  **在市**票数一半的日子，不能拿全表行数的中位数比（2023 年初那 96 天会全被当成休市，
  停牌就识别不出来）。第一版没有这道，688693 首阳后停牌 10 个交易日被算成「调整 3 天」，
  三年里去掉 3 次。

### 一个仓库只有一份 Pages 部署

两条线的面板都由 `build_site.py` 凑齐再发布（`pages.yml` 推送触发）。
**不要退回成各自 `mkdir _site && cp`**，那样谁后跑谁把对方的页面冲掉。
两个面板的 stamp 文件在站点根目录会撞名，所以发布成 `stamp-breakout.txt` /
`stamp-pullback.txt`，面板里的 `__STAMPFILE__` 占位符就是干这个的。
根目录 `index.html` 是 build_site 生成的入口页（归档前是早盘竞价面板）。

### GitHub Pages 的 CDN 缓存

响应头是 `Cache-Control: max-age=600`。邮件到了点进去经常还是上一次的面板。
页面改不了响应头，所以让它自己发现过期：轮询 `stamp-*.txt?cb=<随机>`，
不一致就跳到 `?v=<新stamp>`（不同缓存键必然回源）。`panel_style.REFRESH_JS`
是这段脚本，两个面板共用。

## 用户偏好

- 输出中文，简洁，拒绝泛型废话和空洞的风险提示
- 不用 em-dash
- 要具体事实和数字，不要「值得关注」「有望受益」这类词
- 不需要交易建议，只需要清单
- 界面、邮件、日志里的时间一律北京时间：各入口的 logging 换算成 UTC+8，
  `run_local.cmd` 的时间头也是；控制台排期页把 Windows 报的本机时间换算过来。
  例外只有 `breakout/build.py` 的日志（它的源码进模型指纹，见教训 39）
