# llm-eval-kit

给 LLM 输出上秤：字段契约、金标对比、指标、Prompt 对照、**裁判校准**。
v1 任务固定为「招聘 JD → 结构化画像（6 字段）」，目的是把「怎么知道 AI 做对了」跑成可复现的实验。

- 50 条已确认金标：13 条真实 JD + 25 条对抗样本 + 12 条难样本（公司名/团队名已脱敏）
- 22 个单测；纯 Python 标准库；MIT
- **结论（n=50，开发集）**：prompt v3 下 flash 48/50、pro 45/49（1 条空回复）；模型裁判在合成扰动上抓错率 96–100%，在真实错例上抓出 0/2，且与抽取模型共享边界误读

## 快速开始（离线，不花钱）

```bash
bash demo/demo.sh                  # 自动播放：单测 → 快照报告 → 裁判校准 → 在线命令
DEMO_PACE=10 bash demo/demo.sh     # 放慢
bash demo/demo.sh --step           # 每步按回车

python3 -m unittest discover -s tests          # 22 个单测
python3 -m evalkit fixtures/smoke.jsonl        # 12 条构造样本的 smoke 报告
python3 -m evalkit results/prompt-v3_flash.jsonl
```

## 在线跑模型（需要 DEEPSEEK_API_KEY）

```bash
export DEEPSEEK_API_KEY=sk-...
python3 -m evalkit.runner --data data/all.jsonl --model deepseek-flash  --prompt v3 --out results/live_flash.jsonl
python3 -m evalkit.runner --data data/all.jsonl --model deepseek-v4-pro --prompt v3 --out results/live_pro.jsonl
python3 -m evalkit results/live_flash.jsonl --group=source    # 总分 + 按来源分组
```

调的是 OpenAI 兼容的 `/chat/completions`（默认 `https://api.deepseek.com`，可用 `EVALKIT_API_BASE` 改）。
实测 50 条一轮：flash 约 1 分钟 / 输入 4 万 token；pro 约 7–9 分钟 / 输出 2.6 万 token（含推理），偶发空回复（`max_tokens=2048` 被推理耗尽，报告里会单列为「调用失败」，不计入指标）。

## 它回答的三个问题

| 层 | 问题 | 工具里的对应物 |
|---|---|---|
| L1 契约 | 输出格式、枚举、范围对不对 | `evalkit/schema.py` 的 6 字段契约 + `validate()` |
| L2 内容 | 字段值与人工金标一致吗 | `evalkit/metrics.py`：accuracy + Wilson 95% CI、Cohen's κ、ICC(2,1)/ICC(2,k)、MAE、exact match |
| L3 裁判 | 有争议/新样本，让模型当裁判判得准吗 | `evalkit/judge.py`：合成扰动盲判、带金标对照、位置偏差、重复稳定性、真实错例复核 |

“为什么不能只看 accuracy”这个坑，代码里有现成对照：600 个字段判决里 550 个客观为对，一个无脑全判「对」的裁判也能拿 91.7% 一致率，但 κ=0、抓错 0/50。报告固定同时给敏感度、特异度、κ 和分字段表。

## 目录

```
evalkit/
  schema.py      6 字段契约（role_family / salary_min_k / salary_max_k /
                 exp_min_years / edu_req / entry_zero_to_one）+ 校验
  metrics.py     accuracy、Cohen's κ、二次加权 κ、ICC(2,1)/(2,k)（Shrout & Fleiss）、
                 MAE、exact_match、Wilson 区间
  prompts.py     prompt v1 / v2 / v3 版本化存档（改 prompt 新增版本，不覆盖）
  runner.py      调模型（JSON 模式、重试、容错解析、token 统计、--prompt 选版本）
  judge.py       LLM 裁判校准（build / run / pair / report 四个子命令）
  __main__.py    python3 -m evalkit <结果.jsonl> [--group=source] 出 Markdown 报告
  io.py          JSONL 读取
data/
  all.jsonl      50 条评测集合并（13 真实 + 25 对抗 + 12 难）
  jd_eval.jsonl / adversarial.jsonl / hard.jsonl
  README.md      来源、脱敏说明、标注规则、金标修订记录
scripts/
  make_adversarial.py   25 条对抗集生成（可复现）
  make_hard.py          12 条难样本生成（可复现）
results/         快照：prompt v1–v3 × 2 模型、裁判盲判/带金标/位置偏差/稳定性/真实复核
docs/
  prompt_ablation.md     prompt v1→v2→v3 对照与重复运行方差
  judge_calibration.md   裁判校准完整结果与解读
fixtures/smoke.jsonl     12 条构造样本，仅验证代码
tests/           22 个单测（指标、报告、裁判）
demo/demo.sh     离线演示脚本
```

## 数据与金标

50 条全部 `gold_status=confirmed-20261227`，逐条带 `gold_notes`（标注依据、争议点）。要点：

- **正文优先**：平台挂牌与正文冲突时以正文为准（平台「经验不限」+ 正文「5 年以上」→ 5；正文「1-3 年，接受优秀应届生」→ 1）
- **非月薪/面议 → null**；「1万-2万」→ 10 / 20
- **edu_req**：不限 / 大专 / 本科 / 硕士 / 博士；「硕士及以上，博士优先」→ 硕士
- **岗位族按主要职责判**：标题写运营产品经理但职责是产品设计 → ai_pm；定标注规范+培训+质量周报 → ai_ops；按规范执行标注/质检、按量考核 → other；电话续费/课程转化 → sales
- **0→1**：否定句、例外条款 → false；仅出现「搭建」「建设」「体系」不算

完整规则与修订记录见 [data/README.md](data/README.md)。**金标只有一人标注、一人确认，没有第二标注者，因此没有真正的评分者间 κ；无 holdout。**

## 关键结果（2026-12-27）

### 1. Prompt 对照（n=50）

| 模型 | prompt | 全字段正确 | 备注 |
|---|---|---:|---|
| flash | v1（首版，632 字符） | 45/50 | 0→1 否定句、博士枚举出错 |
| flash | v2（规则全写，1294 字符） | 45/50 | 输入 token +73%，没变好 |
| flash | **v3（收缩版，990 字符）** | **48/50** | edu、entry 两字段 50/50 |
| pro | v1 | 45/50 | 同 prompt 早先跑过 49/50 |
| pro | v2 | 44/50（1 条空回复） | 5 条错，有效条 44/49 |
| pro | v3 | 45/50（1 条空回复） | 有效条 45/49 |

- 同 prompt 重复运行：pro 翻转 3 条（49/50 ↔ 45/50），flash 翻转 1 条。**n=50 下 1–3 条的差距不能归因于 prompt 或模型能力。**
- v3 是当前版本：对 flash 两次都改善到 48–49/50；对 pro 三版分不出高下；规则堆满（v2）没有带来收益。详见 [docs/prompt_ablation.md](docs/prompt_ablation.md)。

### 2. 裁判校准（50 条金标构造 50 clean + 50 单字段扰动 = 100 条 / 600 字段判决）

| 裁判 | 模式 | 抓错率 | 放行率 | 一致率 | κ | 漏放 |
|---|---|---:|---:|---:|---:|---:|
| flash | blind（不给金标） | **100%**（50/50） | 99%（546/550） | 99.3% | 0.958 | 0 |
| pro | blind（97/100 有效） | **96%**（47/49） | 99%（529/533） | 99.0% | 0.934 | 2 |
| flash | gold（给金标，对照） | 100% | 100% | 100% | 1.000 | 0 |

- 位置偏差（金标 vs 扰动，A/B 正反各问）：flash 59/60 选对、3% 位置支配；pro 39/39 选对、0% 位置支配（样本 19–30 对，置信区间宽）。
- 重复稳定性：flash 0/180 翻转；pro 3/108 翻转，**全部落在 `entry_zero_to_one`**。
- **真实错例复核**：prompt v3 flash 的真实错字段 2 个（hard-04、adv-23），flash 裁判和 pro 裁判都判成「对」，抓出 **0/2**；同时都误杀 jd08 的 `entry`。合成扰动 100% 抓错、真实错 0/2：裁判和被测模型共享同一种边界误读，**裁判不能替代金标**。详见 [docs/judge_calibration.md](docs/judge_calibration.md)。

## 已知限制

- 50 条是开发集，三个 prompt 版本都在同一批数据上看过结果，v3 的 48/50 是乐观值，没有 holdout。
- 单次运行有抖动（pro ±3 条）；金标单人标注；无第二标注者 κ。
- 裁判与被测模型同属 DeepSeek 系列，未测跨家族裁判；同源偏好未验证。
- 裁判合成扰动的错值是「值级错位」，真实错误是语义边界，前者会高估裁判能力。
- `max_tokens=2048` 时 pro 偶发空回复（已单列为调用失败，不计入指标）；`entry_zero_to_one` 的规则边界（「搭建 MVP」算不算 0→1）仍有歧义。
- 报告只有字段总分 + 按来源/分档分组；还没做成本/延迟表。

## 下一步

1. 新写 15–20 条 holdout（不参与 prompt 编写），锁起来只跑一次，验证 v3 不是过拟合。
2. 把真实 bad case 攒到 50–100 条，作为固定的裁判校准集；换一家模型当裁判做跨家族对比。
3. `entry_zero_to_one` 改「证据句 + 布尔」；`runner` 空回复自动加 max_tokens 重试；报告加成本/延迟表。

## License

MIT
