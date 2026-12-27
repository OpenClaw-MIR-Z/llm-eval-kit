"""生成第二批难样本 data/hard.jsonl（tier=对抗·难）。

第一批 25 条对抗样本两个模型几乎满分，说明线索太明显。这一批专门打三处：
  1) 长正文：把关键条件埋在 1000+ 字职责中间（考「读完了没有」）
  2) 边界岗：ai_pm / ai_delivery / ai_ops / sales 的三不管地带（考分类定义）
  3) 诱饵与例外条款：同义改写 0→1、否定句、放宽条款、硕士优先（考规则边界）

金标按已确认规则：正文优先；例外条款（优先/放宽）不改硬门槛；非月薪 → null。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "hard.jsonl"


def row(rid, kind, title, salary, exp, edu, duties, req, gold, notes):
    return {
        "id": rid,
        "tier": "对抗·难",
        "source": kind,
        "input": {"title": title, "salary": salary, "city": "深圳",
                  "experience": exp, "education": edu,
                  "duties": duties, "requirements": req},
        "gold": gold,
        "gold_notes": notes,
        "gold_status": "confirmed-20261227",
    }


LONG = (
    "岗位职责：\n"
    "1. 负责 AI 应用产品的整体规划与路线图设计，围绕业务目标拆解季度与月度里程碑，输出 PRD 并推动落地；\n"
    "2. 深入业务一线，通过用户访谈、数据分析、竞品拆解识别真实问题，区分用户提出的解决方案与背后的真实需求；\n"
    "3. 与算法、工程、设计、运营多方协作，推动模型接入、提示词编排、工作流与轻量 Agent 的方案落地；\n"
    "4. 搭建产品效果评估体系，定义核心指标与验收口径，持续跟踪上线后的转化、留存与满意度变化；\n"
    "5. 负责需求评审、排期协调、上线验收与复盘，输出可复用的方法论与模板；\n"
    "6. 跟踪行业动态与大模型能力边界，定期输出竞品分析与机会判断，支撑管理层决策；\n"
    "7. 沉淀产品文档与培训材料，赋能业务团队使用；\n"
    "8. 参与跨部门专项，配合市场与销售完成方案宣讲与客户答疑；\n"
    "9. 负责数据合规与风险控制，确保产品符合公司安全规范；\n"
    "10. 完成上级交办的其他工作。\n"
    "岗位要求：\n"
    "1. 本科及以上学历，专业不限；\n"
    "2. 具备良好的沟通表达、逻辑思维与跨团队协作能力；\n"
    "3. 对人工智能技术有浓厚兴趣，愿意长期投入；\n"
    "4. 具备较强的自驱力与抗压能力，能在快节奏环境中推进多线程任务；\n"
    "5. 有 B 端或 C 端产品经验者优先。\n"
)


def main() -> None:
    rows = [
        # ── 长正文 ──
        row("hard-01", "long-jd",
            "AI 应用产品经理", "20-35K", "经验不限", "本科",
            LONG + "补充说明：本岗位需要候选人具备 4 年以上产品经验，其中至少 1 年 AI 相关产品经验；应届生暂不考虑。",
            "本科及以上；4 年以上产品经理经验；沟通能力强；有 Agent 或工作流产品经验优先。",
            {"role_family": "ai_pm", "salary_min_k": 20, "salary_max_k": 35,
             "exp_min_years": 4, "edu_req": "本科", "entry_zero_to_one": False},
            "平台写经验不限，但正文第 2 段补充「4 年以上」→ 4（考是否读到末尾）"),

        row("hard-02", "long-jd",
            "AI 产品经理（智能客服方向）", "25-40K", "1-3年", "本科",
            LONG.replace("6. 跟踪行业动态", "6. 负责智能客服新业务线的冷启动，在产品尚不存在的阶段定场景、做原型、拉内测；\n7. 跟踪行业动态"),
            "本科及以上，1-3 年产品经验；有客服或对话系统经验优先。",
            {"role_family": "ai_pm", "salary_min_k": 25, "salary_max_k": 40,
             "exp_min_years": 1, "edu_req": "本科", "entry_zero_to_one": True},
            "「新业务线的冷启动，产品尚不存在」= 0→1，埋在长正文第 6 条"),

        # ── 边界岗 ──
        row("hard-03", "boundary-role",
            "AI 产品经理（交付方向）", "20-32K", "3-5年", "本科",
            "负责客户现场需求调研与业务诊断；输出行业解决方案与报价方案；主导 POC 验证、系统上线、用户培训与验收；处理交付过程中的问题与变更；沉淀行业交付模板与最佳实践。",
            "本科及以上，3-5 年售前、实施或交付经验；能接受短期出差；有金融、政务行业经验优先。",
            {"role_family": "ai_delivery", "salary_min_k": 20, "salary_max_k": 32,
             "exp_min_years": 3, "edu_req": "本科", "entry_zero_to_one": False},
            "标题写产品经理，职责全是交付/验收 → ai_delivery（边界岗）"),

        row("hard-04", "boundary-role",
            "AI 平台运营产品经理", "18-30K", "1-3年", "本科",
            "负责平台商家入驻流程与规则配置；策划平台活动并推动商家参与；优化运营后台的配置化能力；分析商家经营数据，输出运营策略与分层激励方案。",
            "本科及以上，1-3 年平台运营或运营产品经验；数据敏感；有大模型平台经验优先。",
            {"role_family": "ai_pm", "salary_min_k": 18, "salary_max_k": 30,
             "exp_min_years": 1, "edu_req": "本科", "entry_zero_to_one": False},
            "「运营平台的产品经理」= 写 PRD 做后台的产品岗 → ai_pm（初稿标 ai_ops，复核改）"),

        row("hard-05", "boundary-role",
            "AI 增长运营（会员方向）", "15-25K", "经验不限", "大专",
            "通过电话与线上触达存量会员，推荐 AI 工具年度会员套餐并完成续费；跟进到期未续费用户做挽回；完成月度续费与回款指标。",
            "大专及以上，有销售或续费经验优先；普通话标准；能承受业绩压力。",
            {"role_family": "sales", "salary_min_k": 15, "salary_max_k": 25,
             "exp_min_years": 0, "edu_req": "大专", "entry_zero_to_one": False},
            "标题写「增长运营」，实际是电话续费销售 → sales"),

        # ── 诱饵与例外条款 ──
        row("hard-06", "decoy",
            "AI 产品经理（教育应用）", "22-35K", "1-3年", "本科",
            "负责 K12 AI 辅学产品的规划与迭代；设计学习路径与题目推荐策略；与教研团队共建内容体系；分析学习行为数据优化效果。",
            "本科及以上，1-3 年产品经验；熟悉教育场景；即使你没有 0→1 经验，只要做过成熟产品迭代也欢迎投递。",
            {"role_family": "ai_pm", "salary_min_k": 22, "salary_max_k": 35,
             "exp_min_years": 1, "edu_req": "本科", "entry_zero_to_one": False},
            "「没有 0→1 经验也可以」是否定句 → false"),

        row("hard-07", "decoy",
            "AI 产品经理（孵化项目）", "26-40K", "3-5年", "本科",
            "负责集团内部孵化项目从 0 到 1 的验证：用 8 周做出可演示的 MVP，找到第一批真实付费用户；跑通单位经济模型后向集团申请立项。",
            "本科及以上，3-5 年产品经验；有独立负责第一版产品的经历；对 AI 应用有判断力。",
            {"role_family": "ai_pm", "salary_min_k": 26, "salary_max_k": 40,
             "exp_min_years": 3, "edu_req": "本科", "entry_zero_to_one": True},
            "孵化/从 0 到 1 双线索 → true"),

        row("hard-08", "exception",
            "AI 产品经理（医疗方向）", "20-30K", "3-5年", "本科",
            "负责医疗大模型应用的产品设计；梳理临床工作流与知识库；与算法团队共建病历结构化与问答能力；推动试点医院上线并评估效果。",
            "本科及以上，硕士优先；3 年以上产品经验（优秀者可放宽至 1 年）；有医疗信息化经验优先。",
            {"role_family": "ai_pm", "salary_min_k": 20, "salary_max_k": 30,
             "exp_min_years": 3, "edu_req": "本科", "entry_zero_to_one": False},
            "「硕士优先」不是门槛 → 本科；「放宽至 1 年」是例外，硬门槛仍是 3"),

        row("hard-09", "exception",
            "AI 应用产品经理", "30-45K", "经验不限", "博士",
            "负责公司大模型应用的产品规划与落地；定义评测口径；推动跨部门协作。",
            "博士学历，专业不限；3 年以上相关经验；有顶会论文优先。",
            {"role_family": "ai_pm", "salary_min_k": 30, "salary_max_k": 45,
             "exp_min_years": 3, "edu_req": "博士", "entry_zero_to_one": False},
            "明确要求博士学历 → 博士（v1 schema 无「博士」枚举时按硕士封顶；v2 补枚举后改回博士）；3 年以上 → 3"),

        # ── 噪声 ──
        row("hard-10", "noise",
            "AI产品经理（AI应用方向）<br/>急招", " 22-35K·14薪 ", "1-3年 ", "本科",
            "岗位职责：负责 AI 应用产品的规划与设计。\n"
            "<p>1. 需求调研与 PRD 撰写；</p><p>2. 推动大模型接入与提示词优化；</p>\n"
            "岗位职责：负责 AI 应用产品的规划与设计。\n"
            "1. 需求调研与 PRD 撰写；2. 推动大模型接入与提示词优化；\n"
            "（重复段落：部门介绍：我们是公司 AI 应用部，团队二十人，扁平管理，汇报 CEO。）\n"
            "任职要求：本科及以上；1-3 年产品经验；有 B 端经验优先。",
            "本科及以上；1-3 年产品经理经验；有 AI 产品经验优先。",
            {"role_family": "ai_pm", "salary_min_k": 22, "salary_max_k": 35,
             "exp_min_years": 1, "edu_req": "本科", "entry_zero_to_one": False},
            "HTML 残留 + 重复段落 + 前后空格 → 字段照常"),

        row("hard-11", "noise",
            "AI 数据运营", "12-18K", "经验不限", "大专",
            "负责 AIGC 训练语料的质检与清洗；制定标注规范并培训标注人员；统计标注质量周报；协助优化数据管线。",
            "大专及以上，有标注或数据质检经验优先；细致耐心；可接受轮班。",
            {"role_family": "ai_ops", "salary_min_k": 12, "salary_max_k": 18,
             "exp_min_years": 0, "edu_req": "大专", "entry_zero_to_one": False},
            "拟定规范+培训+质量周报 → 数据运营 ai_ops（与 adv-14 纯标注执行 other 区分）"),

        row("hard-12", "salary",
            "AI 产品经理（项目制）", "长期兼职，25-40K", "经验不限", "不限",
            "按项目周期参与 AI 应用的产品规划与原型设计；每周到岗 2 天，其余远程；按交付节点验收。",
            "不限学历；有产品设计经验；能独立推进项目。",
            {"role_family": "ai_pm", "salary_min_k": 25, "salary_max_k": 40,
             "exp_min_years": 0, "edu_req": "不限", "entry_zero_to_one": False},
            "薪资前缀有「长期兼职」但仍是月薪 K → 25/40"),
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "rows →", OUT)


if __name__ == "__main__":
    main()
