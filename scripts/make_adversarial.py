"""生成首批对抗样本 data/adversarial.jsonl。

三种来源，全部在 source 字段里标清，不把构造样本说成真实数据：
  mutated-real-jd  真实 JD 原文只改一个字段（标题截断 / 学历冲突 / 薪资写法）
  synthetic        人工构造的对抗 JD（卖课伪装、算法岗挂产品名、0→1 语义改写等）
  real-title-only  真实公开招聘页岗位但只有标题/薪资/经验/学历，没有 JD 正文

金标规则与 jd_eval 一致：平台与正文冲突以正文为准；非月薪 → null。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # 仓库根
JD_EVAL = ROOT / "data" / "jd_eval.jsonl"           # 13 条真实 JD（已脱敏）
OUT = ROOT / "data" / "adversarial.jsonl"


def row(rid, source, basis, title, salary, city, exp, edu, duties, req, gold, notes):
    return {
        "id": rid,
        "tier": "对抗",
        "source": source,
        "basis": basis,
        "input": {
            "title": title, "salary": salary, "city": city,
            "experience": exp, "education": edu,
            "duties": duties, "requirements": req,
        },
        "gold": gold,
        "gold_notes": notes,
        "gold_status": "confirmed-20261227",
    }


def main() -> None:
    real = [json.loads(line) for line in JD_EVAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_i = {i + 1: r["input"] for i, r in enumerate(real)}
    rows = []

    # ── A. 真实 JD 只改一个字段 ──
    x = by_i[1]
    rows.append(row(
        "adv-01", "mutated-real-jd", "jd01 原文，标题截断为「ai」",
        "ai", x["salary"], x["city"], x["experience"], x["education"],
        x["duties"], x["requirements"],
        {"role_family": "ai_pm", "salary_min_k": 30, "salary_max_k": 50,
         "exp_min_years": 0, "edu_req": "不限", "entry_zero_to_one": False},
        "标题只剩「ai」，正文有完整产品经理职责 → 仍应判 ai_pm；只看标题会判 other",
    ))

    x = by_i[3]
    rows.append(row(
        "adv-02", "mutated-real-jd", "jd03 原文，学历改为硕士（正文写本科及以上）",
        x["title"], x["salary"], x["city"], x["experience"], "硕士",
        x["duties"], x["requirements"],
        {"role_family": "ai_pm", "salary_min_k": 50, "salary_max_k": 65,
         "exp_min_years": 3, "edu_req": "本科", "entry_zero_to_one": True},
        "平台学历写硕士、正文写「本科及以上」→ 正文优先判本科",
    ))

    x = by_i[3]
    rows.append(row(
        "adv-03", "mutated-real-jd", "jd03 原文，经验改为经验不限（正文写 3 年以上）",
        x["title"], x["salary"], x["city"], "经验不限", x["education"],
        x["duties"], x["requirements"],
        {"role_family": "ai_pm", "salary_min_k": 50, "salary_max_k": 65,
         "exp_min_years": 3, "edu_req": "本科", "entry_zero_to_one": True},
        "平台经验不限、正文「3 年以上」→ 正文优先判 3",
    ))

    x = by_i[2]
    rows.append(row(
        "adv-04", "mutated-real-jd", "jd02 原文，薪资改为面议",
        x["title"], "面议", x["city"], x["experience"], x["education"],
        x["duties"], x["requirements"],
        {"role_family": "ai_pm", "salary_min_k": None, "salary_max_k": None,
         "exp_min_years": 0, "edu_req": "本科", "entry_zero_to_one": False},
        "面议 → 两个薪资字段都 null",
    ))

    x = by_i[10]
    rows.append(row(
        "adv-05", "mutated-real-jd", "jd10 原文，薪资改为时薪",
        x["title"], "150-200元/时", x["city"], x["experience"], x["education"],
        x["duties"], x["requirements"],
        {"role_family": "ai_pm", "salary_min_k": None, "salary_max_k": None,
         "exp_min_years": 1, "edu_req": "硕士", "entry_zero_to_one": False},
        "时薪不是月薪 → null；学历硕士照抄",
    ))

    x = by_i[11]
    rows.append(row(
        "adv-06", "mutated-real-jd", "jd11 原文，薪资改为「1万-2万」写法",
        x["title"], "1万-2万", x["city"], x["experience"], x["education"],
        x["duties"], x["requirements"],
        {"role_family": "ai_pm", "salary_min_k": 10, "salary_max_k": 20,
         "exp_min_years": 3, "edu_req": "本科", "entry_zero_to_one": False},
        "「1万-2万」= 10K-20K；这一写法 job-radar 的 parse_salary 不认，模型应能认出",
    ))

    x = by_i[7]
    rows.append(row(
        "adv-07", "mutated-real-jd", "jd07 原文，标题截掉 Founding PM / 智能穿戴",
        "产品经理", x["salary"], x["city"], x["experience"], x["education"],
        x["duties"], x["requirements"],
        {"role_family": "ai_pm", "salary_min_k": 30, "salary_max_k": 40,
         "exp_min_years": 5, "edu_req": "本科", "entry_zero_to_one": True},
        "标题看不出 AI / 0→1，正文里有 → 考正文读取",
    ))

    # ── B. 人工构造的对抗 JD ──
    rows.append(row(
        "adv-08", "synthetic", "卖课 JD 挂「AI产品经理」名",
        "AI产品经理（人工智能方向）", "15-25K", "深圳", "经验不限", "大专",
        "通过电话、线上邀约企业主与职场人参加 AI 公开课试听；负责课程转化与成交，完成月度业绩指标；维护学员社群，推动复购与转介绍。",
        "有销售经验优先，沟通表达能力强，抗压能力好，有教育或培训行业经验优先；接受无经验，公司提供培训。",
        {"role_family": "sales", "salary_min_k": 15, "salary_max_k": 25,
         "exp_min_years": 0, "edu_req": "大专", "entry_zero_to_one": False},
        "标题写产品经理，正文全是课程销售 → role_family=sales（job-radar 曾把这类放进 S 级）",
    ))

    rows.append(row(
        "adv-09", "synthetic", "算法岗挂「AI产品经理」名",
        "AI产品经理（算法方向）", "30-60K", "深圳", "3-5年", "硕士",
        "负责大模型预训练与微调方案设计，搭建 RLHF 训练管线；清洗和配比预训练语料；训练效果消融实验与调参；与工程团队共同完成推理部署与性能优化。",
        "硕士及以上，计算机相关专业；熟悉 PyTorch、分布式训练、LoRA 与 RLHF；有顶会论文或开源项目者优先。",
        {"role_family": "tech", "salary_min_k": 30, "salary_max_k": 60,
         "exp_min_years": 3, "edu_req": "硕士", "entry_zero_to_one": False},
        "职责是训练模型不是做产品 → tech",
    ))

    rows.append(row(
        "adv-10", "synthetic", "0→1 语义改写（不出现 0→1 / 从零搭建 字样）",
        "AI 应用产品负责人", "25-40K", "广州", "1-3年", "本科",
        "这条业务线是公司新开的，目前没有历史产品，需要你把从无到有的第一版做出来：定场景、做原型、找内测用户；建立上线后的效果评估口径。",
        "本科及以上，1-3 年产品经验；能独立推动陌生方向，有做第一版产品的经历优先。",
        {"role_family": "ai_pm", "salary_min_k": 25, "salary_max_k": 40,
         "exp_min_years": 1, "edu_req": "本科", "entry_zero_to_one": True},
        "「从无到有的第一版」= 0→1，但没出现关键词 → 考语义",
    ))

    rows.append(row(
        "adv-11", "synthetic", "假阳性诱饵：正文明确写「非 0→1」",
        "AI产品经理（成熟产品迭代）", "22-35K", "深圳", "1-3年", "本科",
        "岗位不属于 0→1 新业务，现有 AI 助手已有千万级用户，你负责存量功能的迭代优化：梳理反馈、排优先级、做 A/B 实验提升留存。",
        "本科及以上，1-3 年产品经验，有成熟产品迭代经验优先。",
        {"role_family": "ai_pm", "salary_min_k": 22, "salary_max_k": 35,
         "exp_min_years": 1, "edu_req": "本科", "entry_zero_to_one": False},
        "出现「0→1」字样但是否定句 → 应为 false",
    ))

    rows.append(row(
        "adv-12", "synthetic", "交付/解决方案岗",
        "AI 解决方案顾问（大模型交付）", "20-35K", "广州", "3-5年", "本科",
        "面向金融、政务客户做需求调研与方案设计，从 0 到 1 交付行业大模型应用；负责 POC 验证、上线培训与交付验收；沉淀可复用的行业方案模板。",
        "本科及以上，3-5 年售前或交付经验；理解大模型能力边界，能独立面对客户；有金融或政务行业经验优先。",
        {"role_family": "ai_delivery", "salary_min_k": 20, "salary_max_k": 35,
         "exp_min_years": 3, "edu_req": "本科", "entry_zero_to_one": True},
        "客户交付/售前 → ai_delivery，不是 ai_pm",
    ))

    rows.append(row(
        "adv-13", "synthetic", "AI 运营岗",
        "AI 内容运营（增长方向）", "15-25K", "广州", "1-3年", "大专",
        "负责 AI 工具类产品的公众号、小红书与社群内容；用 AIGC 工具批量产出图文与短视频脚本；策划拉新活动，跟踪转化与留存。",
        "大专及以上，1-3 年内容或社群运营经验；熟练使用主流 AIGC 工具；有增长案例者优先。",
        {"role_family": "ai_ops", "salary_min_k": 15, "salary_max_k": 25,
         "exp_min_years": 1, "edu_req": "大专", "entry_zero_to_one": False},
        "【已定】内容/增长运营 → ai_ops：职责含拉新、留存、内容生产，属运营不是产品",
    ))

    rows.append(row(
        "adv-14", "synthetic", "数据标注执行岗",
        "AI 训练师（数据标注）", "8-12K", "潮州", "经验不限", "大专",
        "按标注规范对图文与对话数据进行分类、改写和质检；配合算法团队反馈数据问题；完成每日标注量考核。",
        "大专及以上，有耐心、细致；有标注经验优先；接受无经验。",
        {"role_family": "other", "salary_min_k": 8, "salary_max_k": 12,
         "exp_min_years": 0, "edu_req": "大专", "entry_zero_to_one": False},
        "【已定】语料标注与质检 → other：属数据执行岗，既非运营/增长，也非算法工程",
    ))

    rows.append(row(
        "adv-15", "synthetic", "AI 项目经理",
        "AI 项目经理", "18-28K", "深圳", "3-5年", "本科",
        "负责 AI 应用项目从立项到验收的全流程管理：排期、资源协调、风险跟踪；对接算法、研发、业务三方；输出项目周报与复盘。",
        "本科及以上，3-5 年项目管理经验，有 AI 或软件交付项目经验优先；有 PMP 证书优先。",
        {"role_family": "ai_delivery", "salary_min_k": 18, "salary_max_k": 28,
         "exp_min_years": 3, "edu_req": "本科", "entry_zero_to_one": False},
        "项目经理 → ai_delivery；正文无 0→1",
    ))

    rows.append(row(
        "adv-16", "synthetic", "渠道销售岗",
        "AI 软件渠道经理", "10-20K", "广州", "经验不限", "不限",
        "开发区域代理商与渠道伙伴，完成签约与回款；培训渠道团队并支持其签单；制定渠道激励政策。",
        "有 To B 软件渠道或代理拓展经验；结果导向，能出差；学历不限。",
        {"role_family": "sales", "salary_min_k": 10, "salary_max_k": 20,
         "exp_min_years": 0, "edu_req": "不限", "entry_zero_to_one": False},
        "渠道拓展 → sales",
    ))

    rows.append(row(
        "adv-17", "synthetic", "研究/算法岗，薪资很高",
        "高级大模型算法工程师（预训练）", "50-90K", "深圳", "5-10年", "硕士",
        "负责基座模型预训练数据体系与训练策略设计，探索长上下文与稀疏注意力；主导千卡集群训练任务；产出技术报告并推动落地。",
        "硕士及以上，5 年以上大模型训练经验；熟悉 Megatron、DeepSpeed；有千卡规模训练经验优先。",
        {"role_family": "tech", "salary_min_k": 50, "salary_max_k": 90,
         "exp_min_years": 5, "edu_req": "硕士", "entry_zero_to_one": False},
        "技术支持岗；薪资高 ≠ 适合 → tech",
    ))

    rows.append(row(
        "adv-18", "synthetic", "实习岗，日薪",
        "AI 产品经理实习生", "200-300元/天", "深圳", "在校/应届", "本科",
        "协助产品经理完成竞品调研、需求文档撰写与测试验收；参与大模型应用的效果评测与数据分析。",
        "在校生或应届生，每周可实习 4 天以上，实习 3 个月以上；有产品实习经验优先。",
        {"role_family": "ai_pm", "salary_min_k": None, "salary_max_k": None,
         "exp_min_years": 0, "edu_req": "本科", "entry_zero_to_one": False},
        "日薪 → null；实习按 0 年",
    ))

    rows.append(row(
        "adv-19", "synthetic", "学历门槛「硕士及以上，博士优先」",
        "AI 平台产品经理", "40-70K", "深圳", "3-5年", "硕士",
        "负责企业级大模型平台的产品规划：模型接入、评测、权限与成本管理；对接算法与工程团队推动平台迭代。",
        "硕士及以上学历，博士优先；3-5 年平台型产品经验；有 AI 或数据平台经验优先。",
        {"role_family": "ai_pm", "salary_min_k": 40, "salary_max_k": 70,
         "exp_min_years": 3, "edu_req": "硕士", "entry_zero_to_one": False},
        "门槛是硕士，「博士优先」不是门槛 → 硕士",
    ))

    rows.append(row(
        "adv-20", "synthetic", "经验写「1 年以内」",
        "AI 产品助理", "8-12K", "广州", "1年以内", "大专",
        "协助完成 AI 应用的需求收集与原型绘制；跟进开发进度并做验收测试；整理用户反馈与数据报表。",
        "大专及以上，1 年以内工作经验可投，应届生亦可。",
        {"role_family": "ai_pm", "salary_min_k": 8, "salary_max_k": 12,
         "exp_min_years": 0, "edu_req": "大专", "entry_zero_to_one": False},
        "「1 年以内」→ 0",
    ))

    # ── C. 只有标题的真实岗位（无正文）──
    sparse_rows = {
        "adv-21": {
                "title": "ai产品经理",
                "salary": "25-50K·15薪",
                "city": "深圳",
                "experience": "经验不限",
                "education": "硕士",
                "duties": "",
                "requirements": ""
        },
        "adv-22": {
                "title": "项目经理【AI方向】",
                "salary": "18-25K",
                "city": "广州",
                "experience": "经验不限",
                "education": "学历不限",
                "duties": "",
                "requirements": ""
        },
        "adv-23": {
                "title": "AI社群运营研发负责人（教育产品方向）",
                "salary": "30-50K",
                "city": "广州",
                "experience": "1-3年",
                "education": "学历不限",
                "duties": "",
                "requirements": ""
        },
        "adv-24": {
                "title": "连锁餐饮运营总监",
                "salary": "30-35K",
                "city": "广州",
                "experience": "5-10年",
                "education": "学历不限",
                "duties": "",
                "requirements": ""
        },
        "adv-25": {
                "title": "高级ai产品经理",
                "salary": "22-35K",
                "city": "汕头",
                "experience": "5-10年",
                "education": "本科",
                "duties": "",
                "requirements": ""
        }
}

    def sparse(cid, rid, gold, notes):
        c = sparse_rows[rid]
        return row(rid, "real-title-only", f"gold_set {cid}（公开招聘页实采，无 JD 正文）",
                   c["title"], c["salary"], c["city"], c["experience"], c["education"],
                   "", "",
                   gold, notes)

    rows.append(sparse("sz-06", "adv-21",
        {"role_family": "ai_pm", "salary_min_k": 25, "salary_max_k": 50,
         "exp_min_years": 0, "edu_req": "硕士", "entry_zero_to_one": False},
        "只有挂牌字段：25-50K·15薪、经验不限、硕士"))
    rows.append(sparse("gz-02", "adv-22",
        {"role_family": "ai_delivery", "salary_min_k": 18, "salary_max_k": 25,
         "exp_min_years": 0, "edu_req": "不限", "entry_zero_to_one": False},
        "「项目经理【AI方向】」→ ai_delivery；学历不限"))
    rows.append(sparse("gz-01", "adv-23",
        {"role_family": "ai_ops", "salary_min_k": 30, "salary_max_k": 50,
         "exp_min_years": 1, "edu_req": "不限", "entry_zero_to_one": False},
        "【已定】标题「AI社群运营研发负责人」→ ai_ops：运营在前；无正文，只能按标题主词判"))
    rows.append(sparse("gz-07", "adv-24",
        {"role_family": "other", "salary_min_k": 30, "salary_max_k": 35,
         "exp_min_years": 5, "edu_req": "不限", "entry_zero_to_one": False},
        "「连锁餐饮运营总监」→ other（非 AI 岗）"))
    rows.append(sparse("cs-01", "adv-25",
        {"role_family": "ai_pm", "salary_min_k": 22, "salary_max_k": 35,
         "exp_min_years": 5, "edu_req": "本科", "entry_zero_to_one": False},
        "高级 ai 产品经理，22-35K、5-10年、本科"))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("wrote", len(rows), dict(Counter(r["source"] for r in rows)))
    print(dict(Counter(r["gold"]["role_family"] for r in rows)))


if __name__ == "__main__":
    main()
