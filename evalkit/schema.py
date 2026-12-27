"""v1 任务契约：招聘 JD -> 结构化画像。

字段定义唯一来源。改字段/枚举只改这里。
"""

ROLE_FAMILIES = ["ai_pm", "ai_ops", "ai_delivery", "tech", "sales", "other"]

# 有序枚举：用于加权 kappa 与有序一致性。
EDU_ORDER = ["不限", "大专", "本科", "硕士", "博士"]

# nullable=True 表示该字段允许输出 null（如「薪资面议」）。
FIELD_SPEC = {
    "role_family": {"kind": "enum", "values": ROLE_FAMILIES},
    "salary_min_k": {"kind": "number", "min": 0, "max": 500, "nullable": True},
    "salary_max_k": {"kind": "number", "min": 0, "max": 500, "nullable": True},
    "exp_min_years": {"kind": "number", "min": 0, "max": 30, "nullable": True},
    "edu_req": {"kind": "enum", "values": EDU_ORDER, "ordered": True, "nullable": True},
    "entry_zero_to_one": {"kind": "bool"},
}

FIELDS = list(FIELD_SPEC)


def validate(record):
    """校验一条记录，返回错误列表；空列表 = 合法。"""
    errs = []
    for name, spec in FIELD_SPEC.items():
        if name not in record:
            errs.append("missing field: " + name)
            continue
        v = record[name]
        if v is None:
            if not spec.get("nullable"):
                errs.append(name + ": not nullable")
            continue
        kind = spec["kind"]
        if kind == "enum":
            if v not in spec["values"]:
                errs.append("%s: %r not in %r" % (name, v, spec["values"]))
        elif kind == "number":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                errs.append("%s: not a number" % name)
            elif not (spec["min"] <= v <= spec["max"]):
                errs.append("%s: %r out of [%r, %r]" % (name, v, spec["min"], spec["max"]))
        elif kind == "bool":
            if not isinstance(v, bool):
                errs.append("%s: not a bool" % name)
    return errs
