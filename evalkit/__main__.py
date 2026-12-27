"""命令行入口：python3 -m evalkit <结果.jsonl> [--group=source]

读入 JSONL（每行含 gold / pred / 可选 error），输出一份 Markdown 小报告。

调用失败（error 非空或 pred 为空）的行不计入指标，单独列为「调用失败」，
避免把「模型没答出来」和「模型答错了」混成一个数。
"""

import sys

from . import metrics
from .io import load_jsonl
from .schema import FIELDS, FIELD_SPEC, validate


def _field_cell(f, gt, pt):
    """单字段一格的短指标：枚举/bool 用 accuracy(命中/总数)，数值用 exact。"""
    if FIELD_SPEC[f]["kind"] in ("enum", "bool"):
        return "%.2f (%d/%d)" % (metrics.accuracy(gt, pt),
                                 sum(1 for t, p in zip(gt, pt) if t == p), len(gt))
    return "%.2f" % metrics.exact_match(gt, pt)


def _ok_rows(rows):
    """可计分的行：无 error 且 pred 非空。"""
    return [r for r in rows if not r.get("error") and r.get("pred")]


def build_report(rows, group=None):
    failed = [r for r in rows if r.get("error") or not r.get("pred")]
    rows = _ok_rows(rows)
    gold = [r["gold"] for r in rows]
    pred = [r["pred"] for r in rows]
    n = len(rows)
    lines = []
    lines.append("# llm-eval-kit report")
    lines.append("")
    lines.append("n = %d" % n)
    if failed:
        ids = ", ".join(str(r.get("id", "?")) for r in failed)
        lines.append("")
        lines.append("**调用失败 %d 条（未计入指标）：%s**" % (len(failed), ids))
    lines.append("")
    lines.append("| 字段 | 类型 | 主指标 | 数值 | 一致度 |")
    lines.append("|---|---|---|---|---|")
    for f in FIELDS:
        spec = FIELD_SPEC[f]
        gt = [g.get(f) for g in gold]
        pt = [p.get(f) for p in pred]
        kind = spec["kind"]
        if kind == "enum" or kind == "bool":
            acc = metrics.accuracy(gt, pt)
            k = metrics.cohen_kappa(gt, pt)
            hits = sum(1 for t, p in zip(gt, pt) if t == p)
            lo, hi = metrics.wilson_ci(hits, n)
            lines.append("| %s | %s | accuracy | %.3f (%d/%d, 95%% CI %.2f–%.2f) | kappa %.3f |"
                         % (f, kind, acc, hits, n, lo, hi, k))
        else:
            mae = metrics.mae(gt, pt)
            em = metrics.exact_match(gt, pt)
            pairs = [(t, p) for t, p in zip(gt, pt) if t is not None and p is not None]
            icc = metrics.icc_2_1([[t, p] for t, p in pairs]) if len(pairs) >= 2 else float("nan")
            lines.append("| %s | %s | MAE | %.3f | exact %.3f · ICC %.3f |" % (f, kind, mae, em, icc))
    if group and rows:
        def gval(r):
            return str(r.get("group") or r.get(group) or "?")

        groups = []
        for r in rows:
            if gval(r) not in groups:
                groups.append(gval(r))
        lines.append("")
        lines.append("## 分组：%s" % group)
        lines.append("")
        lines.append("| 分组 | n | " + " | ".join(FIELDS) + " |")
        lines.append("|---|---|" + "---|" * len(FIELDS))
        for g in groups:
            sub = [r for r in rows if gval(r) == g]
            cg = [r["gold"] for r in sub]
            cp = [r["pred"] for r in sub]
            cells = [_field_cell(f, [x.get(f) for x in cg], [x.get(f) for x in cp]) for f in FIELDS]
            lines.append("| %s | %d | %s |" % (g, len(sub), " | ".join(cells)))
    return "\n".join(lines)


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    group = None
    for a in argv[1:]:
        if a.startswith("--group="):
            group = a.split("=", 1)[1]
    if not args:
        print("usage: python3 -m evalkit <jsonl> [--group=source]", file=sys.stderr)
        return 2
    rows = load_jsonl(args[0])
    if not rows:
        print("empty dataset", file=sys.stderr)
        return 2
    bad = 0
    for i, r in enumerate(rows):
        if "gold" not in r or "pred" not in r:
            print("row %d: 缺少 gold 或 pred" % i, file=sys.stderr)
            bad += 1
            continue
        sides = ("gold",) if (r.get("error") or not r.get("pred")) else ("gold", "pred")
        for side in sides:
            errs = validate(r[side])
            if errs:
                print("row %d %s: %s" % (i, side, "; ".join(errs)), file=sys.stderr)
                bad += 1
    if bad:
        print("校验失败 %d 处" % bad, file=sys.stderr)
        return 3
    print(build_report(rows, group=group))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
