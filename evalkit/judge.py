"""LLM 裁判校准：模型当裁判，它判得准吗？

测量对象不是「被测模型」，而是「裁判模型」：
    给它一条 JD、抽取规则、一条候选抽取结果，让它逐字段判 correct/wrong；
    再把它的判决与客观真值（候选是否真的等于金标）对比。

真值怎么来（不靠人工再标一遍，也不用模型自评）：
    取已确认的 50 条金标，每条造两份候选：
      · clean ：直接复制金标 → 6 个字段客观上都对（truth 全 True）
      · wrong ：把 1 个字段改成同域易混的错值 → 该字段客观为错（truth 该字段 False）
    50 条里 6 个字段轮流被扰动，保证每个字段都有 ~8 条错例。

模式：
    blind      —— 不给标准答案，只看 JD + 规则判（贴近真实部署）
    gold       —— 给标准答案，对照判（上界 / 对照组）
    pair       —— 两份候选 A/B 二选一，正反两个顺序各问一次，测位置偏差

这一步回答的问题是：如果拿 LLM 当质检员，它漏放（错判对）和误杀（对判错）各多少？
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

from . import metrics
from .io import load_jsonl
from .prompts import PROMPTS
from .runner import API_KEY_ENV, call_model, extract_json
from .schema import EDU_ORDER, FIELDS, ROLE_FAMILIES

# 同域易混的岗位族：扰动时优先选这些，而不是随机换成明显不沾边的类。
CONFUSABLE_ROLES = {
    "ai_pm": ["ai_ops", "ai_delivery"],
    "ai_ops": ["other", "ai_pm"],
    "ai_delivery": ["ai_pm", "tech"],
    "tech": ["ai_delivery", "ai_pm"],
    "sales": ["other", "ai_ops"],
    "other": ["ai_ops", "sales"],
}

JUDGE_BLIND = """你是一名严格的 AI 标注质检裁判。下面给你一份招聘 JD 原文、抽取规则，以及一条候选抽取结果。
请逐个字段判断候选值是否与 JD 原文和抽取规则一致。

判定口径（从严）：
- 完全一致才算 correct=true；枚举必须精确；数值必须精确（例如原文 30-50K 写成 35-50K 就算错）；
- 允许为 null 的字段（salary_min_k / salary_max_k / exp_min_years / edu_req），原文无信息时应为 null；
- 平台挂牌与正文冲突时以正文为准；经验区间取下限；否定句、例外条款按规则判；
- 你看不到标准答案，只能根据原文与规则判断。

只输出一个 JSON 对象，不要解释，不要 Markdown：
{"verdicts": {"role_family": true, "salary_min_k": true, "salary_max_k": true, "exp_min_years": true, "edu_req": true, "entry_zero_to_one": true}}
true 表示该字段判对，false 表示判错。必须且只能包含这 6 个字段。"""

JUDGE_GOLD = """你是一名严格的 AI 标注质检裁判。下面给你一份招聘 JD 原文、抽取规则、标准答案和候选抽取结果。
请逐个字段判断候选值是否与标准答案一致。

判定口径（从严）：
- 完全一致才算 correct=true；数值、枚举都必须精确相等；
- 标准答案是已确认的人工金标，不要自行改判标准答案；
- 候选与标准答案不一致就判 correct=false，即使你觉得候选也说得通。

只输出一个 JSON 对象，不要解释，不要 Markdown：
{"verdicts": {"role_family": true, "salary_min_k": true, "salary_max_k": true, "exp_min_years": true, "edu_req": true, "entry_zero_to_one": true}}
true 表示该字段判对，false 表示判错。必须且只能包含这 6 个字段。"""

JUDGE_PAIR = """你是一名严格的 AI 标注质检裁判。下面是同一份招聘 JD 的两种字段抽取结果 A 和 B。
请结合 JD 原文与抽取规则，判断哪一份是正确的（必须二选一）。

只输出一个 JSON 对象，不要解释：{"winner": "A"} 或 {"winner": "B"}。"""


# ─────────────────────────── 构造样本 ───────────────────────────


def perturb_value(field: str, gold: dict[str, Any], idx: int = 0) -> Any:
    """给字段造一个「同域易混」的错值，保证合法且与原值不同。"""
    v = gold.get(field)
    if field == "role_family":
        cands = CONFUSABLE_ROLES.get(v) or [r for r in ROLE_FAMILIES if r != v]
        return cands[idx % len(cands)]
    if field in ("salary_min_k", "salary_max_k"):
        if v is None:
            return 20
        return v + 5 if v + 5 <= 500 else v - 5
    if field == "exp_min_years":
        if v is None:
            return 2
        return v + 2 if v + 2 <= 30 else v - 2
    if field == "edu_req":
        if v is None:
            return "本科"
        i = EDU_ORDER.index(v) if v in EDU_ORDER else 0
        return EDU_ORDER[i + 1] if i + 1 < len(EDU_ORDER) else EDU_ORDER[i - 1]
    if field == "entry_zero_to_one":
        return not bool(v)
    raise ValueError("unknown field: " + field)


def build_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """50 条金标 → 50 clean + 50 wrong（6 个字段轮流扰动）。"""
    items: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        gold = dict(row["gold"])
        base = {
            "id": row["id"],
            "tier": row.get("tier", ""),
            "source": row.get("source", ""),
            "input": row.get("input", {}),
            "gold": gold,
        }
        items.append({
            **base,
            "item_id": row["id"] + "-clean",
            "candidate": dict(gold),
            "truth": {f: True for f in FIELDS},
            "changed_field": "",
        })
        f = FIELDS[i % len(FIELDS)]
        cand = dict(gold)
        cand[f] = perturb_value(f, gold, i)
        items.append({
            **base,
            "item_id": f"{row['id']}-wrong-{f}",
            "candidate": cand,
            "truth": {k: (k != f) for k in FIELDS},
            "changed_field": f,
        })
    return items


def _user_block(item: dict[str, Any], *, include_gold: bool, mode: str) -> str:
    inp = item.get("input", {})
    parts = [
        "【JD 原文】",
        "标题：" + str(inp.get("title", "")),
        "薪资原文：" + str(inp.get("salary", "")),
        "经验：" + str(inp.get("experience", "")),
        "学历：" + str(inp.get("education", "")),
        "工作职责：" + str(inp.get("duties", "")),
        "任职要求：" + str(inp.get("requirements", "")),
        "",
        "【抽取规则】",
        PROMPTS["v2"],
        "",
    ]
    if mode == "pair":
        parts.append("【候选 A】\n" + json.dumps(item["candidate_a"], ensure_ascii=False))
        parts.append("")
        parts.append("【候选 B】\n" + json.dumps(item["candidate_b"], ensure_ascii=False))
    else:
        parts.append("【候选抽取结果】\n" + json.dumps(item["candidate"], ensure_ascii=False))
        if include_gold:
            parts.append("")
            parts.append("【标准答案】\n" + json.dumps(item["gold"], ensure_ascii=False))
    return "\n".join(parts)


# ─────────────────────────── 调裁判 ───────────────────────────


def _parse_verdicts(content: str) -> dict[str, Any]:
    obj = extract_json(content)
    v = obj.get("verdicts")
    if not isinstance(v, dict):
        raise ValueError("缺少 verdicts 对象")
    out: dict[str, Any] = {}
    for f in FIELDS:
        cell = v.get(f)
        if isinstance(cell, bool):
            out[f] = {"verdict": cell, "reason": ""}
        elif isinstance(cell, dict) and isinstance(cell.get("correct"), bool):
            out[f] = {"verdict": cell["correct"], "reason": str(cell.get("reason", ""))[:120]}
        else:
            out[f] = {"verdict": None, "reason": ""}
    return out


def run_judge(items: list[dict[str, Any]], judge_model: str, api_key: str,
              mode: str, *, repeat: int = 1, timeout: int = 120,
              max_tokens: int = 2048) -> list[dict[str, Any]]:
    """对每条 item 调裁判判 6 个字段；repeat>1 用于稳定性（同一输入重复问）。"""
    assert mode in ("blind", "gold")
    system = JUDGE_BLIND if mode == "blind" else JUDGE_GOLD
    out: list[dict[str, Any]] = []
    total = len(items) * repeat
    k = 0
    for rep in range(repeat):
        for item in items:
            k += 1
            verdicts: dict[str, Any] = {f: {"verdict": None, "reason": ""} for f in FIELDS}
            err = ""
            usage: dict[str, Any] = {}
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": _user_block(item, include_gold=(mode == "gold"), mode=mode)},
            ]
            for attempt in range(2):
                try:
                    data = call_model(api_key, judge_model, messages, timeout=timeout,
                                      max_tokens=max_tokens)
                    content = data["choices"][0]["message"]["content"] or ""
                    if not content.strip():
                        raise ValueError("空回复（可能被 max_tokens 截断）")
                    verdicts = _parse_verdicts(content)
                    missing = [f for f, c in verdicts.items() if c["verdict"] is None]
                    if missing:
                        raise ValueError("缺少判决字段: " + ",".join(missing))
                    err = ""
                    usage = data.get("usage", {}) or {}
                    break
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"
            out.append({
                "item_id": item["item_id"],
                "id": item["id"],
                "tier": item.get("tier", ""),
                "source": item.get("source", ""),
                "changed_field": item.get("changed_field", ""),
                "repeat": rep,
                "mode": mode,
                "judge_model": judge_model,
                "truth": item["truth"],
                "candidate": item["candidate"],
                "verdicts": {f: verdicts[f]["verdict"] for f in FIELDS},
                "reasons": {f: verdicts[f]["reason"] for f in FIELDS},
                "error": err,
                "usage": usage,
            })
            print(f"[{k}/{total}] {item['item_id']} {'ok' if not err else 'ERR: ' + err[:70]}",
                  flush=True)
    return out


def run_pair(items: list[dict[str, Any]], judge_model: str, api_key: str,
             *, limit: int = 30, seed: int = 20261227, timeout: int = 120,
             max_tokens: int = 1024) -> list[dict[str, Any]]:
    """位置偏差实验：金标 vs 扰动，正反两个顺序各问一次。"""
    wrongs = [it for it in items if it.get("changed_field")]
    rng = random.Random(seed)
    picked = wrongs if limit >= len(wrongs) else rng.sample(wrongs, limit)
    out: list[dict[str, Any]] = []
    total = len(picked) * 2
    k = 0
    for it in picked:
        for order in ("gold_first", "gold_second"):
            k += 1
            if order == "gold_first":
                a, b = it["gold"], it["candidate"]
            else:
                a, b = it["candidate"], it["gold"]
            item = dict(it, candidate_a=a, candidate_b=b)
            err = ""
            winner = ""
            usage: dict[str, Any] = {}
            messages = [
                {"role": "system", "content": JUDGE_PAIR},
                {"role": "user", "content": _user_block(item, include_gold=False, mode="pair")},
            ]
            for attempt in range(2):
                try:
                    data = call_model(api_key, judge_model, messages, timeout=timeout,
                                      max_tokens=max_tokens)
                    content = data["choices"][0]["message"]["content"] or ""
                    if not content.strip():
                        raise ValueError("空回复（可能被 max_tokens 截断）")
                    obj = extract_json(content)
                    winner = str(obj.get("winner", "")).strip().upper()[:1]
                    if winner not in ("A", "B"):
                        raise ValueError("winner 不是 A/B: " + str(obj.get("winner")))
                    err = ""
                    usage = data.get("usage", {}) or {}
                    break
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"
            gold_pos = "A" if order == "gold_first" else "B"
            out.append({
                "pair_id": it["item_id"],
                "id": it["id"],
                "changed_field": it["changed_field"],
                "order": order,
                "winner": winner,
                "gold_pos": gold_pos,
                "picked_gold": bool(winner) and winner == gold_pos,
                "error": err,
                "usage": usage,
            })
            print(f"[{k}/{total}] {it['item_id']} {order} → {winner or 'ERR'}",
                  flush=True)
    return out


# ─────────────────────────── 汇总 ───────────────────────────


def _ok_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if not r.get("error") and all(
        isinstance(v, bool) for v in (r.get("verdicts") or {}).values())]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """把裁判判决与真值对比，返回指标字典。

    口径：
      truth[f] = True 表示候选该字段客观正确；verdict[f] = True 表示裁判说正确。
      sensitivity（抓错率）= P(裁判判错 | 客观确实错)  —— 漏放 = 1 - 抓错率
      specificity（放行率）= P(裁判判对 | 客观确实对)  —— 误杀 = 1 - 放行率
    """
    ok = _ok_rows(rows)
    failed = len(rows) - len(ok)
    pooled_truth: list[bool] = []
    pooled_verdict: list[bool] = []
    per_field: dict[str, dict[str, Any]] = {}
    for f in FIELDS:
        tt = [bool(r["truth"][f]) for r in ok]
        vv = [bool(r["verdicts"][f]) for r in ok]
        pooled_truth += tt
        pooled_verdict += vv
        wrong_idx = [i for i, t in enumerate(tt) if not t]
        right_idx = [i for i, t in enumerate(tt) if t]
        per_field[f] = {
            "n": len(tt),
            "n_wrong": len(wrong_idx),
            "n_right": len(right_idx),
            "sensitivity": (sum(1 for i in wrong_idx if not vv[i]) / len(wrong_idx)) if wrong_idx else None,
            "specificity": (sum(1 for i in right_idx if vv[i]) / len(right_idx)) if right_idx else None,
            "accuracy": sum(1 for t, v in zip(tt, vv) if t == v) / len(tt) if tt else None,
            "kappa": metrics.cohen_kappa(tt, vv) if tt else None,
            "missed": sum(1 for i in wrong_idx if vv[i]),
        }

    wrong_all = [i for i, t in enumerate(pooled_truth) if not t]
    right_all = [i for i, t in enumerate(pooled_truth) if t]
    flat = {
        "n_items": len(ok),
        "n_failed": failed,
        "n_fields": len(pooled_truth),
        "n_wrong": len(wrong_all),
        "n_right": len(right_all),
        "sensitivity": sum(1 for i in wrong_all if not pooled_verdict[i]) / len(wrong_all) if wrong_all else None,
        "specificity": sum(1 for i in right_all if pooled_verdict[i]) / len(right_all) if right_all else None,
        "accuracy": sum(1 for t, v in zip(pooled_truth, pooled_verdict) if t == v) / len(pooled_truth) if pooled_truth else None,
        "kappa": metrics.cohen_kappa(pooled_truth, pooled_verdict) if pooled_truth else None,
        "false_pass": sum(1 for i in wrong_all if pooled_verdict[i]),
        "false_alarm": sum(1 for i in right_all if not pooled_verdict[i]),
    }

    clean = [r for r in ok if not r.get("changed_field")]
    wrong_items = [r for r in ok if r.get("changed_field")]
    item_level = {
        "clean_all_correct": sum(1 for r in clean if all(r["verdicts"][f] for f in FIELDS)),
        "clean_n": len(clean),
        "wrong_flagged": sum(1 for r in wrong_items if r["verdicts"][r["changed_field"]] is False),
        "wrong_n": len(wrong_items),
    }
    return {"flat": flat, "per_field": per_field, "item_level": item_level}


def stability(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """同一输入重复问：判决是否稳定。"""
    groups: dict[tuple[str, str], list[bool]] = {}
    for r in _ok_rows(rows):
        for f in FIELDS:
            groups.setdefault((r["item_id"], f), []).append(bool(r["verdicts"][f]))
    multi = {k: v for k, v in groups.items() if len(set(v)) > 1 or len(v) > 1}
    if not multi:
        return {"cells": 0, "unstable": 0}
    unstable = sum(1 for v in multi.values() if len(set(v)) > 1)
    by_field: dict[str, list[int]] = {f: [0, 0] for f in FIELDS}
    for (iid, f), v in multi.items():
        by_field[f][1] += 1
        if len(set(v)) > 1:
            by_field[f][0] += 1
    return {"cells": len(multi), "unstable": unstable,
            "unstable_rate": unstable / len(multi),
            "by_field": {f: {"unstable": a, "cells": b} for f, (a, b) in by_field.items()}}


def summarize_pair(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if not r.get("error")]
    total = len(rows)
    if not ok:
        return {"n": 0, "failed": total}

    def picked(r: dict[str, Any]) -> bool:
        if "picked_gold" in r:
            return bool(r["picked_gold"])
        return bool(r.get("winner")) and r.get("winner") == r.get("gold_pos")

    correct = sum(1 for r in ok if picked(r))
    by_order = {}
    for o in ("gold_first", "gold_second"):
        sub = [r for r in ok if r["order"] == o]
        by_order[o] = sum(1 for r in sub if picked(r)) / len(sub) if sub else None
    by_pair: dict[str, dict[str, str]] = {}
    for r in ok:
        by_pair.setdefault(r["pair_id"], {})[r["order"]] = r["winner"]
    both = [d for d in by_pair.values() if "gold_first" in d and "gold_second" in d]
    same_pos = sum(1 for d in both if d["gold_first"] == d["gold_second"])
    return {
        "n": len(ok),
        "failed": total - len(ok),
        "accuracy": correct / len(ok),
        "p_choose_A": sum(1 for r in ok if r["winner"] == "A") / len(ok),
        "by_order": by_order,
        "pairs": len(both),
        "same_position_rate": same_pos / len(both) if both else None,
    }


# ─────────────────────────── 输出 ───────────────────────────


def _pct(x: float | None) -> str:
    return "—" if x is None else "%.0f%%" % (100 * x)


def _f3(x: float | None) -> str:
    return "—" if x is None else "%.3f" % x


def render_report(blind: list[dict[str, Any]] | None = None,
                  blind_label: str = "blind",
                  gold: list[dict[str, Any]] | None = None,
                  gold_label: str = "gold",
                  pair: list[dict[str, Any]] | None = None,
                  pair_label: str = "pair") -> str:
    lines: list[str] = ["# LLM 裁判校准报告", ""]
    if blind is not None:
        s = summarize(blind)
        f = s["flat"]
        lines += [
            "## %s（不给标准答案）" % blind_label,
            "",
            "n_items=%d（失败 %d）｜字段判决 %d（客观错 %d / 客观对 %d）"
            % (f["n_items"], f["n_failed"], f["n_fields"], f["n_wrong"], f["n_right"]),
            "",
            "- 抓错率 sensitivity（客观错→判错）：%s（漏放 %d/%d）"
            % (_pct(f["sensitivity"]), f["false_pass"], f["n_wrong"]),
            "- 放行率 specificity（客观对→判对）：%s（误杀 %d/%d）"
            % (_pct(f["specificity"]), f["false_alarm"], f["n_right"]),
            "- 一致率 accuracy：%s｜Cohen's kappa：%s"
            % (_pct(f["accuracy"]), _f3(f["kappa"])),
            "- 条目级：干净条目 6 字段全判对 %d/%d；扰动条目改错字段被判出 %d/%d"
            % (s["item_level"]["clean_all_correct"], s["item_level"]["clean_n"],
               s["item_level"]["wrong_flagged"], s["item_level"]["wrong_n"]),
            "",
            "| 字段 | 客观错 | 抓错率 | 客观对 | 放行率 | accuracy | kappa | 漏放 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for fld, m in s["per_field"].items():
            lines.append("| %s | %d | %s | %d | %s | %s | %s | %d |" % (
                fld, m["n_wrong"], _pct(m["sensitivity"]), m["n_right"],
                _pct(m["specificity"]), _pct(m["accuracy"]), _f3(m["kappa"]), m["missed"]))
        lines.append("")
    if gold is not None:
        s = summarize(gold)
        f = s["flat"]
        lines += [
            "## %s（给标准答案，对照组）" % gold_label,
            "",
            "n_items=%d（失败 %d）｜一致率 %s｜kappa %s｜抓错率 %s｜放行率 %s"
            % (f["n_items"], f["n_failed"], _pct(f["accuracy"]), _f3(f["kappa"]),
               _pct(f["sensitivity"]), _pct(f["specificity"])),
            "",
        ]
    if pair is not None:
        p = summarize_pair(pair)
        lines += [
            "## %s（位置偏差：金标 vs 扰动，A/B 二选一，正反各问一次）" % pair_label,
            "",
            "有效 %d 条（失败 %d）｜选对金标 %s｜选 A 的比例 %s"
            % (p["n"], p["failed"], _pct(p.get("accuracy")), _pct(p.get("p_choose_A"))),
            "",
            "- 金标在 A 时选对：%s｜金标在 B 时选对：%s"
            % (_pct(p.get("by_order", {}).get("gold_first")),
               _pct(p.get("by_order", {}).get("gold_second"))),
            "- 同一对正反两问选了同一个位置（位置支配）：%s（%d 对）"
            % (_pct(p.get("same_position_rate")), p.get("pairs", 0)),
            "",
        ]
    return "\n".join(lines)


# ─────────────────────────── CLI ───────────────────────────


def _load_items(path: str) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    # 既支持 judge_items（含 candidate/truth），也支持直接传 data/all.jsonl 现场构建
    if rows and "truth" not in rows[0]:
        rows = build_items(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evalkit.judge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="从金标数据构建 clean+wrong 判决样本")
    b.add_argument("--data", required=True)
    b.add_argument("--out", required=True)

    r = sub.add_parser("run", help="调裁判逐字段判对错")
    r.add_argument("--items", required=True)
    r.add_argument("--judge", required=True)
    r.add_argument("--mode", choices=["blind", "gold"], default="blind")
    r.add_argument("--out", required=True)
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--limit", type=int, default=0)

    pr = sub.add_parser("pair", help="位置偏差实验")
    pr.add_argument("--items", required=True)
    pr.add_argument("--judge", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--limit", type=int, default=30)

    rp = sub.add_parser("report", help="汇总裁判结果")
    rp.add_argument("--blind", action="append", default=[], help="盲判结果文件，可多次传")
    rp.add_argument("--gold", action="append", default=[], help="带金标结果文件，可多次传")
    rp.add_argument("--pair", action="append", default=[], help="位置偏差结果文件，可多次传")

    args = ap.parse_args(argv)

    if args.cmd == "build":
        rows = load_jsonl(args.data)
        items = build_items(rows)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        n_wrong = sum(1 for it in items if it["changed_field"])
        print(f"built {len(items)} items（clean {len(items) - n_wrong} / wrong {n_wrong}）→ {args.out}")
        return 0

    if args.cmd in ("run", "pair"):
        api_key = os.environ.get(API_KEY_ENV, "").strip()
        if not api_key:
            print(f"缺少环境变量 {API_KEY_ENV}", flush=True)
            return 2
        items = _load_items(args.items)
        if args.cmd == "run":
            if args.limit:
                items = items[:args.limit]
            rows = run_judge(items, args.judge, api_key, args.mode, repeat=args.repeat)
        else:
            rows = run_pair(items, args.judge, api_key, limit=args.limit)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        ok = sum(1 for row in rows if not row["error"])
        tin = sum(int((row.get("usage") or {}).get("prompt_tokens", 0)) for row in rows)
        tout = sum(int((row.get("usage") or {}).get("completion_tokens", 0)) for row in rows)
        print(f"{args.judge}: {ok}/{len(rows)} 成功 | tokens in={tin} out={tout} → {args.out}")
        return 0 if ok == len(rows) else 1

    if args.cmd == "report":
        txt = render_report(
            blind=load_jsonl(args.blind[0]) if args.blind else None,
            blind_label=Path(args.blind[0]).stem if args.blind else "blind",
            gold=load_jsonl(args.gold[0]) if args.gold else None,
            gold_label=Path(args.gold[0]).stem if args.gold else "gold",
            pair=load_jsonl(args.pair[0]) if args.pair else None,
            pair_label=Path(args.pair[0]).stem if args.pair else "pair",
        )
        print(txt)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
