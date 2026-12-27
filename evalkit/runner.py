"""模型 runner：把数据集里的每条 JD 发给模型，取回 6 字段 JSON 预测。

只用标准库（urllib），走 OpenAI 兼容的 /chat/completions 接口，默认 DeepSeek。

用法：
    python3 -m evalkit.runner --data data/jd_eval.jsonl --model deepseek-flash \
        --out results/deepseek-flash.jsonl

环境变量：
    DEEPSEEK_API_KEY   必填
    EVALKIT_API_BASE   可选，默认 https://api.deepseek.com
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .io import load_jsonl
from .prompts import DEFAULT_PROMPT, PROMPTS
from .schema import FIELDS, validate

API_BASE = os.environ.get("EVALKIT_API_BASE", "https://api.deepseek.com")
API_KEY_ENV = "DEEPSEEK_API_KEY"

def build_user_prompt(inp: dict[str, Any]) -> str:
    parts = [
        "【标题】" + str(inp.get("title", "")),
        "【薪资原文】" + str(inp.get("salary", "")),
        "【经验】" + str(inp.get("experience", "")),
        "【学历】" + str(inp.get("education", "")),
        "【工作职责】" + str(inp.get("duties", "")),
        "【任职要求】" + str(inp.get("requirements", "")),
    ]
    return "\n".join(parts)


def extract_json(text: str) -> dict[str, Any]:
    """从模型回复里抠出 JSON 对象（容忍 ``` 围栏与前后废话）。"""
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("模型返回的不是 JSON 对象")
    return obj


MAX_TOKENS = 2048


def call_model(api_key: str, model: str, messages: list[dict[str, str]],
               *, timeout: int = 120, retries: int = 2,
               max_tokens: int = MAX_TOKENS) -> dict[str, Any]:
    url = API_BASE.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + api_key,
    }
    last_err = ""
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:300]
            last_err = f"HTTP {e.code}: {detail}"
            if e.code in (429, 500, 502, 503) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            break
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            break
    raise RuntimeError(last_err or "unknown error")


def run_rows(rows: list[dict[str, Any]], model: str, api_key: str,
             *, timeout: int = 120, max_tokens: int = MAX_TOKENS,
             prompt_version: str = DEFAULT_PROMPT) -> list[dict[str, Any]]:
    system_prompt = PROMPTS[prompt_version]
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows, 1):
        pred: dict[str, Any] | None = None
        err = ""
        usage: dict[str, Any] = {}
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_prompt(row.get("input", {}))},
        ]
        try:
            data = call_model(api_key, model, messages, timeout=timeout,
                              max_tokens=max_tokens)
            content = data["choices"][0]["message"]["content"] or ""
            if not content.strip():
                # 推理模型会把 max_tokens 耗在 reasoning 上，content 为空；按失败重试
                raise ValueError("空回复（可能被 max_tokens 截断）")
            parsed = extract_json(content)
            pred = {f: parsed.get(f) for f in FIELDS}
            errs = validate(pred)
            if errs:
                err = "schema: " + "; ".join(errs)
            usage = data.get("usage", {}) or {}
        except Exception as e:  # noqa: BLE001 —— 单条失败不能拖垮整轮
            err = f"{type(e).__name__}: {e}"
        out.append({
            "id": row.get("id"),
            "tier": row.get("tier", ""),
            "source": row.get("source", ""),
            "prompt_version": prompt_version,
            "model": model,
            "input": row.get("input", {}),
            "gold": row.get("gold", {}),
            "pred": pred if pred is not None else {},
            "error": err,
            "usage": usage,
        })
        print(f"[{i}/{len(rows)}] {row.get('id')} {'ok' if not err else 'ERR: ' + err[:80]}",
              flush=True)
    return out


def write_results(results: list[dict[str, Any]], out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evalkit.runner")
    ap.add_argument("--data", required=True, help="评测集 JSONL（含 input / gold）")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟用）")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default=DEFAULT_PROMPT,
                    help="抽取 prompt 版本（默认 v2）")
    args = ap.parse_args(argv)

    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        print(f"缺少环境变量 {API_KEY_ENV}", flush=True)
        return 2
    rows = load_jsonl(args.data)
    if args.limit and args.limit > 0:
        rows = rows[:args.limit]
    if not rows:
        print("空数据集", flush=True)
        return 2
    results = run_rows(rows, args.model, api_key, timeout=args.timeout,
                       max_tokens=args.max_tokens, prompt_version=args.prompt)
    write_results(results, args.out)
    ok = sum(1 for r in results if not r["error"])
    tin = sum(int((r.get("usage") or {}).get("prompt_tokens", 0)) for r in results)
    tout = sum(int((r.get("usage") or {}).get("completion_tokens", 0)) for r in results)
    print(f"{args.model}: {ok}/{len(results)} 成功 | tokens in={tin} out={tout} → {args.out}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
