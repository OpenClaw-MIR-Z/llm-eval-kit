#!/usr/bin/env bash
# llm-eval-kit · 离线演示（不调 API、不联网）
#
# 用法（在任意目录都行）：
#   bash demo/demo.sh              # 自动播放：每步停 DEMO_PACE 秒（默认 6）
#   DEMO_PACE=10 bash demo/demo.sh # 放慢
#   bash demo/demo.sh --step       # 手动：每步按回车继续
#
# 演示内容：单测 → 50 条快照报告 → 裁判校准报告 → 在线跑模型的命令。

set -eu

STEP=0
PACE="${DEMO_PACE:-6}"
for a in "$@"; do
  case "$a" in
    --step) STEP=1 ;;
    --auto) STEP=0 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ ! -f "$ROOT/evalkit/__main__.py" ]; then
  echo "× 找不到 llm-eval-kit 仓库：脚本位置是 $ROOT" >&2
  echo "  请确认在仓库里执行：bash demo/demo.sh" >&2
  exit 1
fi

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "× 没找到 $PY，先装 Python 3.10+，或用 PYTHON=/path/to/python3 bash demo/demo.sh" >&2
  exit 1
fi

pause() {
  echo
  if [ "$STEP" = "1" ]; then
    printf '  ↳ 按回车继续…'
    read -r _ || true
  elif [ "$PACE" != "0" ]; then
    sleep "$PACE"
  fi
}

echo "=============================================================="
echo " llm-eval-kit · LLM 输出评测与裁判校准"
echo " 50 条评测集（13 真实 JD + 25 对抗 + 12 难样本）"
echo "=============================================================="
pause

echo
echo "── 1/4 单元测试（22 个）──────────────────────────────────────"
"$PY" -m unittest discover -s tests
pause

echo
echo "── 2/4 快照报告：prompt v3 · deepseek-flash（n=50）───────────"
if [ -f results/prompt-v3_flash.jsonl ]; then
  "$PY" -m evalkit results/prompt-v3_flash.jsonl
else
  echo "（缺少 results/prompt-v3_flash.jsonl，先跑 runner 生成）"
fi
pause

echo
echo "── 3/4 裁判校准：模型当裁判，它判得准吗 ─────────────────────"
if [ -f results/judge_blind_pro.jsonl ]; then
  "$PY" -m evalkit.judge report \
    --blind results/judge_blind_pro.jsonl \
    --pair results/judge_pair_pro.jsonl
else
  echo "（缺少 results/judge_blind_pro.jsonl，先跑 evalkit.judge run 生成）"
fi
pause

echo
echo "── 4/4 在线跑一次（需要 DEEPSEEK_API_KEY）────────────────────"
echo "  export DEEPSEEK_API_KEY=sk-..."
echo "  python3 -m evalkit.runner --data data/all.jsonl --model deepseek-flash --prompt v3 --out results/live_flash.jsonl"
echo "  python3 -m evalkit results/live_flash.jsonl"
echo
echo "完成。完整说明见 README.md。"
