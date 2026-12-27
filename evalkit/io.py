"""JSONL 数据集读写。每条记录期望有 id / gold / pred（评测对）或只含 gold（标注集）。"""

import json


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError("%s:%d 不是合法 JSON: %s" % (path, i, e))
    return rows
