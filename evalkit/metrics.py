"""指标实现：分类一致性 + 连续一致性 + 区间。纯标准库。

约定：所有函数对空输入返回 float('nan')，不抛异常。
"""

import math


def accuracy(y_true, y_pred):
    n = len(y_true)
    if n == 0:
        return float("nan")
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / n


def confusion_matrix(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            m[idx[t]][idx[p]] += 1
    return m


def cohen_kappa(y_true, y_pred):
    """多分类、无权重的 Cohen's Kappa（人 vs 模型 / 人 vs 人 一致度）。"""
    n = len(y_true)
    if n == 0:
        return float("nan")
    labels = sorted(set(y_true) | set(y_pred), key=str)
    k = len(labels)
    m = confusion_matrix(y_true, y_pred, labels)
    po = sum(m[i][i] for i in range(k)) / n
    rows = [sum(m[i]) for i in range(k)]
    cols = [sum(m[i][j] for i in range(k)) for j in range(k)]
    pe = sum(rows[i] * cols[i] for i in range(k)) / (n * n)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def quadratic_weighted_kappa(y_true, y_pred, order):
    """有序标签的二次加权 Kappa（edu_req、exp 档位等）。"""
    n = len(y_true)
    if n == 0:
        return float("nan")
    idx = {l: i for i, l in enumerate(order)}
    k = len(order)
    big = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            big[idx[t]][idx[p]] += 1
    rows = [sum(big[i]) for i in range(k)]
    cols = [sum(big[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / ((k - 1) ** 2)
            num += w * big[i][j]
            den += w * rows[i] * cols[j] / n
    if den == 0:
        return 1.0
    return 1 - num / den


def icc_2_1(matrix):
    """Shrout & Fleiss ICC(2,1)：双向随机、绝对一致、单评分者。

    matrix: n 行（样本）× k 列（评分者/模型）。要求 n>=2, k>=2。
    """
    n = len(matrix)
    if n < 2:
        return float("nan")
    k = len(matrix[0])
    if k < 2:
        return float("nan")
    grand = sum(v for row in matrix for v in row) / (n * k)
    row_means = [sum(row) / k for row in matrix]
    col_means = [sum(matrix[i][j] for i in range(n)) / n for j in range(k)]
    ssr = k * sum((r - grand) ** 2 for r in row_means)
    ssc = n * sum((c - grand) ** 2 for c in col_means)
    sst = sum((v - grand) ** 2 for row in matrix for v in row)
    sse = sst - ssr - ssc
    msr = ssr / (n - 1)
    msc = ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    if denom == 0:
        return float("nan")
    return (msr - mse) / denom


def icc_2_k(matrix):
    """ICC(2,k)：k 个评分者均值的信度。"""
    n = len(matrix)
    if n < 2:
        return float("nan")
    k = len(matrix[0])
    if k < 2:
        return float("nan")
    grand = sum(v for row in matrix for v in row) / (n * k)
    row_means = [sum(row) / k for row in matrix]
    col_means = [sum(matrix[i][j] for i in range(n)) / n for j in range(k)]
    ssr = k * sum((r - grand) ** 2 for r in row_means)
    ssc = n * sum((c - grand) ** 2 for c in col_means)
    sst = sum((v - grand) ** 2 for row in matrix for v in row)
    sse = sst - ssr - ssc
    msr = ssr / (n - 1)
    msc = ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    denom = msr + (msc - mse) / n
    if denom == 0:
        return float("nan")
    return (msr - mse) / denom


def mae(y_true, y_pred):
    """连续量平均绝对误差。只对双方都非 None 的对计算。"""
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t is not None and p is not None]
    if not pairs:
        return float("nan")
    return sum(abs(t - p) for t, p in pairs) / len(pairs)


def exact_match(y_true, y_pred, scale=None):
    """精确匹配率；给 scale（如 1.0）时按 |t-p| <= scale 判对。"""
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t is not None and p is not None]
    if not pairs:
        return float("nan")
    if scale is None:
        hit = sum(1 for t, p in pairs if t == p)
    else:
        hit = sum(1 for t, p in pairs if abs(t - p) <= scale)
    return hit / len(pairs)


def wilson_ci(k, n, z=1.959963984540054):
    """二项比例的 Wilson 95% 置信区间。"""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))
