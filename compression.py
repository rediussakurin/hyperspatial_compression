"""
高光谱图像降维压缩模块

提供三种降维算法：
  - PCA（主成分分析）
  - Band Selection（波段选择，方差/互信息/相关性准则）
  - SVD（截断奇异值分解）

统一输出 CompressionResult 结构体。
本模块独立于 Flask，可单独测试。
"""

from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler


# ═══════════════════════════════════════════════════════════════════
#  数据结构
# ═══════════════════════════════════════════════════════════════════

@dataclass
class CompressionResult:
    """降维结果统一数据结构"""
    original_bands: int
    compressed_bands: int
    compressed_data: np.ndarray          # (k, H, W)
    method: str                          # "pca" | "band_selection" | "svd"
    params: dict = field(default_factory=dict)
    variance_ratios: Optional[List[float]] = None    # PCA
    eigenvalues: Optional[List[float]] = None         # PCA
    selected_indices: Optional[List[int]] = None      # 波段选择
    band_scores: Optional[List[float]] = None         # 波段选择
    singular_values: Optional[List[float]] = None     # SVD
    compression_ratio: float = 0.0
    variance_retained: Optional[float] = None          # PCA/SVD 累积方差保留率


# ═══════════════════════════════════════════════════════════════════
#  辅助函数
# ═══════════════════════════════════════════════════════════════════

def _flatten(data: np.ndarray) -> np.ndarray:
    """将 (B, H, W) 展平为 (B, H*W)，即每行为一个频段的所有像素。"""
    bands, height, width = data.shape
    return data.reshape(bands, height * width)


def _unflatten(flat: np.ndarray, shape: tuple) -> np.ndarray:
    """将 (k, H*W) 还原为 (k, H, W)。"""
    k, _ = flat.shape
    _, height, width = shape
    return flat.reshape(k, height, width)


# ═══════════════════════════════════════════════════════════════════
#  压缩倍率参数解析
# ═══════════════════════════════════════════════════════════════════

COMPRESSION_LEVELS = {
    "light":   {"label": "轻度", "pca_variance": 0.99, "band_ratio": 0.20},
    "standard":{"label": "标准", "pca_variance": 0.95, "band_ratio": 0.10},
    "deep":    {"label": "深度", "pca_variance": 0.85, "band_ratio": 0.05},
    "extreme": {"label": "极限", "pca_variance": 0.70, "band_ratio": 0.03},
}


def resolve_level_params(
    method: str,
    level: str,
    original_bands: int,
    custom_n_components: Optional[int] = None,
    custom_variance_threshold: Optional[float] = None,
    band_criterion: str = "variance",
) -> dict:
    """
    解析压缩参数。

    返回 dict:
      - PCA: {"variance_threshold": float}
      - 波段选择: {"n_bands": int, "criterion": str}
      - SVD: {"n_components": int}
      - custom: 允许 n_components 或 variance_threshold 覆盖
    """
    if level == "custom":
        if method == "pca":
            if custom_variance_threshold:
                return {"variance_threshold": custom_variance_threshold}
            if custom_n_components:
                k = min(custom_n_components, original_bands)
                return {"n_components": k}
            return {"variance_threshold": 0.95}
        elif method == "svd":
            k = custom_n_components or max(1, original_bands // 10)
            return {"n_components": min(k, original_bands)}
        else:  # band_selection
            k = custom_n_components or max(1, original_bands // 10)
            return {"n_bands": min(k, original_bands), "criterion": band_criterion}

    cfg = COMPRESSION_LEVELS.get(level, COMPRESSION_LEVELS["standard"])

    if method == "pca":
        return {"variance_threshold": cfg["pca_variance"]}
    elif method == "svd":
        n = max(1, int(original_bands * cfg["band_ratio"]))
        return {"n_components": min(n, original_bands)}
    else:
        n = max(1, int(original_bands * cfg["band_ratio"]))
        return {"n_bands": min(n, original_bands), "criterion": band_criterion}


# ═══════════════════════════════════════════════════════════════════
#  PCA 降维
# ═══════════════════════════════════════════════════════════════════

def compress_pca(
    data: np.ndarray,
    n_components: Optional[int] = None,
    variance_threshold: Optional[float] = None,
) -> CompressionResult:
    """
    PCA 降维。

    data: (B, H, W) 高光谱数据
    n_components: 保留的主成分数
    variance_threshold: 累积方差保留阈值（0~1），与 n_components 二选一
    """
    original_bands, height, width = data.shape
    flat = _flatten(data)  # (B, pixels)

    # 标准化
    scaler = StandardScaler()
    flat_std = scaler.fit_transform(flat.T).T  # (B, pixels)

    # PCA
    if n_components is not None:
        k = min(n_components, original_bands)
        pca = PCA(n_components=k)
    elif variance_threshold is not None:
        pca = PCA(n_components=variance_threshold)
    else:
        # 默认保留 95% 方差
        pca = PCA(n_components=0.95)
        variance_threshold = 0.95

    transformed = pca.fit_transform(flat_std.T).T  # (k, pixels)
    compressed_data = _unflatten(transformed, data.shape)

    vr = [float(v) for v in pca.explained_variance_ratio_]
    ev = [float(v) for v in pca.explained_variance_]
    cumulative = float(np.sum(pca.explained_variance_ratio_))

    return CompressionResult(
        original_bands=original_bands,
        compressed_bands=compressed_data.shape[0],
        compressed_data=compressed_data,
        method="pca",
        params={"n_components": compressed_data.shape[0], "variance_threshold": variance_threshold},
        variance_ratios=vr,
        eigenvalues=ev,
        compression_ratio=original_bands / max(compressed_data.shape[0], 1),
        variance_retained=cumulative,
    )


# ═══════════════════════════════════════════════════════════════════
#  波段选择 Band Selection
# ═══════════════════════════════════════════════════════════════════

def compress_band_selection(
    data: np.ndarray,
    n_bands: int,
    criterion: str = "variance",
) -> CompressionResult:
    """
    波段选择降维。

    data: (B, H, W)
    n_bands: 保留的波段数
    criterion: "variance" | "mutual_info" | "correlation"
    """
    original_bands, height, width = data.shape
    k = min(n_bands, original_bands)
    flat = _flatten(data)  # (B, pixels)

    if criterion == "variance":
        scores = np.var(flat, axis=1)
    elif criterion == "mutual_info":
        # 互信息：将连续数据分箱后计算
        n_bins = min(50, max(5, flat.shape[1] // 100))
        scores = np.zeros(original_bands, dtype=np.float64)
        # 使用每行数据与均值特征向量的互信息
        mean_feature = np.mean(flat, axis=0)
        for i in range(original_bands):
            score = mutual_info_regression(
                mean_feature.reshape(-1, 1),
                flat[i],
                discrete_features=False,
                n_neighbors=3,
                random_state=42,
            )
            scores[i] = float(score[0])
    elif criterion == "correlation":
        # 贪心最小冗余选择：第一个选方差最大的，后续选与已选波段平均相关性最小的
        corr_mat = np.abs(np.corrcoef(flat))
        selected = [int(np.argmax(np.var(flat, axis=1)))]
        scores = np.zeros(original_bands, dtype=np.float64)
        scores[selected[0]] = np.var(flat[selected[0]])
        for _ in range(k - 1):
            remaining = [i for i in range(original_bands) if i not in selected]
            best_score = -float("inf")
            best_idx = remaining[0]
            for i in remaining:
                # 综合得分 = 方差 / (1 + 与已选波段平均相关性)
                var_i = scores[i] if scores[i] > 0 else np.var(flat[i])
                avg_corr = np.mean([corr_mat[i, j] for j in selected])
                combo_score = var_i / (1.0 + avg_corr)
                if combo_score > best_score:
                    best_score = combo_score
                    best_idx = i
            selected.append(best_idx)
            scores[best_idx] = best_score
        selected_indices = selected[:k]
        compressed = data[selected_indices]
        bs_list = [float(scores[i]) for i in selected_indices]
        return CompressionResult(
            original_bands=original_bands,
            compressed_bands=k,
            compressed_data=compressed,
            method="band_selection",
            params={"n_bands": k, "criterion": criterion},
            selected_indices=selected_indices,
            band_scores=bs_list,
            compression_ratio=original_bands / max(k, 1),
        )

    else:
        raise ValueError(f"未知的波段选择准则: {criterion}，可选: variance, mutual_info, correlation")

    # variance/mutual_info: 按得分降序排列
    idx_sorted = np.argsort(scores)[::-1]
    selected_indices = idx_sorted[:k].tolist()
    selected_indices = [int(i) for i in selected_indices]
    compressed = data[selected_indices]

    return CompressionResult(
        original_bands=original_bands,
        compressed_bands=k,
        compressed_data=compressed,
        method="band_selection",
        params={"n_bands": k, "criterion": criterion},
        selected_indices=selected_indices,
        band_scores=[float(scores[i]) for i in selected_indices],
        compression_ratio=original_bands / max(k, 1),
    )


# ═══════════════════════════════════════════════════════════════════
#  SVD 降维
# ═══════════════════════════════════════════════════════════════════

def compress_svd(
    data: np.ndarray,
    n_components: int,
) -> CompressionResult:
    """
    SVD 降维（截断奇异值分解）。

    data: (B, H, W)
    n_components: 目标维度
    """
    original_bands, height, width = data.shape
    k = min(n_components, min(original_bands, height * width) - 1)
    flat = _flatten(data)  # (B, pixels)

    svd = TruncatedSVD(n_components=k, random_state=42)
    transformed = svd.fit_transform(flat.T).T  # (k, pixels)
    compressed_data = _unflatten(transformed, data.shape)

    sv = [float(v) for v in svd.singular_values_]
    vr = [float(s ** 2 / np.sum(svd.singular_values_ ** 2)) for s in svd.singular_values_]
    cumulative = float(np.sum(vr))

    return CompressionResult(
        original_bands=original_bands,
        compressed_bands=k,
        compressed_data=compressed_data,
        method="svd",
        params={"n_components": k},
        variance_ratios=vr,
        singular_values=sv,
        compression_ratio=original_bands / max(k, 1),
        variance_retained=cumulative,
    )


# ═══════════════════════════════════════════════════════════════════
#  统一压缩入口
# ═══════════════════════════════════════════════════════════════════

def compress(
    data: np.ndarray,
    method: str,
    level: str = "standard",
    custom_n_components: Optional[int] = None,
    custom_variance_threshold: Optional[float] = None,
    band_criterion: str = "variance",
) -> CompressionResult:
    """
    统一压缩入口。

    参数:
        data: (B, H, W) numpy 数组
        method: "pca" | "band_selection" | "svd"
        level: "light" | "standard" | "deep" | "extreme" | "custom"
        custom_n_components: 自定义目标维度（level="custom" 时生效）
        custom_variance_threshold: 自定义方差保留率（level="custom" 时生效，PCA 用）
        band_criterion: 波段选择准则 "variance" | "mutual_info" | "correlation"

    返回:
        CompressionResult
    """
    original_bands = data.shape[0]
    params = resolve_level_params(
        method, level, original_bands,
        custom_n_components, custom_variance_threshold, band_criterion,
    )

    if method == "pca":
        return compress_pca(data, **params)
    elif method == "band_selection":
        return compress_band_selection(data, **params)
    elif method == "svd":
        return compress_svd(data, **params)
    else:
        raise ValueError(f"未知降维方法: {method}，可选: pca, band_selection, svd")
