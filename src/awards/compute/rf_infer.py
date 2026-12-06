from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from awards.common import const
from awards.compute.device import as_device_tensor, maybe_compile, resolve_device

COMPILED_TRAVERSE_CACHE: dict[tuple[str, str], Any] = {}


@dataclass(frozen=True)
class CalibratedFold:
    start: int
    end: int
    calibrators: tuple[Any, ...]
    n_classes: int
    tgt_idx: int


@dataclass(frozen=True)
class UnpackedForest:
    fold_trees: tuple[tuple[Any, ...], ...]
    fold_tgt_indices: tuple[int, ...]
    fold_n_classes: tuple[int, ...]
    fold_calibrators: tuple[tuple[Any, ...], ...]
    n_features: int
    is_calibrated: bool
    needs_all_classes: bool


def is_sklearn_forest(model: Any) -> bool:
    """Return True if ``model`` is a fitted sklearn forest or CalibratedClassifierCV wrapping one."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

    forest_types = (RandomForestClassifier, ExtraTreesClassifier)

    if isinstance(model, CalibratedClassifierCV):
        if getattr(model, "method", None) not in ("sigmoid", "isotonic"):
            return False
        cals = getattr(model, "calibrated_classifiers_", None)
        if not cals:
            return False
        for cal_clf in cals:
            est = getattr(cal_clf, "estimator", None)
            while est is not None and type(est).__name__ == "FrozenEstimator":
                est = getattr(est, "estimator", None)
            if not (
                isinstance(est, forest_types)
                and hasattr(est, "estimators_")
                and hasattr(est, "classes_")
                and hasattr(est, "n_features_in_")
            ):
                return False
        return True

    return (
        isinstance(model, forest_types)
        and hasattr(model, "estimators_")
        and hasattr(model, "classes_")
        and hasattr(model, "n_features_in_")
    )


def unpack_sklearn_forest(model: Any, tgt_class_code: int) -> UnpackedForest:
    """Validate and extract per-fold decision trees and calibrators from a fitted sklearn forest."""
    from sklearn.calibration import CalibratedClassifierCV

    if not is_sklearn_forest(model):
        raise TypeError(
            f"Unsupported model type {type(model).__name__!r}; expected fitted "
            "RandomForestClassifier, ExtraTreesClassifier, or CalibratedClassifierCV wrapping one."
        )

    fold_trees: list[tuple[Any, ...]] = []
    fold_tgt_indices: list[int] = []
    fold_n_classes: list[int] = []
    fold_calibrators: list[tuple[Any, ...]] = []

    if isinstance(model, CalibratedClassifierCV):
        for cal_clf in model.calibrated_classifiers_:
            est = cal_clf.estimator
            while est is not None and type(est).__name__ == "FrozenEstimator":
                est = getattr(est, "estimator", None)
            classes = list(est.classes_)
            if tgt_class_code not in classes:
                raise ValueError(f"tgt_class_code={tgt_class_code} not in classes {classes}")
            fold_trees.append(tuple(est.estimators_))
            fold_tgt_indices.append(classes.index(tgt_class_code))
            fold_n_classes.append(len(classes))
            fold_calibrators.append(tuple(cal_clf.calibrators))
        first_est = model.calibrated_classifiers_[0].estimator
        while first_est is not None and type(first_est).__name__ == "FrozenEstimator":
            first_est = getattr(first_est, "estimator", None)
        n_features = int(first_est.n_features_in_)
        is_calibrated = True
    else:
        classes = list(model.classes_)
        if tgt_class_code not in classes:
            raise ValueError(f"tgt_class_code={tgt_class_code} not in classes {classes}")
        fold_trees.append(tuple(model.estimators_))
        fold_tgt_indices.append(classes.index(tgt_class_code))
        fold_n_classes.append(len(classes))
        n_features = int(model.n_features_in_)
        is_calibrated = False

    if sum(len(ft) for ft in fold_trees) == 0:
        raise ValueError("Model contains zero decision trees.")
    if len(set(fold_n_classes)) != 1:
        raise ValueError(f"Inconsistent class counts across calibrated folds: {fold_n_classes}")

    needs_all_classes = is_calibrated and any(
        n_cls > 2 or len(cals) != 1 for n_cls, cals in zip(fold_n_classes, fold_calibrators)
    )
    return UnpackedForest(
        fold_trees=tuple(fold_trees),
        fold_tgt_indices=tuple(fold_tgt_indices),
        fold_n_classes=tuple(fold_n_classes),
        fold_calibrators=tuple(fold_calibrators),
        n_features=n_features,
        is_calibrated=is_calibrated,
        needs_all_classes=needs_all_classes,
    )


def floor_f64_to_f32(thr_np: np.ndarray) -> np.ndarray:
    """Round float64 thresholds down to float32 so ``x_f32 <= thr_f32`` matches ``float64(x_f32) <= thr_f64``."""
    t32 = thr_np.astype(np.float32)
    rounded_up = t32.astype(np.float64) > thr_np
    return np.where(rounded_up, np.nextafter(t32, np.float32(-np.inf)), t32)


def apply_fold_calibration(
    raw_fold_mean: np.ndarray,
    calibrators: Sequence[Any],
    tgt_idx: int,
    n_classes: int,
) -> np.ndarray:
    """Apply scikit-learn CalibratedClassifierCV per-fold calibration and normalization."""
    if n_classes == 2 and len(calibrators) == 1:
        cal_pos = np.asarray(calibrators[0].predict(raw_fold_mean), dtype=np.float64)
        return (1.0 - cal_pos) if tgt_idx == 0 else cal_pos

    proba = np.empty((raw_fold_mean.shape[0], n_classes), dtype=np.float64)
    for c_idx, cal in enumerate(calibrators):
        proba[:, c_idx] = np.asarray(cal.predict(raw_fold_mean[:, c_idx]), dtype=np.float64)
    if n_classes == 2:
        proba[:, 0] = 1.0 - proba[:, 1]
    else:
        denom = proba.sum(axis=1, keepdims=True)
        uniform = np.full_like(proba, 1.0 / float(n_classes))
        proba = np.divide(proba, denom, out=uniform, where=denom != 0.0)
    proba[(1.0 < proba) & (proba <= 1.0 + 1e-5)] = 1.0
    return proba[:, tgt_idx]


@dataclass
class FlatForest:
    """Contiguous tensor representation of a scikit-learn tree ensemble."""

    feature: torch.Tensor
    threshold: torch.Tensor
    children_left: torch.Tensor
    children_right: torch.Tensor
    leaf_prob: torch.Tensor
    max_depth: int
    n_features: int
    tgt_class_code: int
    fold_tree_slices: tuple[tuple[int, int], ...]
    calibrated_folds: tuple[CalibratedFold, ...]
    missing_go_to_left: torch.Tensor | None = None

    @property
    def n_trees(self) -> int:
        return int(self.feature.shape[0])

    @property
    def device(self) -> torch.device:
        return self.feature.device

    def to(self, device: str | torch.device) -> "FlatForest":
        dev = resolve_device(device)
        f_dt = torch.float32 if dev.type == "mps" else torch.float64
        if self.threshold.dtype == torch.float64 and dev.type == "mps":
            thr_dev = torch.from_numpy(floor_f64_to_f32(self.threshold.detach().cpu().numpy())).to(dev)
        else:
            thr_dev = as_device_tensor(self.threshold, device=dev, dtype=f_dt)
        return FlatForest(
            feature=self.feature.to(dev),
            threshold=thr_dev,
            children_left=self.children_left.to(dev),
            children_right=self.children_right.to(dev),
            leaf_prob=as_device_tensor(self.leaf_prob, device=dev, dtype=f_dt),
            max_depth=self.max_depth,
            n_features=self.n_features,
            tgt_class_code=self.tgt_class_code,
            fold_tree_slices=self.fold_tree_slices,
            calibrated_folds=self.calibrated_folds,
            missing_go_to_left=self.missing_go_to_left.to(dev) if self.missing_go_to_left is not None else None,
        )

    @classmethod
    def from_sklearn(
        cls,
        model: Any,
        *,
        tgt_class_code: int = 1,
        device: str | torch.device = "cpu",
    ) -> "FlatForest":
        """Compile a fitted sklearn forest or CalibratedClassifierCV into contiguous tensors."""
        unpacked = unpack_sklearn_forest(model, tgt_class_code)
        dev = resolve_device(device)
        f_dt = torch.float32 if dev.type == "mps" else torch.float64

        flat_trees: list[tuple[Any, int]] = []
        fold_slices: list[tuple[int, int]] = []
        calibrated_folds: list[CalibratedFold] = []
        cursor = 0

        for fold_idx, trees_f in enumerate(unpacked.fold_trees):
            tgt_idx = unpacked.fold_tgt_indices[fold_idx]
            n_cls = unpacked.fold_n_classes[fold_idx]
            cals = unpacked.fold_calibrators[fold_idx] if unpacked.is_calibrated else ()
            # For binary single-calibrator folds, extract P(classes[1]) since cal[0] is fit on the positive class;
            # Var(1 - p) == Var(p), so tree SE is identical for both classes.
            extract_idx = 1 if (unpacked.is_calibrated and not unpacked.needs_all_classes) else tgt_idx
            for tr in trees_f:
                flat_trees.append((tr, extract_idx))
            end = cursor + len(trees_f)
            fold_slices.append((cursor, end))
            if unpacked.is_calibrated:
                calibrated_folds.append(
                    CalibratedFold(
                        start=cursor,
                        end=end,
                        calibrators=cals,
                        n_classes=n_cls,
                        tgt_idx=tgt_idx,
                    )
                )
            cursor = end

        n_trees = len(flat_trees)
        max_nodes = max(int(tr.tree_.node_count) for tr, _ in flat_trees)
        max_depth = max(int(tr.tree_.max_depth) for tr, _ in flat_trees)
        n_classes = unpacked.fold_n_classes[0]

        feat_np = np.zeros((n_trees, max_nodes), dtype=np.int64)
        thr_np = np.zeros((n_trees, max_nodes), dtype=np.float64)
        left_np = np.zeros((n_trees, max_nodes), dtype=np.int64)
        right_np = np.zeros((n_trees, max_nodes), dtype=np.int64)
        miss_left_np = np.zeros((n_trees, max_nodes), dtype=np.bool_)
        prob_shape = (n_trees, max_nodes, n_classes) if unpacked.needs_all_classes else (n_trees, max_nodes)
        prob_np = np.zeros(prob_shape, dtype=np.float64)

        for i, (tr, extract_idx) in enumerate(flat_trees):
            t = tr.tree_
            nc = int(t.node_count)
            node_ids = np.arange(nc, dtype=np.int64)

            is_leaf = t.children_left < 0
            # Self-loop leaves so branchless traversal stays at the leaf for remaining depth steps.
            left_np[i, :nc] = np.where(is_leaf, node_ids, t.children_left)
            right_np[i, :nc] = np.where(is_leaf, node_ids, t.children_right)
            feat_np[i, :nc] = np.where(is_leaf, 0, t.feature)
            thr_np[i, :nc] = np.where(is_leaf, 0.0, t.threshold)
            raw_mgl = getattr(t, "missing_go_to_left", None)
            if raw_mgl is not None:
                miss_left_np[i, :nc] = np.where(is_leaf, False, np.asarray(raw_mgl, dtype=np.bool_))

            vals = t.value[:, 0, :].astype(np.float64)
            totals = vals.sum(axis=1)
            safe_totals = np.where(totals > 0.0, totals, 1.0)
            if unpacked.needs_all_classes:
                prob_np[i, :nc, :] = np.where(totals[:, np.newaxis] > 0.0, vals / safe_totals[:, np.newaxis], 0.0)
            else:
                prob_np[i, :nc] = np.where(totals > 0.0, vals[:, extract_idx] / safe_totals, 0.0)

        thr_ready = floor_f64_to_f32(thr_np) if dev.type == "mps" else thr_np
        return cls(
            feature=torch.from_numpy(feat_np).to(dev),
            threshold=as_device_tensor(thr_ready, device=dev, dtype=f_dt),
            children_left=torch.from_numpy(left_np).to(dev),
            children_right=torch.from_numpy(right_np).to(dev),
            leaf_prob=as_device_tensor(prob_np, device=dev, dtype=f_dt),
            max_depth=max_depth,
            n_features=unpacked.n_features,
            tgt_class_code=int(tgt_class_code),
            fold_tree_slices=tuple(fold_slices),
            calibrated_folds=tuple(calibrated_folds),
            missing_go_to_left=torch.from_numpy(miss_left_np).to(dev),
        )


def traverse_tree_batch(
    x_cmp: torch.Tensor,
    feature_b: torch.Tensor,
    threshold_b: torch.Tensor,
    left_b: torch.Tensor,
    right_b: torch.Tensor,
    leaf_prob_b: torch.Tensor,
    max_depth: int,
) -> torch.Tensor:
    """Branchlessly traverse ``B_tree`` trees over ``B_pix`` pixels."""
    b_tree = feature_b.shape[0]
    b_pix = x_cmp.shape[0]
    dev = x_cmp.device

    tree_row = torch.arange(b_tree, dtype=torch.int64, device=dev).unsqueeze(1)
    pix_col = torch.arange(b_pix, dtype=torch.int64, device=dev).unsqueeze(0)
    nodes = torch.zeros((b_tree, b_pix), dtype=torch.int64, device=dev)

    for _ in range(max_depth):
        f_idx = feature_b[tree_row, nodes]
        thr = threshold_b[tree_row, nodes]
        go_left = x_cmp[pix_col, f_idx] <= thr
        nodes = torch.where(go_left, left_b[tree_row, nodes], right_b[tree_row, nodes])

    return leaf_prob_b[tree_row, nodes]


def traverse_tree_batch_nan(
    x_cmp: torch.Tensor,
    feature_b: torch.Tensor,
    threshold_b: torch.Tensor,
    left_b: torch.Tensor,
    right_b: torch.Tensor,
    leaf_prob_b: torch.Tensor,
    missing_left_b: torch.Tensor,
    max_depth: int,
) -> torch.Tensor:
    """NaN-aware branchless traversal matching scikit-learn's ``missing_go_to_left`` routing."""
    b_tree = feature_b.shape[0]
    b_pix = x_cmp.shape[0]
    dev = x_cmp.device

    tree_row = torch.arange(b_tree, dtype=torch.int64, device=dev).unsqueeze(1)
    pix_col = torch.arange(b_pix, dtype=torch.int64, device=dev).unsqueeze(0)
    nodes = torch.zeros((b_tree, b_pix), dtype=torch.int64, device=dev)

    for _ in range(max_depth):
        f_idx = feature_b[tree_row, nodes]
        thr = threshold_b[tree_row, nodes]
        x_val = x_cmp[pix_col, f_idx]
        go_left = torch.where(torch.isnan(x_val), missing_left_b[tree_row, nodes], x_val <= thr)
        nodes = torch.where(go_left, left_b[tree_row, nodes], right_b[tree_row, nodes])

    return leaf_prob_b[tree_row, nodes]


def get_traverse_runner(compile_mode: str | None, device: torch.device) -> Any:
    if not compile_mode:
        return traverse_tree_batch
    key = (compile_mode, device.type)
    cached = COMPILED_TRAVERSE_CACHE.get(key)
    if cached is None:
        cached = maybe_compile(traverse_tree_batch, compile_mode=compile_mode, device=device)
        COMPILED_TRAVERSE_CACHE[key] = cached
    return cached


def predict_chunk_welford(
    forest: FlatForest,
    x_chunk: torch.Tensor,
    *,
    tree_batch_size: int,
    with_se: bool,
    traverse_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``(prob, prob_se)`` for one pixel chunk via streaming parallel Welford."""
    dev = forest.device
    f_dt = forest.leaf_prob.dtype
    b_pix = x_chunk.shape[0]

    # Quantize inputs to float32 first (matching sklearn's Cython DTYPE), then widen for threshold comparison.
    x_cmp = as_device_tensor(x_chunk, device=dev, dtype=torch.float32).to(f_dt)
    has_nan = forest.missing_go_to_left is not None and bool(torch.isnan(x_cmp).any().item())

    is_calibrated = len(forest.calibrated_folds) > 0
    is_multiclass_cal = forest.leaf_prob.ndim == 3
    need_welford = with_se or not is_calibrated

    count = 0
    prob_sum = torch.zeros((b_pix,), dtype=f_dt, device=dev)
    m2 = torch.zeros((b_pix,), dtype=f_dt, device=dev)
    fold_means: list[torch.Tensor] = []

    for fold_idx, (t_start, t_end) in enumerate(forest.fold_tree_slices):
        fold_cnt = t_end - t_start
        if is_calibrated:
            cal_fold = forest.calibrated_folds[fold_idx]
            sum_shape = (b_pix, cal_fold.n_classes) if is_multiclass_cal else (b_pix,)
            fold_sum: torch.Tensor | None = torch.zeros(sum_shape, dtype=f_dt, device=dev)
        else:
            cal_fold = None
            fold_sum = None

        for s in range(t_start, t_end, tree_batch_size):
            e = min(s + tree_batch_size, t_end)
            if has_nan and forest.missing_go_to_left is not None:
                probs_raw = traverse_tree_batch_nan(
                    x_cmp,
                    forest.feature[s:e],
                    forest.threshold[s:e],
                    forest.children_left[s:e],
                    forest.children_right[s:e],
                    forest.leaf_prob[s:e],
                    forest.missing_go_to_left[s:e],
                    forest.max_depth,
                )
            else:
                probs_raw = traverse_fn(
                    x_cmp,
                    forest.feature[s:e],
                    forest.threshold[s:e],
                    forest.children_left[s:e],
                    forest.children_right[s:e],
                    forest.leaf_prob[s:e],
                    forest.max_depth,
                )

            if fold_sum is not None:
                fold_sum = fold_sum + probs_raw.sum(dim=0)

            if need_welford:
                probs_b = probs_raw[:, :, cal_fold.tgt_idx] if (is_multiclass_cal and cal_fold is not None) else probs_raw
                k_b = e - s
                sum_b = probs_b.sum(dim=0)
                if with_se:
                    mean_b = sum_b / float(k_b)
                    diff_b = probs_b - mean_b.unsqueeze(0)
                    m2_b = (diff_b * diff_b).sum(dim=0)
                    if count == 0:
                        prob_sum = sum_b
                        m2 = m2_b
                        count = k_b
                    else:
                        new_count = count + k_b
                        delta = mean_b - (prob_sum / float(count))
                        prob_sum = prob_sum + sum_b
                        m2 = m2 + m2_b + (delta * delta) * (count * k_b / float(new_count))
                        count = new_count
                else:
                    prob_sum = prob_sum + sum_b
                    count += k_b

        if cal_fold is not None and fold_sum is not None:
            raw_fold_mean = (fold_sum / torch.tensor(float(fold_cnt), dtype=f_dt, device=dev)).detach().cpu().numpy()
            cal_p = apply_fold_calibration(raw_fold_mean, cal_fold.calibrators, cal_fold.tgt_idx, cal_fold.n_classes)
            fold_means.append(as_device_tensor(cal_p, device=dev, dtype=f_dt))

    if is_calibrated:
        final_prob = torch.stack(fold_means, dim=0).mean(dim=0)
    elif count > 0:
        # Use a tensor divisor so CUDA executes IEEE 754 true division rather than reciprocal multiply.
        final_prob = prob_sum / torch.tensor(float(count), dtype=f_dt, device=dev)
    else:
        final_prob = torch.zeros((b_pix,), dtype=f_dt, device=dev)
    if with_se and count > 0:
        final_se = torch.sqrt((m2 / float(count)).clamp(min=0.0))
    else:
        final_se = torch.zeros((b_pix,), dtype=f_dt, device=dev)
    return final_prob, final_se


def eval_cython_tree(tree_obj: Any, xc: np.ndarray, extract_idx: int, all_classes: bool) -> np.ndarray:
    vals = tree_obj.predict(xc)
    if vals.ndim == 3:
        vals = vals[:, 0, :]
    totals = vals.sum(axis=1)
    safe_totals = np.where(totals > 0.0, totals, 1.0)
    if all_classes:
        return np.where(totals[:, np.newaxis] > 0.0, vals / safe_totals[:, np.newaxis], 0.0)
    return np.where(totals > 0.0, vals[:, extract_idx] / safe_totals, 0.0)


def predict_sklearn_cpu_welford(
    unpacked: UnpackedForest,
    x_src: np.ndarray,
    *,
    with_se: bool,
    nodata_value: int | float | None,
    pixel_batch_size: int,
    tree_batch_size: int,
    pool: ThreadPoolExecutor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Streaming parallel Welford inference on CPU using scikit-learn's compiled Cython trees."""
    if x_src.ndim != 2 or x_src.shape[1] != unpacked.n_features:
        raise ValueError(f"Expected X shape (N, {unpacked.n_features}), got {tuple(x_src.shape)}")

    n_rows = int(x_src.shape[0])
    if n_rows == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    n_trees_total = sum(len(ft) for ft in unpacked.fold_trees)
    p_batch = n_rows if (pixel_batch_size <= 0 or pixel_batch_size >= n_rows) else int(pixel_batch_size)
    t_batch = n_trees_total if (tree_batch_size <= 0 or tree_batch_size >= n_trees_total) else int(tree_batch_size)
    need_welford = with_se or not unpacked.is_calibrated

    own_pool = False
    if pool is None:
        n_workers = min(32, max(1, os.cpu_count() or 1), max(1, t_batch))
        if n_workers > 1:
            pool = ThreadPoolExecutor(max_workers=n_workers)
            own_pool = True

    out_prob = np.empty((n_rows,), dtype=np.float64)
    out_se = np.empty((n_rows,), dtype=np.float64)

    try:
        for i0 in range(0, n_rows, p_batch):
            i1 = min(i0 + p_batch, n_rows)
            xc = np.ascontiguousarray(x_src[i0:i1], dtype=np.float32)
            if nodata_value is not None:
                bad = ~np.isfinite(xc)
                if bad.any():
                    xc = xc.copy()
                    xc[bad] = np.float32(nodata_value)

            b_pix = xc.shape[0]
            count = 0
            prob_sum = np.zeros((b_pix,), dtype=np.float64)
            m2 = np.zeros((b_pix,), dtype=np.float64)
            fold_means: list[np.ndarray] = []

            for fold_idx, trees_f in enumerate(unpacked.fold_trees):
                tgt_idx = unpacked.fold_tgt_indices[fold_idx]
                n_cls = unpacked.fold_n_classes[fold_idx]
                extract_idx = 1 if (unpacked.is_calibrated and not unpacked.needs_all_classes) else tgt_idx
                fold_cnt = len(trees_f)
                if unpacked.is_calibrated:
                    sum_shape = (b_pix, n_cls) if unpacked.needs_all_classes else (b_pix,)
                    fold_sum: np.ndarray | None = np.zeros(sum_shape, dtype=np.float64)
                else:
                    fold_sum = None

                for s in range(0, fold_cnt, t_batch):
                    batch = trees_f[s : s + t_batch]
                    if pool is not None and len(batch) > 1:
                        probs_list = list(
                            pool.map(
                                lambda tr: eval_cython_tree(tr.tree_, xc, extract_idx, unpacked.needs_all_classes),
                                batch,
                            )
                        )
                    else:
                        probs_list = [
                            eval_cython_tree(tr.tree_, xc, extract_idx, unpacked.needs_all_classes) for tr in batch
                        ]
                    probs_raw = np.stack(probs_list, axis=0)

                    if fold_sum is not None:
                        fold_sum += probs_raw.sum(axis=0)

                    if need_welford:
                        probs_b = probs_raw[:, :, tgt_idx] if unpacked.needs_all_classes else probs_raw
                        k_b = probs_b.shape[0]
                        sum_b = probs_b.sum(axis=0)
                        if with_se:
                            mean_b = sum_b / float(k_b)
                            diff_b = probs_b - mean_b[np.newaxis, :]
                            m2_b = np.einsum("ij,ij->j", diff_b, diff_b)
                            if count == 0:
                                prob_sum = sum_b
                                m2 = m2_b
                                count = k_b
                            else:
                                new_count = count + k_b
                                delta = mean_b - (prob_sum / float(count))
                                prob_sum = prob_sum + sum_b
                                m2 = m2 + m2_b + (delta * delta) * (count * k_b / float(new_count))
                                count = new_count
                        else:
                            prob_sum = prob_sum + sum_b
                            count += k_b

                if unpacked.is_calibrated and fold_sum is not None:
                    raw_fold_mean = fold_sum / float(fold_cnt)
                    fold_means.append(
                        apply_fold_calibration(raw_fold_mean, unpacked.fold_calibrators[fold_idx], tgt_idx, n_cls)
                    )

            if unpacked.is_calibrated:
                out_prob[i0:i1] = np.mean(fold_means, axis=0)
            elif count > 0:
                out_prob[i0:i1] = prob_sum / float(count)
            else:
                out_prob[i0:i1] = 0.0
            if with_se and count > 0:
                out_se[i0:i1] = np.sqrt(np.maximum(m2 / float(count), 0.0))
            else:
                out_se[i0:i1] = 0.0
    finally:
        if own_pool and pool is not None:
            pool.shutdown(wait=True)

    return out_prob, out_se


def predict_rf_proba_with_se(
    model: Any,
    X: torch.Tensor | np.ndarray,
    *,
    tgt_class_code: int = 1,
    with_se: bool = True,
    nodata_value: int | float | None = const.Int16_NoData,
    pixel_batch_size: int = 131072,
    tree_batch_size: int = 64,
    device: str | torch.device | None = None,
    compile_mode: str | None = None,
    return_numpy: bool = False,
) -> tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray]:
    """Run Welford Random Forest inference on ``(N, F)`` features (GPU FlatForest or CPU Cython)."""
    if isinstance(model, FlatForest):
        if int(tgt_class_code) != model.tgt_class_code:
            raise ValueError(
                f"FlatForest was compiled for tgt_class_code={model.tgt_class_code}, got {tgt_class_code}"
            )
        forest = model.to(device) if device is not None else model
    else:
        dev = resolve_device(device if device is not None else "auto")
        if dev.type == "cpu" and compile_mode is None and is_sklearn_forest(model):
            unpacked = unpack_sklearn_forest(model, tgt_class_code)
            x_np = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
            p_np, se_np = predict_sklearn_cpu_welford(
                unpacked,
                x_np,
                with_se=with_se,
                nodata_value=nodata_value,
                pixel_batch_size=pixel_batch_size,
                tree_batch_size=tree_batch_size,
            )
            if return_numpy:
                return p_np, se_np
            return torch.from_numpy(p_np), torch.from_numpy(se_np)
        forest = FlatForest.from_sklearn(model, tgt_class_code=tgt_class_code, device=dev)

    x_src = X if isinstance(X, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(X))
    if x_src.ndim != 2 or x_src.shape[1] != forest.n_features:
        raise ValueError(f"Expected X shape (N, {forest.n_features}), got {tuple(x_src.shape)}")

    n_rows = int(x_src.shape[0])
    dev = forest.device
    f_dt = forest.leaf_prob.dtype

    if n_rows == 0:
        empty = torch.empty((0,), dtype=f_dt, device=dev)
        if return_numpy:
            return empty.cpu().numpy(), empty.cpu().numpy()
        return empty, empty.clone()

    traverse_fn = get_traverse_runner(compile_mode, dev)
    out_prob = torch.empty((n_rows,), dtype=f_dt, device=dev)
    out_se = torch.empty((n_rows,), dtype=f_dt, device=dev)

    p_batch = n_rows if (pixel_batch_size <= 0 or pixel_batch_size >= n_rows) else int(pixel_batch_size)
    t_batch = forest.n_trees if (tree_batch_size <= 0 or tree_batch_size >= forest.n_trees) else int(tree_batch_size)

    for i0 in range(0, n_rows, p_batch):
        i1 = min(i0 + p_batch, n_rows)
        xc = as_device_tensor(x_src[i0:i1], device=dev, dtype=torch.float32)
        if nodata_value is not None:
            xc = torch.where(torch.isfinite(xc), xc, float(nodata_value))
        p_c, se_c = predict_chunk_welford(
            forest, xc, tree_batch_size=t_batch, with_se=with_se, traverse_fn=traverse_fn
        )
        out_prob[i0:i1] = p_c
        out_se[i0:i1] = se_c

    if return_numpy:
        return out_prob.detach().cpu().numpy(), out_se.detach().cpu().numpy()
    return out_prob, out_se


def predict_rf_raster(
    model: Any,
    feature_cube: torch.Tensor | np.ndarray,
    *,
    tgt_class_code: int = 1,
    prob_threshold: float = 0.5,
    with_se: bool = True,
    feature_nodata: int | float = const.Int16_NoData,
    out_nodata: int = const.UInt8_NoData,
    pixel_batch_size: int = 131072,
    tree_batch_size: int = 64,
    device: str | torch.device | None = None,
    compile_mode: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Predict ``(pred_cls, prob_pct, prob_se_pct)`` ``uint8`` rasters from a ``(F, H, W)`` cube."""
    src = feature_cube if isinstance(feature_cube, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(feature_cube))
    if src.dtype == torch.bool:
        raise TypeError("feature_cube must have a numeric (integer or floating) dtype, got torch.bool.")
    if src.ndim != 3:
        raise ValueError(f"Expected 3D (F, H, W) feature_cube, got shape {tuple(src.shape)}")
    if not (0 <= int(out_nodata) <= 255):
        raise ValueError(f"out_nodata must be in [0, 255], got {out_nodata}")
    if not (0.0 <= float(prob_threshold) <= 1.0):
        raise ValueError(f"prob_threshold must be in [0, 1], got {prob_threshold}")

    n_feat, h, w = src.shape
    unpacked_cpu: UnpackedForest | None = None
    forest: FlatForest | None = None

    if isinstance(model, FlatForest):
        if int(tgt_class_code) != model.tgt_class_code:
            raise ValueError(
                f"FlatForest was compiled for tgt_class_code={model.tgt_class_code}, got {tgt_class_code}"
            )
        forest = model.to(device) if device is not None else model
        dev = forest.device
        expected_n_features = forest.n_features
    else:
        dev = resolve_device(device if device is not None else "auto")
        if dev.type == "cpu" and compile_mode is None and is_sklearn_forest(model):
            unpacked_cpu = unpack_sklearn_forest(model, tgt_class_code)
            expected_n_features = unpacked_cpu.n_features
        else:
            forest = FlatForest.from_sklearn(model, tgt_class_code=tgt_class_code, device=dev)
            expected_n_features = forest.n_features

    if n_feat != expected_n_features:
        raise ValueError(f"Expected feature_cube with {expected_n_features} features, got {n_feat}")

    pred_u8 = torch.full((h, w), int(out_nodata), dtype=torch.uint8, device=dev)
    prob_u8 = torch.full((h, w), int(out_nodata), dtype=torch.uint8, device=dev)
    se_u8 = torch.full((h, w), int(out_nodata), dtype=torch.uint8, device=dev)
    if h == 0 or w == 0:
        return pred_u8, prob_u8, se_u8

    is_float_src = src.is_floating_point()
    nodata_is_nan = isinstance(feature_nodata, (float, np.floating)) and math.isnan(float(feature_nodata))
    check_int_nd = False
    int_nd_val = 0
    if not is_float_src and not nodata_is_nan:
        nd_f = float(feature_nodata)
        if math.isfinite(nd_f) and nd_f.is_integer():
            int_nd_val = int(nd_f)
            iinfo = torch.iinfo(src.dtype)
            check_int_nd = iinfo.min <= int_nd_val <= iinfo.max

    row_chunk = h if pixel_batch_size <= 0 else max(1, int(pixel_batch_size) // w)
    traverse_fn = get_traverse_runner(compile_mode, dev) if forest is not None else None

    pool: ThreadPoolExecutor | None = None
    if unpacked_cpu is not None:
        n_trees_total = sum(len(ft) for ft in unpacked_cpu.fold_trees)
        t_batch_cpu = n_trees_total if (tree_batch_size <= 0 or tree_batch_size >= n_trees_total) else int(tree_batch_size)
        n_workers = min(32, max(1, os.cpu_count() or 1), max(1, t_batch_cpu))
        if n_workers > 1:
            pool = ThreadPoolExecutor(max_workers=n_workers)

    try:
        for r0 in range(0, h, row_chunk):
            r1 = min(r0 + row_chunk, h)
            rh = r1 - r0
            flat_c = src[:, r0:r1, :].reshape(n_feat, rh * w).transpose(0, 1).contiguous()
            if flat_c.dtype == torch.uint16:
                flat_c = flat_c.to(torch.int32)

            if is_float_src:
                if nodata_is_nan:
                    valid_row: torch.Tensor | None = torch.isfinite(flat_c).any(dim=1)
                else:
                    valid_row = (torch.isfinite(flat_c) & (flat_c != float(feature_nodata))).any(dim=1)
            elif check_int_nd:
                valid_row = (flat_c != int_nd_val).any(dim=1)
            else:
                valid_row = None

            if valid_row is not None:
                valid_idx = torch.nonzero(valid_row, as_tuple=False).squeeze(1)
                if valid_idx.numel() == 0:
                    continue
                x_valid = flat_c[valid_idx]
            else:
                valid_idx = None
                x_valid = flat_c

            if unpacked_cpu is not None:
                p_np, se_np = predict_sklearn_cpu_welford(
                    unpacked_cpu,
                    x_valid.detach().cpu().numpy(),
                    with_se=with_se,
                    nodata_value=None if nodata_is_nan else feature_nodata,
                    pixel_batch_size=pixel_batch_size,
                    tree_batch_size=tree_batch_size,
                    pool=pool,
                )
                p_f = torch.from_numpy(p_np)
                se_f = torch.from_numpy(se_np)
            else:
                assert forest is not None
                t_batch = forest.n_trees if (tree_batch_size <= 0 or tree_batch_size >= forest.n_trees) else int(tree_batch_size)
                xc = as_device_tensor(x_valid, device=dev, dtype=torch.float32)
                if not nodata_is_nan:
                    xc = torch.where(torch.isfinite(xc), xc, float(feature_nodata))
                p_f, se_f = predict_chunk_welford(
                    forest, xc, tree_batch_size=t_batch, with_se=with_se, traverse_fn=traverse_fn
                )

            pred_v = (p_f >= float(prob_threshold)).to(torch.uint8)
            prob_v = torch.round(p_f * 100.0).clamp(0.0, 100.0).to(torch.uint8)
            se_v = torch.round(se_f * 100.0).clamp(0.0, 100.0).to(torch.uint8)

            if valid_idx is None:
                pred_u8[r0:r1] = pred_v.reshape(rh, w)
                prob_u8[r0:r1] = prob_v.reshape(rh, w)
                se_u8[r0:r1] = se_v.reshape(rh, w)
            else:
                idx_dev = valid_idx.to(dev)
                pred_u8[r0:r1].reshape(-1)[idx_dev] = pred_v
                prob_u8[r0:r1].reshape(-1)[idx_dev] = prob_v
                se_u8[r0:r1].reshape(-1)[idx_dev] = se_v
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return pred_u8, prob_u8, se_u8


def aggregate_crop_probabilities(
    probs: torch.Tensor | np.ndarray,
    prob_ses: torch.Tensor | np.ndarray,
    class_ids: Sequence[int],
    *,
    nodata: int = const.UInt8_NoData,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aggregate per-class ``(C, ...)`` probability and SE maps into ``(class_mask, win_prob, win_se)``."""
    dev = (
        resolve_device(device)
        if device is not None
        else (probs.device if isinstance(probs, torch.Tensor) else torch.device("cpu"))
    )
    p = as_device_tensor(probs, device=dev)
    se = as_device_tensor(prob_ses, device=dev)
    if p.dtype == torch.uint16:
        p = p.to(torch.int32)
    if se.dtype == torch.uint16:
        se = se.to(torch.int32)
    if p.ndim < 2 or p.shape[0] == 0:
        raise ValueError(f"Expected probs shape (C, ...) with C >= 1, got {tuple(p.shape)}")
    if p.shape != se.shape:
        raise ValueError(f"probs shape {tuple(p.shape)} != prob_ses shape {tuple(se.shape)}")
    if p.shape[0] != len(class_ids):
        raise ValueError(f"class_ids length ({len(class_ids)}) != C ({p.shape[0]})")
    if not (0 <= int(nodata) <= 255):
        raise ValueError(f"nodata must be in [0, 255], got {nodata}")

    c_int = [int(c) for c in class_ids]
    if any(c < 0 or c > 255 or c == int(nodata) for c in c_int):
        raise ValueError(f"class_ids must be in [0, 255] and != nodata ({nodata}), got {c_int}")

    c_ids = torch.tensor(c_int, dtype=torch.uint8, device=dev)

    valid = (p != nodata) & torch.isfinite(p) if p.is_floating_point() else (p != nodata)
    any_valid = valid.any(dim=0)

    p_f = torch.where(valid, p.to(torch.float32), float("-inf"))
    max_p = p_f.max(dim=0, keepdim=True).values
    is_tied_max = valid & (p_f == max_p)

    se_ok = (se != nodata) & torch.isfinite(se) if se.is_floating_point() else (se != nodata)
    se_valid = is_tied_max & se_ok
    se_key = torch.where(
        se_valid,
        se.to(torch.float32),
        torch.where(is_tied_max, 1e9, float("inf")),
    )
    win_idx = se_key.argmin(dim=0)
    win_u = win_idx.unsqueeze(0)

    nd = torch.tensor(int(nodata), dtype=torch.uint8, device=dev)
    win_p_raw = p.gather(0, win_u).squeeze(0)
    win_se_raw = se.gather(0, win_u).squeeze(0)

    if p.is_floating_point():
        win_p_bad = (~torch.isfinite(win_p_raw)) | (win_p_raw == nodata)
        win_prob = torch.where(win_p_bad, nd, torch.round(win_p_raw.to(torch.float32)).clamp(0.0, 255.0).to(torch.uint8))
    else:
        win_prob = win_p_raw.clamp(0, 255).to(torch.uint8)

    if se.is_floating_point():
        win_se_bad = (~torch.isfinite(win_se_raw)) | (win_se_raw == nodata)
        win_se = torch.where(win_se_bad, nd, torch.round(win_se_raw.to(torch.float32)).clamp(0.0, 255.0).to(torch.uint8))
    else:
        win_se = win_se_raw.clamp(0, 255).to(torch.uint8)

    out_cls = torch.where(any_valid, c_ids[win_idx], nd)
    out_prob = torch.where(any_valid, win_prob, nd)
    out_se = torch.where(any_valid, win_se, nd)
    return out_cls, out_prob, out_se


def prob_to_class_with_mask(
    prob: torch.Tensor | np.ndarray,
    class_mask: torch.Tensor | np.ndarray,
    class_ids: Sequence[int],
    prob_thresholds: Sequence[int],
    *,
    other_class_id: int = 0,
    nodata: int = const.UInt8_NoData,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Reassign pixels in ``class_mask`` whose ``prob < threshold`` to ``other_class_id``."""
    if len(class_ids) != len(prob_thresholds):
        raise ValueError(
            f"class_ids ({len(class_ids)}) and prob_thresholds ({len(prob_thresholds)}) must have equal length."
        )
    if not (0 <= int(other_class_id) <= 255):
        raise ValueError(f"other_class_id must be in [0, 255], got {other_class_id}")
    if not (0 <= int(nodata) <= 255):
        raise ValueError(f"nodata must be in [0, 255], got {nodata}")

    dev = (
        resolve_device(device)
        if device is not None
        else (class_mask.device if isinstance(class_mask, torch.Tensor) else torch.device("cpu"))
    )
    p_dev = as_device_tensor(prob, device=dev)
    m_dev = as_device_tensor(class_mask, device=dev)
    if p_dev.dtype == torch.uint16:
        p_dev = p_dev.to(torch.int32)
    if m_dev.dtype == torch.uint16:
        m_dev = m_dev.to(torch.int32)
    if p_dev.shape != m_dev.shape:
        raise ValueError(f"prob shape {tuple(p_dev.shape)} != class_mask shape {tuple(m_dev.shape)}")

    c_int = [int(c) for c in class_ids]
    thr_int = [int(t) for t in prob_thresholds]
    if any(c < 0 or c > 255 for c in c_int):
        raise ValueError(f"class_ids must be in [0, 255], got {c_int}")
    if any(t < 0 or t > 101 for t in thr_int):
        raise ValueError(f"prob_thresholds must be integer percentages in [0, 101], got {thr_int}")

    p_nd = (p_dev == nodata) | (~torch.isfinite(p_dev) if p_dev.is_floating_point() else False)
    m_nd = (m_dev == nodata) | (~torch.isfinite(m_dev) if m_dev.is_floating_point() else False)
    is_nd = p_nd | m_nd

    p_cmp = p_dev.to(torch.float32) if p_dev.is_floating_point() else p_dev.to(torch.int32)
    if m_dev.is_floating_point():
        m_orig = torch.round(torch.where(m_nd, 0.0, m_dev.to(torch.float32))).clamp(0.0, 255.0).to(torch.uint8)
    else:
        m_orig = torch.where(m_nd, 0, m_dev).clamp(0, 255).to(torch.uint8)
    out = m_orig

    other_t = torch.tensor(int(other_class_id), dtype=torch.uint8, device=dev)
    nd_t = torch.tensor(int(nodata), dtype=torch.uint8, device=dev)

    for cid, thr in zip(c_int, thr_int):
        below = (m_orig == cid) & (p_cmp < thr) & (~p_nd)
        out = torch.where(below, other_t, out)

    return torch.where(is_nd, nd_t, out)
