"""DIFW-KNN v2: Enhanced Domain-Informed Feature-Weighted KNN.

Algorithmic upgrades over DIFW-KNN v1 (all strictly leak-free inside training folds):
  1. Monotonic Signed-Log Transform (`sign(x) * log1p(|x|)`) on heavily skewed
     numeric features (`balance`, `campaign`, `previous`) before Q05-Q95
     clipped interquartile normalization.
  2. Smoothed Hybrid Value Difference Metric (HVDM) for categorical features:
       d_j(x, z) = (1 - alpha_vdm) * I(x_j != z_j) + alpha_vdm * |p_j(x_j) - p_j(z_j)| / span_j
     where p_j(v) is the m-estimate smoothed posterior P(y=1 | x_j=v) fitted
     exclusively on the training fold.
  3. Two-Round Iterative Local-Context Triplet Weight Learning:
     Round 1 learns w^(1) from uniform local-context triplets; Round 2 re-mines
     harder local-context triplets in the w^(1)-weighted space to refine w^(2).
  4. Adaptive Local-Bandwidth Exponential Kernel:
       alpha_i = exp(-beta * d_i / max(d_k, eps))
     which automatically adapts to local neighborhood density without exploding
     near zero distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.feature_weight_optimizer import project_onto_simplex
from src.mixed_type_distance import normalize_feature_weights
from src.preprocessing import (
    DOMAIN_CATEGORICAL_COLS,
    DOMAIN_FEATURE_COLS,
    DOMAIN_NUMERIC_COLS,
    DomainFeatureEngineer,
)


@dataclass
class TripletDissimilarityV2:
    """Per-feature dissimilarity pairs (d_ap, d_an) for triplet margin optimization."""

    d_ap: np.ndarray
    d_an: np.ndarray

NUMERIC_FEATURES: tuple[str, ...] = tuple(DOMAIN_NUMERIC_COLS)
CATEGORICAL_FEATURES: tuple[str, ...] = tuple(DOMAIN_CATEGORICAL_COLS)
DOMAIN_FEATURES: tuple[str, ...] = tuple(DOMAIN_FEATURE_COLS)

SKEWED_NUMERIC_COLS: tuple[str, ...] = ("balance", "campaign", "previous")


@dataclass
class EncodedV2:
    """Encoded representation for DIFW-KNN v2."""

    num_scaled: np.ndarray  # float32 (N, n_num) already divided by Q95-Q05
    cat_codes: np.ndarray   # int32   (N, n_cat)
    cat_vdm: np.ndarray     # float32 (N, n_cat) normalized smoothed posterior in [0, 1]

    @property
    def n_samples(self) -> int:
        return int(self.num_scaled.shape[0])


class HybridVDMMixedMetric:
    """Leak-free Mixed-Type Dissimilarity v2 combining Signed-Log Q95-Q05 + Hybrid VDM."""

    def __init__(
        self,
        alpha_vdm: float = 0.7,
        vdm_smoothing_m: float = 20.0,
        use_signed_log: bool = True,
        q_low: float = 0.05,
        q_high: float = 0.95,
    ) -> None:
        if not (0.0 <= alpha_vdm <= 1.0):
            raise ValueError("alpha_vdm must be in [0, 1].")
        self.alpha_vdm = float(alpha_vdm)
        self.vdm_smoothing_m = float(vdm_smoothing_m)
        self.use_signed_log = bool(use_signed_log)
        self.q_low = float(q_low)
        self.q_high = float(q_high)

        self.feature_engineer_: DomainFeatureEngineer | None = None
        self.feature_names_: tuple[str, ...] = DOMAIN_FEATURES
        self.numeric_cols_: tuple[str, ...] = NUMERIC_FEATURES
        self.categorical_cols_: tuple[str, ...] = CATEGORICAL_FEATURES
        self.skewed_idx_: tuple[int, ...] = tuple(
            i for i, c in enumerate(NUMERIC_FEATURES) if c in SKEWED_NUMERIC_COLS
        )

        self.ranges_: np.ndarray | None = None
        self.cat_maps_: dict[str, dict[str, int]] = {}
        self.cat_cardinalities_: list[int] = []
        self.vdm_maps_: dict[str, dict[str, float]] = {}
        self.vdm_default_: dict[str, float] = {}
        self.prior_pos_: float = 0.117

    def _apply_signed_log(self, arr: np.ndarray) -> np.ndarray:
        out = arr.astype(np.float64, copy=True)
        if self.use_signed_log:
            for idx in self.skewed_idx_:
                x = out[:, idx]
                out[:, idx] = np.sign(x) * np.log1p(np.abs(x))
        return out

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray) -> "HybridVDMMixedMetric":
        """Fit all scaling ranges and VDM posteriors strictly on training data."""
        y = np.asarray(y_train, dtype=np.float64)
        self.prior_pos_ = float(np.mean(y))

        self.feature_engineer_ = DomainFeatureEngineer().fit(X_train)
        df = self.feature_engineer_.transform(X_train)

        # Numeric Q95-Q05 ranges (after optional signed-log on skewed columns)
        num_raw = df[list(self.numeric_cols_)].to_numpy(dtype=np.float64)
        num_t = self._apply_signed_log(num_raw)
        q_lo = np.quantile(num_t, self.q_low, axis=0)
        q_hi = np.quantile(num_t, self.q_high, axis=0)
        ranges = q_hi - q_lo
        # Guard against zero-span features
        for j in range(len(ranges)):
            if ranges[j] <= 1e-12:
                std_j = float(np.std(num_t[:, j]))
                ranges[j] = std_j if std_j > 1e-12 else 1.0
        self.ranges_ = ranges.astype(np.float64)

        # Categorical maps + m-estimate smoothed VDM posteriors
        self.cat_maps_ = {}
        self.cat_cardinalities_ = []
        self.vdm_maps_ = {}
        self.vdm_default_ = {}

        m0 = self.vdm_smoothing_m
        for col in self.categorical_cols_:
            vals = df[col].astype(str).to_numpy()
            cats = sorted(pd.unique(vals))
            self.cat_maps_[col] = {c: idx for idx, c in enumerate(cats)}
            self.cat_cardinalities_.append(len(cats))

            posteriors: dict[str, float] = {}
            for c in cats:
                mask = vals == c
                n_c = float(np.sum(mask))
                n_pos = float(np.sum(y[mask]))
                posteriors[c] = (n_pos + m0 * self.prior_pos_) / (n_c + m0)

            p_vals = list(posteriors.values())
            p_min, p_max = min(p_vals), max(p_vals)
            span = max(p_max - p_min, 1e-6)
            self.vdm_maps_[col] = {c: (p - p_min) / span for c, p in posteriors.items()}
            self.vdm_default_[col] = float(np.clip((self.prior_pos_ - p_min) / span, 0.0, 1.0))

        return self

    def transform(self, X: pd.DataFrame) -> EncodedV2:
        """Transform DataFrame into pre-scaled numeric, categorical code, and VDM arrays."""
        assert self.feature_engineer_ is not None and self.ranges_ is not None
        df = self.feature_engineer_.transform(X)

        num_raw = df[list(self.numeric_cols_)].to_numpy(dtype=np.float64)
        num_t = self._apply_signed_log(num_raw)
        num_scaled = (num_t / self.ranges_[None, :]).astype(np.float32)

        n = len(df)
        n_cat = len(self.categorical_cols_)
        cat_codes = np.empty((n, n_cat), dtype=np.int32)
        cat_vdm = np.empty((n, n_cat), dtype=np.float32)

        for j, col in enumerate(self.categorical_cols_):
            cmap = self.cat_maps_[col]
            vmap = self.vdm_maps_[col]
            vdef = self.vdm_default_[col]
            vals = df[col].astype(str).tolist()
            cat_codes[:, j] = [cmap.get(v, -1) for v in vals]
            cat_vdm[:, j] = [vmap.get(v, vdef) for v in vals]

        return EncodedV2(num_scaled=num_scaled, cat_codes=cat_codes, cat_vdm=cat_vdm)

    def build_weighted_onehot(self, cat_codes: np.ndarray, w_mismatch: np.ndarray) -> np.ndarray:
        """Build weighted one-hot matrix for exact categorical mismatch via OpenBLAS SGEMM."""
        n = cat_codes.shape[0]
        total_cols = sum(self.cat_cardinalities_)
        oh = np.zeros((n, total_cols), dtype=np.float32)
        offset = 0
        row_idx = np.arange(n)
        for j, card in enumerate(self.cat_cardinalities_):
            wj = float(w_mismatch[j])
            if wj > 0.0:
                codes = cat_codes[:, j]
                valid = codes >= 0
                oh[row_idx[valid], offset + codes[valid]] = np.sqrt(wj)
            offset += card
        return oh

    def pair_feature_dissimilarity(
        self, enc: EncodedV2, idx_a: np.ndarray, idx_b: np.ndarray
    ) -> np.ndarray:
        """Compute per-feature dissimilarity matrix (M, 16) for index pairs (idx_a, idx_b)."""
        d_num = np.minimum(1.0, np.abs(enc.num_scaled[idx_a] - enc.num_scaled[idx_b])).astype(
            np.float64
        )
        c_a = enc.cat_codes[idx_a]
        c_b = enc.cat_codes[idx_b]
        mismatch = ((c_a != c_b) | (c_a < 0) | (c_b < 0)).astype(np.float64)
        vdm_diff = np.minimum(1.0, np.abs(enc.cat_vdm[idx_a] - enc.cat_vdm[idx_b])).astype(
            np.float64
        )
        d_cat = (1.0 - self.alpha_vdm) * mismatch + self.alpha_vdm * vdm_diff
        return np.hstack([d_num, d_cat])

    def top_k_search(
        self,
        enc_q: EncodedV2,
        enc_r: EncodedV2,
        weights: np.ndarray,
        max_k: int,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact top-k neighbor search using OpenBLAS SGEMM + preallocated float32 buffers."""
        w = normalize_feature_weights(weights, n_features=len(self.feature_names_))
        n_num = len(self.numeric_cols_)
        n_cat = len(self.categorical_cols_)

        w_num = w[:n_num].astype(np.float32)
        w_cat = w[n_num:].astype(np.float32)

        w_mismatch = w_cat * np.float32(1.0 - self.alpha_vdm)
        w_vdm = w_cat * np.float32(self.alpha_vdm)
        w_mismatch_sum = np.float32(np.sum(w_mismatch))

        use_mismatch = float(w_mismatch_sum) > 1e-12
        if use_mismatch:
            r_oh = self.build_weighted_onehot(enc_r.cat_codes, w_mismatch)
            q_oh = self.build_weighted_onehot(enc_q.cat_codes, w_mismatch)
        else:
            r_oh = q_oh = None

        n_q = enc_q.n_samples
        n_r = enc_r.n_samples
        top_distances = np.empty((n_q, max_k), dtype=np.float64)
        top_indices = np.empty((n_q, max_k), dtype=np.int64)
        buf_full = np.empty((batch_size, n_r), dtype=np.float32)

        for start in range(0, n_q, batch_size):
            end = min(start + batch_size, n_q)
            b_len = end - start
            buf = buf_full[:b_len]

            if use_mismatch and q_oh is not None and r_oh is not None:
                acc = w_mismatch_sum - (q_oh[start:end] @ r_oh.T)
                np.maximum(acc, 0.0, out=acc)
            else:
                acc = np.zeros((b_len, n_r), dtype=np.float32)

            # Numeric clipped Q95-Q05 distances
            q_num = enc_q.num_scaled[start:end]
            for j in range(n_num):
                wj = float(w_num[j])
                if wj <= 0.0:
                    continue
                np.subtract(q_num[:, j : j + 1], enc_r.num_scaled[:, j][None, :], out=buf)
                np.abs(buf, out=buf)
                np.minimum(buf, 1.0, out=buf)
                buf *= wj
                acc += buf

            # Categorical VDM distances
            if self.alpha_vdm > 0.0:
                q_vdm = enc_q.cat_vdm[start:end]
                for j in range(n_cat):
                    wj = float(w_vdm[j])
                    if wj <= 0.0:
                        continue
                    np.subtract(q_vdm[:, j : j + 1], enc_r.cat_vdm[:, j][None, :], out=buf)
                    np.abs(buf, out=buf)
                    np.minimum(buf, 1.0, out=buf)
                    buf *= wj
                    acc += buf

            part_idx = np.argpartition(acc, kth=max_k - 1, axis=1)[:, :max_k]
            part_dist = np.take_along_axis(acc, part_idx, axis=1)
            order = np.argsort(part_dist, axis=1, kind="stable")
            top_indices[start:end] = np.take_along_axis(part_idx, order, axis=1)
            top_distances[start:end] = np.take_along_axis(part_dist, order, axis=1).astype(
                np.float64
            )

        return top_distances, top_indices


def sample_local_context_triplets_v2(
    enc: EncodedV2,
    y: np.ndarray,
    metric: HybridVDMMixedMetric,
    weights: np.ndarray,
    n_triplets: int = 24000,
    candidate_pool_size: int = 25,
    random_state: int = 42,
) -> TripletDissimilarityV2:
    """Sample class-balanced local-context triplets in the current w-weighted space."""
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y, dtype=int)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]

    n_pos_anchors = n_triplets // 2
    n_neg_anchors = n_triplets - n_pos_anchors

    anchors = np.concatenate(
        [
            rng.choice(pos_idx, size=n_pos_anchors, replace=True),
            rng.choice(neg_idx, size=n_neg_anchors, replace=True),
        ]
    )
    rng.shuffle(anchors)
    anchor_labels = y_arr[anchors]

    w = normalize_feature_weights(weights, n_features=len(metric.feature_names_))
    pos_selected = np.empty(n_triplets, dtype=np.int64)
    neg_selected = np.empty(n_triplets, dtype=np.int64)

    chunk_size = 2000
    for start in range(0, n_triplets, chunk_size):
        end = min(start + chunk_size, n_triplets)
        b_len = end - start
        anc_chunk = anchors[start:end]
        lbl_chunk = anchor_labels[start:end]

        # Build candidate pools for positives and negatives
        pos_cands = np.empty((b_len, candidate_pool_size), dtype=np.int64)
        neg_cands = np.empty((b_len, candidate_pool_size), dtype=np.int64)

        is_pos = lbl_chunk == 1
        n_p = int(np.sum(is_pos))
        n_n = b_len - n_p
        if n_p > 0:
            pos_cands[is_pos] = rng.choice(pos_idx, size=(n_p, candidate_pool_size), replace=True)
            neg_cands[is_pos] = rng.choice(neg_idx, size=(n_p, candidate_pool_size), replace=True)
        if n_n > 0:
            pos_cands[~is_pos] = rng.choice(neg_idx, size=(n_n, candidate_pool_size), replace=True)
            neg_cands[~is_pos] = rng.choice(pos_idx, size=(n_n, candidate_pool_size), replace=True)

        # Evaluate weighted distances from anchor to candidate pools (nearest same-class, nearest diff-class)
        anc_rep = np.repeat(anc_chunk, candidate_pool_size)
        d_ap_all = (
            metric.pair_feature_dissimilarity(enc, anc_rep, pos_cands.ravel()) @ w
        ).reshape(b_len, candidate_pool_size)
        d_an_all = (
            metric.pair_feature_dissimilarity(enc, anc_rep, neg_cands.ravel()) @ w
        ).reshape(b_len, candidate_pool_size)

        # Exclude exact self-match for positive pool
        same_as_anc = pos_cands == anc_chunk[:, None]
        d_ap_all = np.where(same_as_anc, np.inf, d_ap_all)

        best_p = np.argmin(d_ap_all, axis=1)
        best_n = np.argmin(d_an_all, axis=1)
        pos_selected[start:end] = pos_cands[np.arange(b_len), best_p]
        neg_selected[start:end] = neg_cands[np.arange(b_len), best_n]

    d_ap = metric.pair_feature_dissimilarity(enc, anchors, pos_selected)
    d_an = metric.pair_feature_dissimilarity(enc, anchors, neg_selected)
    return TripletDissimilarityV2(d_ap=d_ap, d_an=d_an)


def optimize_weights_pgd(
    triplet_batch: TripletDissimilarityV2,
    margin: float = 0.40,
    reg_lambda: float = 0.15,
    learning_rate: float = 0.5,
    max_iter: int = 180,
    tol: float = 1e-7,
) -> tuple[np.ndarray, list[float]]:
    """Simplex Projected Gradient Descent for Triplet Margin Loss."""
    delta = triplet_batch.d_ap - triplet_batch.d_an  # (B, D)
    n_triplets, n_features = delta.shape
    u = np.full(n_features, 1.0 / n_features, dtype=np.float64)
    w = u.copy()
    loss_history: list[float] = []

    for step in range(max_iter):
        violations = margin + (delta @ w)
        active = violations > 0.0
        hinge_loss = float(np.mean(np.maximum(0.0, violations)))
        reg_loss = float(reg_lambda * np.sum((w - u) ** 2))
        loss_history.append(hinge_loss + reg_loss)

        if np.any(active):
            grad_hinge = np.sum(delta[active], axis=0) / float(n_triplets)
        else:
            grad_hinge = np.zeros(n_features, dtype=np.float64)
        grad = grad_hinge + 2.0 * reg_lambda * (w - u)

        lr_t = learning_rate / np.sqrt(1.0 + 0.05 * step)
        w_new = project_onto_simplex(w - lr_t * grad)
        if np.linalg.norm(w_new - w) < tol:
            w = w_new
            break
        w = w_new

    return w, loss_history


def fit_iterative_triplet_weights_v2(
    enc: EncodedV2,
    y: np.ndarray,
    metric: HybridVDMMixedMetric,
    margin: float = 0.40,
    reg_lambda: float = 0.15,
    n_rounds: int = 2,
    n_triplets: int = 24000,
    candidate_pool_size: int = 25,
    max_iter: int = 180,
    random_state: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Multi-round iterative local-context triplet weight learning."""
    n_features = len(metric.feature_names_)
    w = np.full(n_features, 1.0 / n_features, dtype=np.float64)
    all_losses: list[float] = []

    for r in range(n_rounds):
        batch = sample_local_context_triplets_v2(
            enc=enc,
            y=y,
            metric=metric,
            weights=w,
            n_triplets=n_triplets,
            candidate_pool_size=candidate_pool_size,
            random_state=random_state + 1000 * r,
        )
        w, losses = optimize_weights_pgd(
            batch,
            margin=margin,
            reg_lambda=reg_lambda,
            max_iter=max_iter,
        )
        all_losses.extend(losses)

    return w, all_losses


def predict_proba_v2(
    y_ref: np.ndarray,
    top_distances: np.ndarray,
    top_indices: np.ndarray,
    k: int,
    kernel: Literal["power", "adaptive_exp"] = "adaptive_exp",
    param: float = 2.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Estimate local positive score using power kernel or adaptive local-bandwidth exp kernel."""
    y_nn = y_ref[top_indices[:, :k]].astype(np.float64)
    d_nn = top_distances[:, :k]

    if kernel == "power":
        if param == 0.0:
            return y_nn.mean(axis=1)
        alpha = np.power(d_nn + eps, -param)
    elif kernel == "adaptive_exp":
        # Self-tuning local bandwidth sigma_x = d_(k)
        d_k = np.maximum(d_nn[:, -1:], eps)
        alpha = np.exp(-param * (d_nn / d_k))
    else:
        raise ValueError(f"Unsupported kernel: {kernel}")

    return (alpha * y_nn).sum(axis=1) / alpha.sum(axis=1)
