"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not (0.0 <= float(alpha) <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận {alpha}")
    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y).ravel()
    B = float(len(real_y))
    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float)
    synth_X = np.asarray(synth_X, dtype=float)
    synth_y = np.asarray(synth_y).ravel()
    w_real = np.full(len(real_y), (1.0 - alpha) * B / len(real_y)) if len(real_y) > 0 else np.zeros(0)
    w_syn = np.full(len(synth_y), alpha * B / len(synth_y))
    X = np.vstack([real_X, synth_X])
    y = np.concatenate([real_y, synth_y])
    return X, y, np.concatenate([w_real, w_syn]).astype(float)


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows rỗng")

    def _guard(r):
        return float(r["day_clear_f1"]) if "day_clear_f1" in r and r["day_clear_f1"] is not None \
            else float(r["day_clear_recall"])

    base = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_guard = _guard(base)
    base_rec = float(base["day_clear_recall"])
    min_guard = base_guard - max_day_drop
    eligible, rejected = [], []
    for r in sweep_rows:
        ok = (_guard(r) + 1e-12 >= min_guard) and (float(r["day_clear_recall"]) + 1e-12 >= base_rec - max_day_drop)
        (eligible if ok else rejected).append(r)
    if not eligible:
        eligible = [base]
    best = None
    for r in sorted(eligible, key=lambda r: float(r["alpha"])):
        if best is None or float(r["night_rain_recall"]) > float(best["night_rain_recall"]) + 1e-9:
            best = r
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": min_guard,
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": _guard(best),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": sorted(float(r["alpha"]) for r in eligible),
        "rejected_alphas": sorted(float(r["alpha"]) for r in rejected),
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).ravel().astype(int)
    p = np.asarray(y_prob, dtype=float).ravel()
    s = np.asarray(slice_ids).ravel()
    nr, dc = s == 3, s == 0
    rows = []
    for th in np.round(np.linspace(0.15, 0.85, 15), 2):
        pred = (p >= th).astype(int)
        yn, pn = y[nr], pred[nr]
        tp = int(np.sum((yn == 1) & (pn == 1)))
        fp = int(np.sum((yn == 0) & (pn == 1)))
        fn = int(np.sum((yn == 1) & (pn == 0)))
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        yd, pd = y[dc], pred[dc]
        fpd = int(np.sum((yd == 0) & (pd == 1)))
        tnd = int(np.sum((yd == 0) & (pd == 0)))
        fpr = fpd / (fpd + tnd) if fpd + tnd > 0 else 0.0
        rows.append({"threshold": float(th), "night_rain_f1": float(f1),
                     "night_rain_recall": float(rec), "day_clear_fpr": float(fpr)})
    ok = [r for r in rows if r["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if not ok:
        min_fpr = min(r["day_clear_fpr"] for r in rows)
        ok = [r for r in rows if r["day_clear_fpr"] <= min_fpr + 1e-12]
    best = None
    for r in ok:
        if best is None or r["night_rain_f1"] > best["night_rain_f1"] + 1e-9:
            best = r
        elif abs(r["night_rain_f1"] - best["night_rain_f1"]) <= 1e-9 and \
                abs(r["threshold"] - 0.5) < abs(best["threshold"] - 0.5) - 1e-12:
            best = r
    return dict(best)


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    # Chiến lược (không gắn cứng theo một gói dữ liệu cụ thể):
    #   1. Làm sạch gen_pool (Label Trust -> chống rò rỉ val -> khử trùng) và sim_pool (glitch -> Targeted DR).
    #   2. Quét lưới (nguồn tổng hợp × alpha × cân bằng lớp) cùng ngân sách, huấn luyện head.
    #   3. Hiệu chuẩn Platt 1 chiều trên real_val (giữ ECE thấp), rồi chọn ngưỡng.
    #   4. Chấm mỗi cấu hình bằng điểm đại diện: F1 đêm mưa, phạt tụt F1 ban ngày và ECE.
    from lib.model import train_detector_head
    from starter.audit import slice_metrics
    from starter.curation import dedup_and_decontaminate
    from starter.label_trust import filter_label_trust
    from starter.sim_adapt import apply_targeted_dr, estimate_real_gap, sanitize_sim_pool

    X_tr = np.asarray(real_train_X, dtype=float)
    y_tr = np.asarray(real_train_y).ravel().astype(int)
    X_va = np.asarray(real_val_X, dtype=float)
    y_va = np.asarray(real_val_y).ravel().astype(int)
    sl_va = np.asarray(real_val_slices).ravel()
    d = X_tr.shape[1]
    # Bỏ các dòng không hữu hạn để head không ra w = NaN.
    ok_tr = np.all(np.isfinite(X_tr), axis=1)
    X_tr, y_tr = X_tr[ok_tr], y_tr[ok_tr]
    ok_va = np.all(np.isfinite(X_va), axis=1)
    X_va, y_va, sl_va = X_va[ok_va], y_va[ok_va], sl_va[ok_va]
    real_unlabeled_nr = np.asarray(real_unlabeled_nr, dtype=float)
    if real_unlabeled_nr.ndim == 2 and len(real_unlabeled_nr) > 0:
        real_unlabeled_nr = real_unlabeled_nr[np.all(np.isfinite(real_unlabeled_nr), axis=1)]

    def _f1(y, pred):
        tp = int(np.sum((y == 1) & (pred == 1)))
        fp = int(np.sum((y == 0) & (pred == 1)))
        fn = int(np.sum((y == 1) & (pred == 0)))
        return 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    # --- 1. Nguồn tổng hợp đã làm sạch -------------------------------------------------
    sources: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    try:
        gen_emb = np.asarray(gen_pack["emb"], dtype=float)
        gen_lab = np.asarray(gen_pack["label"]).ravel().astype(int)
        finite = np.all(np.isfinite(gen_emb), axis=1)
        trust_keep, _ = filter_label_trust(gen_pack)
        trust_keep = trust_keep & finite
        gen_keep, _ = dedup_and_decontaminate(np.where(finite[:, None], gen_emb, 0.0), trust_keep, X_va)
        if int(np.sum(gen_keep)) > 0:
            sources["gen"] = (gen_emb[gen_keep], gen_lab[gen_keep])
    except Exception:
        pass
    try:
        cs_X, cs_y, _ = sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
        if len(cs_y) > 1 and len(real_unlabeled_nr) > 0:
            gap = estimate_real_gap(cs_X, real_unlabeled_nr)
            sim_dr = np.vstack([apply_targeted_dr(cs_X, gap, seed=s) for s in (12, 13)])
            sources["sim"] = (sim_dr, np.concatenate([cs_y, cs_y]).astype(int))
    except Exception:
        pass
    if "gen" in sources and "sim" in sources:
        sources["gen+sim"] = (np.vstack([sources["gen"][0], sources["sim"][0]]),
                              np.concatenate([sources["gen"][1], sources["sim"][1]]))

    # --- 2. Mốc tham chiếu ban ngày -----------------------------------------------------
    base = train_detector_head(X_tr, y_tr)
    p_base = base.predict_proba(X_va)
    dc = sl_va == 0
    if not np.any(dc):
        dc = sl_va != 3  # không có day_clear trong val: bảo vệ mọi lát cắt không phải đêm mưa
    nr = sl_va == 3
    # Platt chỉ đáng tin khi val có đủ mẫu cả hai lớp.
    use_platt = int(np.sum(y_va == 1)) >= 10 and int(np.sum(y_va == 0)) >= 10
    base_dc_f1 = _f1(y_va[dc], (p_base[dc] >= 0.5).astype(int)) if np.any(dc) else 0.0

    def _platt(z, y):
        # Hồi quy logistic 1 chiều p = sigmoid(a*z + c), Newton có phạt nhỏ.
        a, c = 1.0, 0.0
        for _ in range(50):
            q = 1.0 / (1.0 + np.exp(-np.clip(a * z + c, -35, 35)))
            r = np.maximum(q * (1 - q), 1e-6)
            g = np.array([np.sum((q - y) * z) + 1e-3 * (a - 1.0), np.sum(q - y)])
            H = np.array([[np.sum(r * z * z) + 1e-3, np.sum(r * z)], [np.sum(r * z), np.sum(r) + 1e-6]])
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            a, c = a - step[0], c - step[1]
            if np.max(np.abs(step)) < 1e-8:
                break
        if not (np.isfinite(a) and np.isfinite(c)) or a <= 0:
            return 1.0, 0.0
        return float(a), float(c)

    grid = np.round(np.arange(0.10, 0.901, 0.025), 3)

    def _evaluate(head):
        w = np.asarray(head.w, dtype=float)
        b = float(head.b)
        z = X_va @ w + b
        a, c = _platt(z, y_va.astype(float)) if use_platt else (1.0, 0.0)
        c = float(np.clip(c, -5.0, 5.0))
        w2, b2 = w * a, b * a + c
        p = 1.0 / (1.0 + np.exp(-np.clip(X_va @ w2 + b2, -35, 35)))
        ece = expected_calibration_error(y_va, p)
        best = None
        for th in grid:
            pred = (p >= th).astype(int)
            nr_f1 = _f1(y_va[nr], pred[nr]) if np.any(nr) else 0.0
            dc_f1 = _f1(y_va[dc], pred[dc]) if np.any(dc) else base_dc_f1
            # Cùng thang với tiêu chí chấm, nhưng biên an toàn chặt hơn (0.015 thay vì 0.025)
            # và trần ECE thấp hơn (0.05 thay vì 0.06) để bù độ lạc quan khi chọn trên val.
            nr_score = (nr_f1 - 0.55) / 0.38
            dc_pen = max(0.0, (base_dc_f1 - 0.015) - dc_f1) * 12.0
            score = nr_score - dc_pen - max(0.0, ece - 0.05) * 5.0 - 0.02 * abs(th - 0.5)
            if best is None or score > best[0] + 1e-9:
                best = (score, float(th))
        return best[0], {"w": w2, "b": float(b2), "threshold": best[1]}

    best_score, best_out = _evaluate(base)

    # --- 3. Quét cấu hình cùng ngân sách ------------------------------------------------
    for bal in (False, True):
        for name, (sX, sy) in [("none", (np.zeros((0, d)), np.zeros(0, dtype=int)))] + list(sources.items()):
            alphas = (0.0,) if name == "none" else (0.1, 0.2, 0.3, 0.45, 0.6)
            for alpha in alphas:
                if name == "none" and not bal:
                    continue
                Xm, ym, wm = make_same_budget_mix(X_tr, y_tr, sX, sy, alpha)
                if bal:
                    pos = ym == 1
                    wp, wn = float(np.sum(wm[pos])), float(np.sum(wm[~pos]))
                    if wp > 0 and wn > 0:
                        tot = wp + wn
                        wm = np.where(pos, wm * (0.5 * tot / wp), wm * (0.5 * tot / wn))
                try:
                    head = train_detector_head(Xm, ym, wm)
                    score, out = _evaluate(head)
                except Exception:
                    continue
                if score > best_score + 1e-9:
                    best_score, best_out = score, out

    return {"w": np.asarray(best_out["w"], dtype=float).ravel(), "b": float(best_out["b"]),
            "threshold": float(best_out["threshold"])}
