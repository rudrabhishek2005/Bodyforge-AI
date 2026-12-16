"""Extended Relative Phase (ERP), biomechanical pose signals, and repetition counting.

Implements the base paper's signal processing (Woo & Jeong, IEEE Access 2025):
- Hampel outlier filtering + Savitzky-Golay smoothing
- Phase portrait normalization (robust IQR + MinMax [-1, 1])
- Relative Phase Angle (Delta Phi_Angle) and Relative Phase Distance (Delta Phi_Distance)
Extended across three exercises (bodyweight-squat, push-up, biceps-curl) and
multi-view recordings (front, side, diagonal) using bilateral and 3D world landmarks.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, medfilt, savgol_filter

EXERCISES = ("bodyweight-squat", "push-up", "biceps-curl")
FORM_LABELS = {"good": 0, "incorrect": 1}

# MediaPipe Pose indices: left [11,13,15,23,25,27,29,31], right [12,14,16,24,26,28,30,32]
# Order per side: 0=shoulder, 1=elbow, 2=wrist, 3=hip, 4=knee, 5=ankle, 6=heel, 7=toe
SIDE_LANDMARKS = np.array(
    [
        [11, 13, 15, 23, 25, 27, 29, 31],
        [12, 14, 16, 24, 26, 28, 30, 32],
    ],
    dtype=int,
)

UNIVERSAL_CHANNEL_NAMES = [
    "avg_knee_angle",
    "avg_hip_angle",
    "avg_elbow_angle",
    "avg_shoulder_angle",
    "torso_vertical_tilt",
    "body_horizontal_ratio",
    "hip_knee_rel_y",
    "wrist_shoulder_rel_y",
    "left_elbow_angle",
    "right_elbow_angle",
    "elbow_asymmetry",
    "knee_asymmetry",
    "erp_hip_knee_angle",
    "erp_hip_knee_dist",
    "erp_shldr_elbow_angle",
    "erp_shldr_elbow_dist",
    "erp_lr_elbow_angle",
    "erp_lr_elbow_dist",
]

EXERCISE_SIGNALS = {
    "bodyweight-squat": [
        "knee_angle",
        "hip_angle",
        "ankle_angle",
        "torso_lean",
        "hip_heel_height",
        "knee_toe_horizontal",
        "heel_toe_height",
        "hip_knee_height",
        "knee_valgus_width",
        "symmetry_knee_diff",
    ],
    "push-up": [
        "elbow_angle",
        "hip_line_angle",
        "shoulder_angle",
        "hip_line_offset",
        "wrist_shoulder_vertical",
        "wrist_shoulder_horizontal",
        "body_tilt",
        "elbow_shoulder_vertical",
        "elbow_flare_width",
        "symmetry_elbow_diff",
    ],
    "biceps-curl": [
        "left_elbow",
        "right_elbow",
        "min_elbow",
        "max_elbow",
        "elbow_difference",
        "left_upper_arm_tilt",
        "right_upper_arm_tilt",
        "left_wrist_height",
        "right_wrist_height",
        "left_elbow_offset",
        "right_elbow_offset",
        "torso_sway",
    ],
}


def hampel_filter(signal: np.ndarray, window_size: int = 5, n_sigmas: float = 3.0) -> np.ndarray:
    """Replace local spike outliers using median +/- n_sigmas * MAD (Woo & Jeong, 2025)."""
    x = np.asarray(signal, dtype=np.float64).copy()
    n = len(x)
    if n < 5:
        return x
    half = max(1, window_size // 2)
    k = 1.4826
    out = x.copy()
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        win = x[lo:hi]
        win = win[np.isfinite(win)]
        if len(win) < 3:
            continue
        med = np.median(win)
        mad = k * np.median(np.abs(win - med))
        if mad > 1e-8 and np.isfinite(x[i]) and abs(x[i] - med) > n_sigmas * mad:
            out[i] = med
    return out


def savgol_smooth(signal: np.ndarray, window_length: int = 7, polyorder: int = 2) -> np.ndarray:
    """Apply Savitzky-Golay smoothing after interpolating NaNs."""
    x = np.asarray(signal, dtype=np.float64).copy()
    n = len(x)
    if n == 0:
        return x
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    if not ok.all():
        idx = np.arange(n)
        x = np.interp(idx, idx[ok], x[ok])
    x = hampel_filter(x, window_size=5, n_sigmas=3.0)
    wl = min(window_length, n if n % 2 == 1 else n - 1)
    if wl >= polyorder + 2 and wl >= 3:
        x = savgol_filter(x, window_length=wl, polyorder=polyorder, mode="interp")
    return x


def _joint_angle_nd(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Normalized angle in [0, 1] (multiplied by 180 for degrees) at vertex b."""
    u = a - b
    v = c - b
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    if not np.isfinite(denom) or denom < 1e-8:
        return np.nan
    cos_val = float(np.clip(np.dot(u, v) / denom, -1.0, 1.0))
    return float(np.arccos(cos_val) / np.pi)


def _vertical_tilt_2d(v: np.ndarray) -> float:
    """Normalized angle relative to vertical axis in [0, 0.5]."""
    norm = float(np.linalg.norm(v[:2]))
    if not np.isfinite(norm) or norm < 1e-8:
        return np.nan
    return float(np.arccos(np.clip(abs(v[1]) / norm, 0.0, 1.0)) / np.pi)


def _normalize_phase_plane(x: np.ndarray, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Robust IQR + [-1, 1] MinMax normalization from Eqs. (8)-(9)."""
    def _scale(arr: np.ndarray) -> np.ndarray:
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        rb = (arr - q1) / iqr if iqr > 1e-8 else arr - np.median(arr)
        mn, mx = np.min(rb), np.max(rb)
        if mx - mn > 1e-8:
            return 2.0 * (rb - mn) / (mx - mn) - 1.0
        return np.zeros_like(rb)

    return _scale(x), _scale(omega)


def compute_erp_pair(sig_a: np.ndarray, sig_b: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute DeltaPhi_Angle and DeltaPhi_Distance between two joint trajectories."""
    n = len(t)
    if n < 4:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    a = savgol_smooth(sig_a)
    b = savgol_smooth(sig_b)
    # Use monotonic time spacing for gradient stability
    t_safe = np.asarray(t, dtype=np.float64)
    if np.any(np.diff(t_safe) <= 1e-6):
        t_safe = np.arange(n, dtype=np.float64) * 0.1
    va = np.gradient(a, t_safe)
    vb = np.gradient(b, t_safe)
    a_n, va_n = _normalize_phase_plane(a, va)
    b_n, vb_n = _normalize_phase_plane(b, vb)

    phi_a = np.unwrap(np.arctan2(a_n, va_n))
    phi_b = np.unwrap(np.arctan2(b_n, vb_n))
    delta_angle = np.sin(phi_a - phi_b)  # bounded phase difference [-1, 1]

    pd_a = np.sqrt(a_n**2 + va_n**2)
    pd_b = np.sqrt(b_n**2 + vb_n**2)
    delta_dist = pd_a - pd_b
    return delta_angle, delta_dist


def extract_universal_frame(
    landmarks_2d: np.ndarray,
    aspect: float,
    world_3d: np.ndarray | None = None,
    vis_thresh: float = 0.25,
) -> np.ndarray | None:
    """Extract 12 view-robust universal biomechanical features per frame.

    landmarks_2d: (33, 4) -> [x, y, z, visibility]
    world_3d: optional (33, 3) metric 3D coordinates
    """
    lm = np.asarray(landmarks_2d, dtype=np.float64)
    if lm.shape[0] < 33:
        return None
    vis = lm[:, 3]
    coords_2d = lm[:, :2] * np.array([aspect, 1.0])
    use_3d = world_3d is not None and np.isfinite(world_3d).all()
    pts = np.asarray(world_3d, dtype=np.float64) if use_3d else coords_2d

    def _side_angles(idxs: np.ndarray) -> tuple[float, float, float, float, float]:
        # [shoulder, elbow, wrist, hip, knee, ankle]
        s_vis = vis[idxs[:6]]
        if np.mean(s_vis >= vis_thresh) < 0.5:
            return (np.nan, np.nan, np.nan, np.nan, np.nan)
        sh, el, wr, hp, kn, ak = [pts[i] for i in idxs[:6]]
        knee_ang = _joint_angle_nd(hp, kn, ak) if min(vis[idxs[3]], vis[idxs[4]], vis[idxs[5]]) >= vis_thresh else np.nan
        hip_ang = _joint_angle_nd(sh, hp, kn) if min(vis[idxs[0]], vis[idxs[3]], vis[idxs[4]]) >= vis_thresh else np.nan
        elbow_ang = _joint_angle_nd(sh, el, wr) if min(vis[idxs[0]], vis[idxs[1]], vis[idxs[2]]) >= vis_thresh else np.nan
        shldr_ang = _joint_angle_nd(el, sh, hp) if min(vis[idxs[1]], vis[idxs[0]], vis[idxs[3]]) >= vis_thresh else np.nan
        tilt = _vertical_tilt_2d(coords_2d[idxs[0]] - coords_2d[idxs[3]])
        return knee_ang, hip_ang, elbow_ang, shldr_ang, tilt

    l_ang = _side_angles(SIDE_LANDMARKS[0])
    r_ang = _side_angles(SIDE_LANDMARKS[1])

    def _nanmean_pair(a: float, b: float) -> float:
        vals = [v for v in (a, b) if np.isfinite(v)]
        return float(np.mean(vals)) if vals else np.nan

    avg_knee = _nanmean_pair(l_ang[0], r_ang[0])
    avg_hip = _nanmean_pair(l_ang[1], r_ang[1])
    avg_elbow = _nanmean_pair(l_ang[2], r_ang[2])
    avg_shldr = _nanmean_pair(l_ang[3], r_ang[3])
    torso_tilt = _nanmean_pair(l_ang[4], r_ang[4])

    # Bounding-box aspect and vertical relative offsets in 2D image plane
    body_idx = SIDE_LANDMARKS.ravel()
    valid_pts = coords_2d[body_idx][vis[body_idx] >= vis_thresh]
    if len(valid_pts) < 4:
        return None
    w_span = float(np.ptp(valid_pts[:, 0]))
    h_span = max(float(np.ptp(valid_pts[:, 1])), 1e-4)
    body_hw_ratio = w_span / h_span

    mid_sh = 0.5 * (coords_2d[11] + coords_2d[12])
    mid_hp = 0.5 * (coords_2d[23] + coords_2d[24])
    mid_kn = 0.5 * (coords_2d[25] + coords_2d[26])
    mid_wr = 0.5 * (coords_2d[15] + coords_2d[16])
    torso_len = max(float(np.linalg.norm(mid_sh - mid_hp)), 0.02)

    hip_knee_y = float((mid_hp[1] - mid_kn[1]) / torso_len)
    wrist_shldr_y = float((mid_wr[1] - mid_sh[1]) / torso_len)

    elbow_asym = abs(l_ang[2] - r_ang[2]) if np.isfinite(l_ang[2]) and np.isfinite(r_ang[2]) else np.nan
    knee_asym = abs(l_ang[0] - r_ang[0]) if np.isfinite(l_ang[0]) and np.isfinite(r_ang[0]) else np.nan

    return np.array(
        [
            avg_knee,
            avg_hip,
            avg_elbow,
            avg_shldr,
            torso_tilt,
            body_hw_ratio,
            hip_knee_y,
            wrist_shldr_y,
            l_ang[2],
            r_ang[2],
            elbow_asym,
            knee_asym,
        ],
        dtype=np.float32,
    )


def build_universal_sequence(
    t: np.ndarray,
    landmarks_2d: np.ndarray,
    aspect: float,
    world_3d: np.ndarray | None = None,
    seq_len: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (T, 18) universal + ERP trajectories and resample to (seq_len, 18)."""
    frames = []
    valid_t = []
    for i in range(len(landmarks_2d)):
        w3 = world_3d[i] if world_3d is not None else None
        feat = extract_universal_frame(landmarks_2d[i], aspect=aspect, world_3d=w3)
        if feat is not None:
            frames.append(feat)
            valid_t.append(t[i])
    if len(frames) < 4:
        return np.zeros((0, 18), dtype=np.float32), np.zeros((seq_len, 18), dtype=np.float32)

    arr = np.vstack(frames).astype(np.float64)
    tv = np.asarray(valid_t, dtype=np.float64)
    # Interpolate missing channels across time
    idx = np.arange(len(arr))
    for c in range(arr.shape[1]):
        ok = np.isfinite(arr[:, c])
        if ok.sum() >= 2:
            arr[:, c] = savgol_smooth(np.interp(idx, idx[ok], arr[ok, c]))
        elif ok.sum() == 1:
            arr[:, c] = arr[ok, c][0]
        else:
            arr[:, c] = 0.0

    # Append 6 ERP channels (hip-knee, shoulder-elbow, left-right elbow)
    erp1_a, erp1_d = compute_erp_pair(arr[:, 1], arr[:, 0], tv)
    erp2_a, erp2_d = compute_erp_pair(arr[:, 3], arr[:, 2], tv)
    erp3_a, erp3_d = compute_erp_pair(arr[:, 8], arr[:, 9], tv)
    full = np.column_stack([arr, erp1_a, erp1_d, erp2_a, erp2_d, erp3_a, erp3_d]).astype(np.float32)

    # Resample to fixed sequence length for 1D-CNN / BiLSTM
    grid_src = np.linspace(0.0, 1.0, len(full))
    grid_dst = np.linspace(0.0, 1.0, seq_len)
    seq = np.column_stack([np.interp(grid_dst, grid_src, full[:, c]) for c in range(full.shape[1])]).astype(np.float32)
    return full, seq


def extract_exercise_frame(
    landmarks_2d: np.ndarray,
    aspect: float,
    exercise: str,
    world_3d: np.ndarray | None = None,
    vis_thresh: float = 0.25,
) -> np.ndarray | None:
    """View-robust bilateral + 3D world pose features for form classification."""
    lm = np.asarray(landmarks_2d, dtype=np.float64)
    if lm.shape[0] < 33:
        return None
    vis = lm[:, 3]
    p2d = lm[:, :2] * np.array([aspect, 1.0])
    use_3d = world_3d is not None and np.isfinite(world_3d).all()
    p3d = np.asarray(world_3d, dtype=np.float64) if use_3d else p2d

    def _get_side(k: int):
        idxs = SIDE_LANDMARKS[k]
        return p2d[idxs], p3d[idxs], vis[idxs]

    l2, l3, lv = _get_side(0)
    r2, r3, rv = _get_side(1)

    if exercise == "bodyweight-squat":
        req = [0, 3, 4, 5]  # shoulder, hip, knee, ankle (toe optional via ankle fallback)
        scores = []
        for s2, s3, sv in ((l2, l3, lv), (r2, r3, rv)):
            if np.mean(sv[req] >= vis_thresh) < 0.75:
                continue
            torso = float(np.linalg.norm(s2[0] - s2[3]))
            if torso < 0.015:
                continue
            toe2 = s2[7] if sv[7] >= vis_thresh else s2[5]
            toe3 = s3[7] if sv[7] >= vis_thresh else s3[5]
            heel2 = s2[6] if sv[6] >= vis_thresh else s2[5]
            knee_ang = _joint_angle_nd(s3[3], s3[4], s3[5])
            hip_ang = _joint_angle_nd(s3[0], s3[3], s3[4])
            ankle_ang = _joint_angle_nd(s3[4], s3[5], toe3)
            torso_lean = _vertical_tilt_2d(s2[0] - s2[3])
            hip_heel_h = (s2[3, 1] - heel2[1]) / torso
            knee_toe_x = abs(s2[4, 0] - toe2[0]) / torso
            heel_toe_h = (heel2[1] - toe2[1]) / torso
            hip_knee_h = (s2[3, 1] - s2[4, 1]) / torso
            scores.append((float(np.mean(sv[req])), np.array([
                knee_ang, hip_ang, ankle_ang, torso_lean,
                hip_heel_h, knee_toe_x, heel_toe_h, hip_knee_h
            ])))
        if not scores:
            return None
        _, best = max(scores, key=lambda x: x[0])
        # Bilateral knee width & asymmetry (crucial for front/diagonal valgus detection)
        hip_w = max(float(np.linalg.norm(l2[3] - r2[3])), 0.02)
        knee_w = float(np.linalg.norm(l2[4] - r2[4])) / hip_w
        lk = _joint_angle_nd(l3[3], l3[4], l3[5])
        rk = _joint_angle_nd(r3[3], r3[4], r3[5])
        sym = abs(lk - rk) if np.isfinite(lk) and np.isfinite(rk) else 0.0
        return np.append(best, [knee_w, sym]).astype(np.float32)

    if exercise == "push-up":
        # Note: ankle may be partially occluded in front-view push-ups -> knee/hip fallback!
        req = [0, 1, 2, 3]  # shoulder, elbow, wrist, hip
        scores = []
        for s2, s3, sv in ((l2, l3, lv), (r2, r3, rv)):
            if np.mean(sv[req] >= vis_thresh) < 0.75:
                continue
            distal2 = s2[5] if sv[5] >= vis_thresh else (s2[4] if sv[4] >= vis_thresh else s2[3])
            distal3 = s3[5] if sv[5] >= vis_thresh else (s3[4] if sv[4] >= vis_thresh else s3[3])
            body = distal2 - s2[0]
            length = max(float(np.linalg.norm(body)), float(np.linalg.norm(s2[3] - s2[0])) * 1.6, 0.02)
            hip_vec = s2[3] - s2[0]
            offset = abs(body[0] * hip_vec[1] - body[1] * hip_vec[0]) / (length**2)
            elbow_ang = _joint_angle_nd(s3[0], s3[1], s3[2])
            hip_line_ang = _joint_angle_nd(s3[0], s3[3], distal3)
            shldr_ang = _joint_angle_nd(s3[1], s3[0], s3[3])
            wrist_shldr_v = (s2[2, 1] - s2[0, 1]) / length
            wrist_shldr_h = abs(s2[2, 0] - s2[0, 0]) / length
            body_tilt = _vertical_tilt_2d(body)
            elbow_shldr_v = (s2[1, 1] - s2[0, 1]) / length
            scores.append((float(np.mean(sv[req])), np.array([
                elbow_ang, hip_line_ang, shldr_ang, offset,
                wrist_shldr_v, wrist_shldr_h, body_tilt, elbow_shldr_v
            ])))
        if not scores:
            return None
        _, best = max(scores, key=lambda x: x[0])
        sh_w = max(float(np.linalg.norm(l2[0] - r2[0])), 0.02)
        elbow_flare = float(np.linalg.norm(l2[1] - r2[1])) / sh_w
        le = _joint_angle_nd(l3[0], l3[1], l3[2])
        re = _joint_angle_nd(r3[0], r3[1], r3[2])
        sym = abs(le - re) if np.isfinite(le) and np.isfinite(re) else 0.0
        return np.append(best, [elbow_flare, sym]).astype(np.float32)

    # biceps-curl
    req = [0, 1, 2, 3]
    side_vals = []
    for s2, s3, sv in ((l2, l3, lv), (r2, r3, rv)):
        torso = float(np.linalg.norm(s2[0] - s2[3]))
        if np.mean(sv[req] >= vis_thresh) < 0.75 or torso < 0.015:
            side_vals.append(np.full(4, np.nan))
        else:
            side_vals.append(np.array([
                _joint_angle_nd(s3[0], s3[1], s3[2]),
                _vertical_tilt_2d(s2[1] - s2[0]),
                (s2[2, 1] - s2[0, 1]) / torso,
                float(np.linalg.norm(s2[1] - s2[3])) / torso,
            ]))
    l_f, r_f = side_vals
    if not (np.isfinite(l_f).any() or np.isfinite(r_f).any()):
        return None
    elbows = np.array([l_f[0], r_f[0]])
    finite_e = elbows[np.isfinite(elbows)]
    mid_sh = 0.5 * (l2[0] + r2[0])
    mid_hp = 0.5 * (l2[3] + r2[3])
    torso_sway = _vertical_tilt_2d(mid_sh - mid_hp)
    return np.array([
        l_f[0], r_f[0],
        float(finite_e.min()) if len(finite_e) else np.nan,
        float(finite_e.max()) if len(finite_e) == 2 else np.nan,
        abs(float(finite_e[0] - finite_e[1])) if len(finite_e) == 2 else np.nan,
        l_f[1], r_f[1],
        l_f[2], r_f[2],
        l_f[3], r_f[3],
        torso_sway,
    ], dtype=np.float32)


def _signal_summary_and_motion(t: np.ndarray, v: np.ndarray, max_gap_s: float = 0.8) -> list[float]:
    ok = np.isfinite(v)
    t, v = t[ok], v[ok]
    if len(v) < 3:
        return [np.nan] * 10
    q = np.percentile(v, [10, 50, 90])
    stat = [float(q[0]), float(q[1]), float(q[2]), float(q[2] - q[0]), float(np.std(v))]
    segments = np.split(np.arange(len(v)), np.where(np.diff(t) > max_gap_s)[0] + 1)
    derivs = []
    changes = 0
    duration = 0.0
    for seg in segments:
        if len(seg) < 2:
            continue
        vals = savgol_smooth(v[seg])
        dt = np.diff(t[seg])
        valid = dt > 1e-4
        if not valid.any():
            continue
        d = np.diff(vals)[valid] / dt[valid]
        derivs.extend(d)
        duration += float(dt[valid].sum())
        strong = np.sign(d[np.abs(d) > 0.025])
        changes += int(np.sum(strong[1:] != strong[:-1]))
    if not derivs or duration <= 0:
        return stat + [np.nan] * 5
    d_arr = np.asarray(derivs, dtype=np.float64)
    motion = [
        float(np.percentile(np.abs(d_arr), 90)),
        float(np.mean(np.abs(d_arr))),
        float(np.std(d_arr)),
        float((q[2] - q[0]) / duration),
        float(changes / duration),
    ]
    return stat + motion


def _cycle_stats(t: np.ndarray, v: np.ndarray, max_gap_s: float = 0.8) -> list[float]:
    ok = np.isfinite(v) & np.isfinite(t)
    tt, vv = t[ok], v[ok]
    periods, amps, asyms = [], [], []
    duration = 0.0
    for ids in np.split(np.arange(len(vv)), np.flatnonzero(np.diff(tt) > max_gap_s) + 1):
        if len(ids) < 8:
            continue
        u, y = tt[ids], savgol_smooth(vv[ids])
        dt = float(np.median(np.diff(u)))
        if dt <= 0 or u[-1] - u[0] < 0.8:
            continue
        duration += float(u[-1] - u[0])
        amp = float(np.percentile(y, 90) - np.percentile(y, 10))
        if amp < 0.03:
            continue
        troughs, _ = find_peaks(-y, prominence=max(0.02, 0.16 * amp), distance=max(1, round(0.45 / dt)))
        for a, b in zip(troughs[:-1], troughs[1:]):
            period = float(u[b] - u[a])
            if not 0.5 <= period <= 10.0:
                continue
            peak = a + int(np.argmax(y[a : b + 1]))
            excursion = float(y[peak] - 0.5 * (y[a] + y[b]))
            if excursion < max(0.02, 0.12 * amp):
                continue
            periods.append(period)
            amps.append(excursion)
            asyms.append(float((u[peak] - u[a]) / period))

    def _med(arr):
        return float(np.median(arr)) if arr else np.nan

    def _iqr(arr):
        return float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) >= 3 else np.nan

    return [
        _med(periods), _iqr(periods),
        _med(amps), _iqr(amps),
        _med(asyms), _iqr(asyms),
        float(len(periods) / duration) if duration > 0 else np.nan,
    ]


CANON_3D_SIGNALS = [
    "c3d_knee_ang", "c3d_hip_ang", "c3d_min_elbow", "c3d_avg_elbow",
    "c3d_elbow_asym", "c3d_knee_asym", "c3d_body_straight",
    "c2d_shldr_width_norm", "c2d_hip_width_norm", "c3d_knee_width_ratio",
    "c3d_ankle_width_ratio", "c3d_valgus_ratio", "c3d_elbow_flare",
    "c3d_elbow_fwd", "c3d_wrist_height", "c3d_torso_tilt",
    "c3d_hip_elevation", "c3d_head_fwd", "c3d_lknee_toe_fwd", "c3d_rknee_toe_fwd",
]
CANON_3D_STATS = ("q10", "q50", "q90", "iqr", "std", "lo_phase", "hi_phase", "phase_diff", "vel_mean", "vel_p90")


def compute_canonical_3d_features(
    landmarks_2d: np.ndarray | None,
    world_3d: np.ndarray | None,
    exercise: str,
) -> tuple[np.ndarray, list[str]]:
    """Compute torso-canonicalized 3D metric features + bottom-vs-top phase contrast."""
    names = [f"{sig}_{st}" for sig in CANON_3D_SIGNALS for st in CANON_3D_STATS]
    if landmarks_2d is None or world_3d is None or len(world_3d) < 4:
        return np.full(len(names), np.nan, dtype=np.float32), names

    rows = []
    n_frames = min(len(landmarks_2d), len(world_3d))
    for i in range(n_frames):
        p = np.asarray(world_3d[i], dtype=np.float64)
        l2 = np.asarray(landmarks_2d[i], dtype=np.float64)
        if not (np.isfinite(p).all() and np.isfinite(l2[:, :2]).all()):
            continue
        mhip = 0.5 * (p[23] + p[24])
        msh = 0.5 * (p[11] + p[12])
        u_up = msh - mhip
        ln = float(np.linalg.norm(u_up)) + 1e-8
        u_up = u_up / ln
        lat = 0.5 * ((p[23] - p[24]) + (p[11] - p[12]))
        lat = lat - float(np.dot(lat, u_up)) * u_up
        u_lat = lat / (float(np.linalg.norm(lat)) + 1e-8)
        u_fwd = np.cross(u_lat, u_up)
        u_fwd = u_fwd / (float(np.linalg.norm(u_fwd)) + 1e-8)
        c = ((p - mhip) @ np.stack([u_lat, u_up, u_fwd], axis=1)) / ln

        def _ang3(a: int, b: int, d: int) -> float:
            u, v = p[a] - p[b], p[d] - p[b]
            denom = float(np.linalg.norm(u) * np.linalg.norm(v)) + 1e-8
            return float(np.arccos(np.clip(np.dot(u, v) / denom, -1.0, 1.0)) / np.pi)

        lk, rk = _ang3(23, 25, 27), _ang3(24, 26, 28)
        lh, rh = _ang3(11, 23, 25), _ang3(12, 24, 26)
        le, re = _ang3(11, 13, 15), _ang3(12, 14, 16)
        sh_hip = msh - mhip
        ank_hip = 0.5 * (p[27] + p[28]) - mhip
        body_str = float(
            np.arccos(np.clip(np.dot(sh_hip, ank_hip) / (np.linalg.norm(sh_hip) * np.linalg.norm(ank_hip) + 1e-8), -1.0, 1.0)) / np.pi
        )
        t2d = float(np.linalg.norm(l2[11, :2] - l2[23, :2])) + 1e-4
        sh_w2d = float(abs(l2[11, 0] - l2[12, 0]) / t2d)
        hp_w2d = float(abs(l2[23, 0] - l2[24, 0]) / t2d)
        knee_x = float(abs(c[25, 0] - c[26, 0]) / (abs(c[23, 0] - c[24, 0]) + 1e-4))
        ank_x = float(abs(c[27, 0] - c[28, 0]) / (abs(c[23, 0] - c[24, 0]) + 1e-4))
        el_flare = float(0.5 * ((abs(c[13, 0]) - abs(c[11, 0])) + (abs(c[14, 0]) - abs(c[12, 0]))))
        el_fwd = float(0.5 * (abs(c[13, 2]) + abs(c[14, 2])))
        wr_h = float(0.5 * (c[15, 1] + c[16, 1]))
        torso_tilt = float(np.arccos(np.clip(abs(u_up[1]), 0.0, 1.0)) / np.pi)
        hip_y = float(mhip[1] - 0.5 * (p[27, 1] + p[28, 1]))
        rows.append([
            0.5 * (lk + rk), 0.5 * (lh + rh), min(le, re), 0.5 * (le + re),
            abs(le - re), abs(lk - rk), body_str, sh_w2d, hp_w2d, knee_x, ank_x,
            knee_x / (ank_x + 1e-4), el_flare, el_fwd, wr_h, torso_tilt, hip_y,
            float(c[0, 2]), float(c[25, 2] - c[31, 2]), float(c[26, 2] - c[32, 2]),
        ])

    if len(rows) < 4:
        return np.full(len(names), np.nan, dtype=np.float32), names

    arr = np.asarray(rows, dtype=np.float64)
    drv_col = 0 if exercise == "bodyweight-squat" else (3 if exercise == "push-up" else 2)
    drv = arr[:, drv_col]
    lo_mask = drv <= np.percentile(drv, 25)
    hi_mask = drv >= np.percentile(drv, 75)

    out: list[float] = []
    for k in range(arr.shape[1]):
        col = arr[:, k]
        q10, q50, q90 = np.percentile(col, [10, 50, 90])
        lo_m = float(col[lo_mask].mean()) if lo_mask.any() else float(q50)
        hi_m = float(col[hi_mask].mean()) if hi_mask.any() else float(q50)
        d = np.diff(col)
        out.extend([
            float(q10), float(q50), float(q90), float(q90 - q10), float(np.std(col)),
            lo_m, hi_m, hi_m - lo_m,
            float(np.mean(np.abs(d))) if len(d) else 0.0,
            float(np.percentile(np.abs(d), 90)) if len(d) else 0.0,
        ])
    return np.asarray(out, dtype=np.float32), names


def build_tabular_features(
    t: np.ndarray,
    ex_signals: np.ndarray,
    universal_seq: np.ndarray,
    exercise: str,
    landmarks_2d: np.ndarray | None = None,
    world_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build combined tabular feature vector (motion + phase + ERP + universal)."""
    feats: list[float] = []
    names: list[str] = []
    sig_names = EXERCISE_SIGNALS[exercise]
    # 1. Motion summary & dynamics per exercise signal
    for j, name in enumerate(sig_names):
        feats.extend(_signal_summary_and_motion(t, ex_signals[:, j]))
        names.extend([
            f"{name}_{s}"
            for s in ("q10", "q50", "q90", "iqr_range", "std", "vel_p90", "vel_mean", "vel_std", "range_rate", "dir_changes")
        ])

    # 2. Phase-conditioned features (flexed / mid / extended)
    primary_idx = 2 if exercise == "biceps-curl" else 0
    primary = ex_signals[:, primary_idx]
    clean = primary[np.isfinite(primary)]
    if len(clean) >= 6 and np.ptp(clean) > 0.015:
        low, high = np.percentile(clean, [25, 75])
        masks = [
            np.isfinite(primary) & (primary <= low),
            np.isfinite(primary) & (primary > low) & (primary < high),
            np.isfinite(primary) & (primary >= high),
        ]
    else:
        masks = [np.zeros(len(ex_signals), dtype=bool) for _ in range(3)]

    def _rmed(arr):
        a = arr[np.isfinite(arr)]
        return float(np.median(a)) if len(a) >= 2 else np.nan

    def _riqr(arr):
        a = arr[np.isfinite(arr)]
        return float(np.percentile(a, 75) - np.percentile(a, 25)) if len(a) >= 3 else np.nan

    for j, name in enumerate(sig_names):
        v = ex_signals[:, j]
        a, b, c = [_rmed(v[m]) for m in masks]
        ok = np.isfinite(primary) & np.isfinite(v)
        corr = (
            float(np.corrcoef(primary[ok], v[ok])[0, 1])
            if ok.sum() >= 6 and np.std(primary[ok]) > 1e-6 and np.std(v[ok]) > 1e-6
            else np.nan
        )
        feats.extend([a, b, c, c - a if np.isfinite(a) and np.isfinite(c) else np.nan, _riqr(v[masks[0]]), _riqr(v[masks[2]]), corr])
        names.extend([f"{name}_{s}" for s in ("flexed", "middle", "extended", "phase_delta", "flexed_iqr", "extended_iqr", "angle_corr")])

    # 3. Cycle stats
    cyc_channels = [0] if exercise != "biceps-curl" else [2, 0, 1]
    for j in cyc_channels:
        feats.extend(_cycle_stats(t, ex_signals[:, j]))
        names.extend([f"{sig_names[j]}_{s}" for s in ("cycle_period", "period_iqr", "cycle_amp", "amp_iqr", "phase_bal", "bal_iqr", "cycle_rate")])

    # 4. Extended Relative Phase (ERP) statistics from key joint couplings
    if exercise == "bodyweight-squat":
        pairs = [(1, 0, "hip_knee"), (0, 2, "knee_ankle"), (3, 0, "torso_knee")]
    elif exercise == "push-up":
        pairs = [(2, 0, "shldr_elbow"), (1, 0, "hipline_elbow"), (3, 0, "offset_elbow")]
    else:
        pairs = [(0, 5, "lelbow_luarm"), (1, 6, "relbow_ruarm"), (0, 1, "lr_elbow")]

    for idx_a, idx_b, tag in pairs:
        da, dd = compute_erp_pair(ex_signals[:, idx_a], ex_signals[:, idx_b], t)
        for kind, arr in (("erp_angle", da), ("erp_dist", dd)):
            feats.extend([
                float(np.mean(arr)),
                float(np.std(arr)),
                float(np.percentile(np.abs(arr), 90)),
                float(np.mean(np.abs(arr))),
            ])
            names.extend([f"{tag}_{kind}_{s}" for s in ("mean", "std", "abs_p90", "abs_mean")])

    # 5. Universal ERP & global posture summary (6 channels * 2 stats = 12)
    for k in range(12, 18):
        ch = universal_seq[:, k]
        feats.extend([float(np.mean(ch)), float(np.std(ch))])
        names.extend([f"{UNIVERSAL_CHANNEL_NAMES[k]}_mean", f"{UNIVERSAL_CHANNEL_NAMES[k]}_std"])

    # 6. Torso-Canonicalized 3D Metric & Phase-Contrast Biomechanics (200 features)
    c3d_vals, c3d_names = compute_canonical_3d_features(landmarks_2d, world_3d, exercise)
    feats.extend(c3d_vals.tolist())
    names.extend(c3d_names)

    out = np.asarray(feats, dtype=np.float32)
    out[~np.isfinite(out)] = np.nan
    return out, names


def count_repetitions(t: np.ndarray, angle_norm: np.ndarray, exercise: str) -> dict:
    """Automatic repetition counter using Hampel+Savitzky-Golay filtered angle cycles."""
    ok = np.isfinite(t) & np.isfinite(angle_norm)
    if ok.sum() < 6:
        return {"rep_count": 0, "avg_rep_duration_s": 0.0, "rom_deg": 0.0, "rep_timestamps": [], "angle_series": []}

    tt = np.asarray(t[ok], dtype=np.float64)
    yy = savgol_smooth(np.asarray(angle_norm[ok], dtype=np.float64)) * 180.0
    dt = max(float(np.median(np.diff(tt))), 0.03) if len(tt) > 1 else 0.1
    rom = float(np.percentile(yy, 95) - np.percentile(yy, 5))
    prominence = max(12.0, 0.25 * rom)
    min_dist = max(2, int(round(0.45 / dt)))

    # A repetition is a flexion valley (squat bottom, pushup bottom, curl peak flexion)
    valleys, _ = find_peaks(-yy, prominence=prominence, distance=min_dist)
    # Fallback: if starting flexed or single half-cycle, check peaks too
    peaks, _ = find_peaks(yy, prominence=prominence, distance=min_dist)

    rep_times = [round(float(tt[idx]), 2) for idx in valleys]
    rep_count = len(valleys)
    if rep_count == 0 and rom >= 25.0 and len(peaks) >= 1:
        rep_count = len(peaks)
        rep_times = [round(float(tt[idx]), 2) for idx in peaks]

    avg_dur = float(np.mean(np.diff(rep_times))) if len(rep_times) >= 2 else (round(float(tt[-1] - tt[0]), 2) if rep_count == 1 else 0.0)
    series = [{"t": round(float(ti), 2), "angle": round(float(yi), 1)} for ti, yi in zip(tt, yy)]
    return {
        "rep_count": int(rep_count),
        "avg_rep_duration_s": round(avg_dur, 2),
        "rom_deg": round(rom, 1),
        "rep_timestamps": rep_times,
        "angle_series": series,
        "valley_indices": valleys.tolist(),
        "peak_indices": peaks.tolist(),
        "smooth_t": tt,
        "smooth_deg": yy,
    }


def compute_conference_analytics(
    ex_t: np.ndarray,
    ex_arr: np.ndarray,
    da: np.ndarray,
    dd: np.ndarray,
    rep_info: dict,
    exercise: str,
    form_prob_good: float,
) -> dict:
    """Compute publication-grade biomechanical analytics: MQS, phase portrait, per-rep telemetry, asymmetry, jerk smoothness, fatigue drift."""
    tt = np.asarray(rep_info.get("smooth_t", ex_t), dtype=np.float64)
    yy = np.asarray(rep_info.get("smooth_deg", []), dtype=np.float64)
    if len(tt) < 6 or len(yy) != len(tt):
        return {
            "quality_score": round(float(form_prob_good * 100.0), 1),
            "risk_level": "Low Risk" if form_prob_good >= 0.65 else "Moderate Risk",
            "biomech_subscores": {"rom_completion": 0.0, "erp_coordination": 0.0, "symmetry_index": 100.0, "smoothness_index": 0.0},
            "asymmetry_pct": 0.0,
            "smoothness_score": 0.0,
            "fatigue_drift_deg": 0.0,
            "phase_portrait": [],
            "rep_breakdown": [],
        }

    # 1. Normalized Phase Portrait (Eqs. 8-9: theta_norm vs omega_norm in [-1, 1])
    t_safe = tt.copy()
    if np.any(np.diff(t_safe) <= 1e-6):
        t_safe = np.arange(len(tt), dtype=np.float64) * 0.1
    vel = np.gradient(yy, t_safe)
    acc = np.gradient(vel, t_safe)
    jerk = np.gradient(acc, t_safe)
    theta_n, omega_n = _normalize_phase_plane(yy, vel)
    phase_portrait = [
        {"t": round(float(ti), 2), "theta_norm": round(float(th), 3), "omega_norm": round(float(om), 3)}
        for ti, th, om in zip(tt, theta_n, omega_n)
    ]

    # 2. Subscore A: ROM Completion Index
    target_rom = {"bodyweight-squat": 85.0, "push-up": 70.0, "biceps-curl": 90.0}.get(exercise, 80.0)
    rom_score = float(np.clip(rep_info["rom_deg"] / target_rom, 0.0, 1.0) * 100.0)

    # 3. Subscore B: Extended Relative Phase Synchronization Score
    mean_abs_da = float(np.mean(np.abs(da))) if len(da) else 0.5
    std_dd = float(np.std(dd)) if len(dd) else 0.5
    erp_score = float(np.clip(1.0 - 0.55 * mean_abs_da - 0.15 * min(std_dd, 1.5), 0.0, 1.0) * 100.0)

    # 4. Subscore C: Bilateral Symmetry Index (%)
    if exercise == "biceps-curl" and ex_arr.shape[1] >= 5:
        asym_deg = float(np.nanmedian(ex_arr[:, 4]) * 180.0) if np.isfinite(ex_arr[:, 4]).any() else 5.0
    elif ex_arr.shape[1] >= 10:
        asym_deg = float(np.nanmedian(ex_arr[:, 9]) * 180.0) if np.isfinite(ex_arr[:, 9]).any() else 5.0
    else:
        asym_deg = 5.0
    asym_pct = round(float(np.clip((asym_deg / max(rep_info["rom_deg"], 20.0)) * 100.0, 0.0, 100.0)), 1)
    sym_score = round(float(max(0.0, 100.0 - asym_pct)), 1)

    # 5. Subscore D: Dimensionless Jerk Smoothness Index (normalized by per-rep duration)
    dur_tot = max(float(t_safe[-1] - t_safe[0]), 0.5)
    rep_dur_ref = float(rep_info.get("avg_rep_duration_s") or 0.0)
    if rep_dur_ref <= 0.2:
        rep_dur_ref = min(dur_tot, 2.5)
    ref_dur = float(np.clip(rep_dur_ref, 0.8, 3.0))
    v_peak = max(float(np.percentile(np.abs(vel), 95)), 1e-3)
    dim_jerk = float(np.sqrt(np.mean(jerk ** 2)) * (ref_dur ** 2) / v_peak)
    smooth_score = round(float(np.clip(100.0 - 11.0 * np.log1p(dim_jerk), 15.0, 100.0)), 1)

    # 6. Per-Repetition Segmentation Table + Fatigue Drift
    valleys = rep_info.get("valley_indices", [])
    peaks = rep_info.get("peak_indices", [])
    anchors = sorted(set([0] + valleys + [len(tt) - 1]))
    rep_breakdown = []
    if len(valleys) >= 1:
        for r_i, v_idx in enumerate(valleys, start=1):
            # Find surrounding peaks or midpoint boundaries
            left_cands = [p for p in peaks if p < v_idx]
            right_cands = [p for p in peaks if p > v_idx]
            s_idx = left_cands[-1] if left_cands else (valleys[r_i - 2] if r_i >= 2 else 0)
            e_idx = right_cands[0] if right_cands else (valleys[r_i] if r_i < len(valleys) else len(tt) - 1)
            if e_idx <= s_idx + 2:
                continue
            r_t0, r_tp, r_t1 = float(tt[s_idx]), float(tt[v_idx]), float(tt[e_idx])
            ecc_s = max(0.05, round(r_tp - r_t0, 2))
            conc_s = max(0.05, round(r_t1 - r_tp, 2))
            dur_r = round(r_t1 - r_t0, 2)
            seg_y = yy[s_idx:e_idx + 1]
            rep_rom = round(float(np.max(seg_y) - np.min(seg_y)), 1)
            min_ang = round(float(yy[v_idx]), 1)
            da_seg = da[s_idx:e_idx + 1] if len(da) == len(tt) else da
            rep_erp = round(float(np.clip(1.0 - 0.5 * np.mean(np.abs(da_seg)), 0.0, 1.0) * 100.0), 1)
            rep_rom_pct = min(1.0, rep_rom / target_rom)
            rep_q = round(100.0 * (0.45 * rep_rom_pct + 0.35 * (rep_erp / 100.0) + 0.20 * min(1.0, dur_r / 1.2)), 1)
            status = "Optimal"
            if rep_rom < 0.65 * target_rom:
                status = "Shallow ROM"
            elif dur_r < 0.8:
                status = "Rushed"
            elif rep_erp < 60.0:
                status = "Phase Drift"
            rep_breakdown.append({
                "rep_index": r_i,
                "start_s": round(r_t0, 2),
                "peak_s": round(r_tp, 2),
                "end_s": round(r_t1, 2),
                "duration_s": dur_r,
                "eccentric_s": ecc_s,
                "concentric_s": conc_s,
                "tempo_ratio": round(ecc_s / conc_s, 2),
                "rom_deg": rep_rom,
                "peak_flexion_deg": min_ang,
                "erp_sync": rep_erp,
                "rep_quality": rep_q,
                "status": status,
            })

    fatigue_drift = 0.0
    if len(rep_breakdown) >= 4:
        mid = len(rep_breakdown) // 2
        first_rom = float(np.mean([r["rom_deg"] for r in rep_breakdown[:mid]]))
        second_rom = float(np.mean([r["rom_deg"] for r in rep_breakdown[mid:]]))
        fatigue_drift = round(second_rom - first_rom, 1)

    mqs = round(float(
        0.35 * (form_prob_good * 100.0)
        + 0.25 * rom_score
        + 0.20 * erp_score
        + 0.10 * sym_score
        + 0.10 * smooth_score
    ), 1)
    risk_level = "Low Risk" if mqs >= 75.0 else ("Moderate Risk" if mqs >= 55.0 else "High Risk")

    return {
        "quality_score": mqs,
        "risk_level": risk_level,
        "biomech_subscores": {
            "rom_completion": round(rom_score, 1),
            "erp_coordination": round(erp_score, 1),
            "symmetry_index": sym_score,
            "smoothness_index": smooth_score,
        },
        "asymmetry_pct": asym_pct,
        "smoothness_score": smooth_score,
        "fatigue_drift_deg": fatigue_drift,
        "phase_portrait": phase_portrait,
        "rep_breakdown": rep_breakdown,
    }
