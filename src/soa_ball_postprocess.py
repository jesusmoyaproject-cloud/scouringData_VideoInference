"""
src/soa_ball_postprocess.py — Réplica exacta del postprocesamiento de balón de proyectoSOA
(`ball/postprocess.py`):
  1. Deduplicación espacial por cuadro (nms_dist_px).
  2. Construcción de tracklets con KalmanBall2D ([cx, cy, vx, vy] en píxeles) sobre high_conf.
  3. Selección de cadena global óptima por Programación Dinámica (filtrando falsos positivos estáticos).
  4. Rescate de detecciones low_conf en huecos internos + eliminación de desvíos de ida y vuelta.
  5. Interpolación PCHIP (cx, cy, width, height) + extrapolación amortiguada de cola.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass
class SOABallDetection:
    frame: int
    class_id: int
    confidence: float
    cx: float
    cy: float
    width: float
    height: float
    source: str = "observed"

    @property
    def xyxy(self) -> Tuple[float, float, float, float]:
        hw = self.width / 2.0
        hh = self.height / 2.0
        return (self.cx - hw, self.cy - hh, self.cx + hw, self.cy + hh)


class KalmanBall2D:
    """Filtro de Kalman 2D con estado [cx, cy, vx, vy] para gating en píxeles."""

    def __init__(self, cx: float, cy: float) -> None:
        self.x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 100.0, 100.0])
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.R = np.diag([16.0, 16.0])

    def predict(self, dt: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        F = np.array(
            [
                [1.0, 0.0, float(dt), 0.0],
                [0.0, 1.0, 0.0, float(dt)],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        Q = np.diag([4.0 * dt, 4.0 * dt, 12.0 * dt, 12.0 * dt])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x.copy(), self.P.copy()

    def mahalanobis_sq(self, cx: float, cy: float) -> float:
        z = np.array([cx, cy], dtype=np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        return float(y.T @ np.linalg.inv(S) @ y)

    def update(self, cx: float, cy: float) -> None:
        z = np.array([cx, cy], dtype=np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.P = (np.eye(4, dtype=np.float64) - K @ self.H) @ self.P


def _dedup_raw_detections(
    raw_by_frame: Dict[int, List[Dict[str, Any]]],
    ball_class_id: int,
    nms_dist_px: float,
) -> Tuple[Dict[int, List[SOABallDetection]], int]:
    deduped: Dict[int, List[SOABallDetection]] = {}
    removed_dups = 0

    for frame, dets in raw_by_frame.items():
        parsed: List[SOABallDetection] = []
        for d in dets:
            cls_id = int(d.get("class_id", ball_class_id))
            if cls_id != ball_class_id:
                continue
            x1, y1, x2, y2 = [float(v) for v in d["bbox"]]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)
            parsed.append(
                SOABallDetection(
                    frame=int(frame),
                    class_id=cls_id,
                    confidence=float(d.get("conf", 0.0)),
                    cx=cx,
                    cy=cy,
                    width=w,
                    height=h,
                )
            )

        kept: List[SOABallDetection] = []
        for cand in sorted(parsed, key=lambda x: x.confidence, reverse=True):
            if any(np.hypot(cand.cx - k.cx, cand.cy - k.cy) < nms_dist_px for k in kept):
                removed_dups += 1
                continue
            kept.append(cand)
        if kept:
            deduped[int(frame)] = kept

    return deduped, removed_dups


def _build_tracklets(
    by_frame: Dict[int, List[SOABallDetection]],
    pp: Dict[str, Any],
) -> List[List[SOABallDetection]]:
    high_conf = float(pp.get("high_conf", 0.45))
    max_link_gap = int(pp.get("max_link_gap", 4))
    base_gate = float(pp.get("base_gate_px", 25.0))
    max_speed = float(pp.get("max_speed_px", 25.0))

    active: List[Tuple[List[SOABallDetection], KalmanBall2D]] = []
    finished: List[List[SOABallDetection]] = []

    for frame in sorted(by_frame.keys()):
        still_active = []
        for dets, kf in active:
            if frame - dets[-1].frame > max_link_gap:
                finished.append(dets)
            else:
                still_active.append((dets, kf))
        active = still_active

        high_dets = [d for d in by_frame[frame] if d.confidence >= high_conf]
        used = set()

        for dets, kf in active:
            dt = frame - dets[-1].frame
            probe = KalmanBall2D(kf.x[0], kf.x[1])
            probe.x = kf.x.copy()
            probe.P = kf.P.copy()
            pred_x, _ = probe.predict(dt=dt)

            best_i, best_dist = None, float("inf")
            max_euclid = base_gate + max_speed * dt
            for i, d in enumerate(high_dets):
                if i in used:
                    continue
                euclid = float(np.hypot(d.cx - pred_x[0], d.cy - pred_x[1]))
                if euclid <= max_euclid and probe.mahalanobis_sq(d.cx, d.cy) <= 25.0 and euclid < best_dist:
                    best_dist = euclid
                    best_i = i

            if best_i is not None:
                chosen = high_dets[best_i]
                used.add(best_i)
                kf.predict(dt=dt)
                kf.update(chosen.cx, chosen.cy)
                dets.append(chosen)

        for i, d in enumerate(high_dets):
            if i not in used:
                active.append(([d], KalmanBall2D(d.cx, d.cy)))

    finished.extend(dets for dets, _ in active)
    return finished


def _is_static(track: List[SOABallDetection], min_frames: int, max_disp: float) -> bool:
    if len(track) < min_frames:
        return False
    xs = [d.cx for d in track]
    ys = [d.cy for d in track]
    return float(np.hypot(max(xs) - min(xs), max(ys) - min(ys))) < max_disp


def _select_global_chain(
    tracklets: List[List[SOABallDetection]],
    pp: Dict[str, Any],
) -> List[List[SOABallDetection]]:
    s_min = int(pp.get("static_min_frames", 15))
    s_disp = float(pp.get("static_max_disp_px", 12.0))
    max_gap = int(pp.get("max_interp_gap", 75))
    base_gate = float(pp.get("base_gate_px", 25.0))
    max_speed = float(pp.get("max_speed_px", 25.0))

    valid = [t for t in tracklets if len(t) >= 2 and not _is_static(t, s_min, s_disp)]
    if not valid:
        valid = [t for t in tracklets if not _is_static(t, s_min, s_disp)]
    if not valid:
        return []

    valid.sort(key=lambda t: (t[0].frame, -len(t)))
    n = len(valid)
    score = lambda t: sum(d.confidence for d in t) + 0.5 * len(t)
    dp = [score(t) for t in valid]
    parent = [-1] * n

    for i in range(n):
        t_curr = valid[i]
        for j in range(i):
            t_prev = valid[j]
            gap = t_curr[0].frame - t_prev[-1].frame
            if gap <= 0:
                continue
            if gap <= max_gap:
                dist = float(np.hypot(t_curr[0].cx - t_prev[-1].cx, t_curr[0].cy - t_prev[-1].cy))
                if dist > base_gate + max_speed * gap:
                    continue
                penalty = 0.15 * dist
            else:
                penalty = 15.0

            cand = dp[j] + score(t_curr) - penalty
            if cand > dp[i]:
                dp[i] = cand
                parent[i] = j

    idx = int(np.argmax(dp))
    chain: List[List[SOABallDetection]] = []
    while idx != -1:
        chain.append(valid[idx])
        idx = parent[idx]
    chain.reverse()
    return chain


def _rescue_and_clean(
    chain: List[List[SOABallDetection]],
    by_frame: Dict[int, List[SOABallDetection]],
    pp: Dict[str, Any],
) -> Tuple[Dict[int, SOABallDetection], int]:
    low_conf = float(pp.get("low_conf", 0.20))
    max_gap = int(pp.get("max_interp_gap", 75))
    base_gate = float(pp.get("base_gate_px", 25.0))

    selected = {d.frame: d for t in chain for d in t}
    if not selected:
        return selected, 0

    frames_obs = sorted(selected.keys())
    for idx in range(len(frames_obs) - 1):
        f1, f2 = frames_obs[idx], frames_obs[idx + 1]
        gap = f2 - f1
        if gap <= 1 or gap > max_gap:
            continue
        d1, d2 = selected[f1], selected[f2]
        gate = base_gate + 2.0 * min(gap, 15)
        for f in range(f1 + 1, f2):
            if f not in by_frame:
                continue
            alpha = (f - f1) / gap
            ex, ey = d1.cx + alpha * (d2.cx - d1.cx), d1.cy + alpha * (d2.cy - d1.cy)
            best_c, best_d = None, gate
            for c in by_frame[f]:
                if c.confidence < low_conf:
                    continue
                dist = float(np.hypot(c.cx - ex, c.cy - ey))
                if dist < best_d:
                    best_d, best_c = dist, c
            if best_c is not None:
                best_c.source = "rescued_low_conf"
                selected[f] = best_c

    # Eliminar desvíos de ida y vuelta
    removed = 0
    changed = True
    while changed:
        changed = False
        frames = sorted(selected.keys())
        for i in range(1, len(frames) - 1):
            f_prev, f_start = frames[i - 1], frames[i]
            d_prev, d_start = selected[f_prev], selected[f_start]
            if np.hypot(d_start.cx - d_prev.cx, d_start.cy - d_prev.cy) <= 50.0:
                continue
            for k in range(1, 13):
                if i + k >= len(frames):
                    break
                f_after = frames[i + k]
                if f_after - f_prev > max_gap:
                    break
                d_after, d_end = selected[f_after], selected[frames[i + k - 1]]
                jump_back = np.hypot(d_after.cx - d_end.cx, d_after.cy - d_end.cy)
                base_span = np.hypot(d_after.cx - d_prev.cx, d_after.cy - d_prev.cy)
                if jump_back > 50.0 and base_span < 50.0 + 2.5 * (f_after - f_prev):
                    for rm in range(i, i + k):
                        selected.pop(frames[rm], None)
                        removed += 1
                    changed = True
                    break
            if changed:
                break

    return selected, removed


def _interpolate_pchip(
    selected: Dict[int, SOABallDetection],
    max_frame_idx: int,
    ball_class_id: int,
    pp: Dict[str, Any],
) -> Dict[int, SOABallDetection]:
    if not selected:
        return {}
    max_gap = int(pp.get("max_interp_gap", 75))
    max_tail = int(pp.get("max_tail_extrap", 5))

    obs_f = np.array(sorted(selected.keys()), dtype=np.float64)
    obs_x = np.array([selected[int(f)].cx for f in obs_f], dtype=np.float64)
    obs_y = np.array([selected[int(f)].cy for f in obs_f], dtype=np.float64)
    obs_w = np.array([selected[int(f)].width for f in obs_f], dtype=np.float64)
    obs_h = np.array([selected[int(f)].height for f in obs_f], dtype=np.float64)

    result = dict(selected)
    if len(obs_f) >= 2:
        px, py = PchipInterpolator(obs_f, obs_x), PchipInterpolator(obs_f, obs_y)
        pw, ph = PchipInterpolator(obs_f, obs_w), PchipInterpolator(obs_f, obs_h)
        for i in range(len(obs_f) - 1):
            f1, f2 = int(obs_f[i]), int(obs_f[i + 1])
            if 1 < f2 - f1 <= max_gap:
                for f in range(f1 + 1, f2):
                    result[f] = SOABallDetection(
                        frame=f,
                        class_id=ball_class_id,
                        confidence=0.0,
                        cx=float(px(f)),
                        cy=float(py(f)),
                        width=float(max(4.0, pw(f))),
                        height=float(max(4.0, ph(f))),
                        source="interpolated",
                    )

        last_f = int(obs_f[-1])
        if max_tail > 0 and last_f < max_frame_idx:
            dt = max(1, last_f - int(obs_f[-2]))
            vx, vy = (obs_x[-1] - obs_x[-2]) / dt, (obs_y[-1] - obs_y[-2]) / dt
            cx, cy = float(obs_x[-1]), float(obs_y[-1])
            w, h = float(obs_w[-1]), float(obs_h[-1])
            for step in range(1, min(max_tail, max_frame_idx - last_f) + 1):
                vx *= 0.85
                vy *= 0.85
                cx += vx
                cy += vy
                f = last_f + step
                result[f] = SOABallDetection(f, ball_class_id, 0.0, cx, cy, w, h, "extrapolated")

    return result


def run_soa_ball_postprocess(
    raw_ball_by_frame: Dict[int, List[Dict[str, Any]]],
    total_frames: int,
    config: Optional[Dict[str, Any]] = None,
    csv_output: Optional[Path] = None,
) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[str, Any]]:
    """
    Ejecuta el postprocesamiento de balón de proyectoSOA en memoria y retorna:
      - balls_by_frame: {frame_idx: [ball_dict]} compatible con Tactical2DRenderer y ScoutingJsonExporter
      - stats: métricas de cobertura, duplicados eliminados, desvíos y fuentes
    """
    cfg_root = config or {}
    pp = cfg_root.get("ball_postprocess", {})
    det_cfg = cfg_root.get("detection", {})
    ball_class_id = int(pp.get("class_id", det_cfg.get("ball_class_id", 0)))

    by_frame, removed_dups = _dedup_raw_detections(
        raw_ball_by_frame,
        ball_class_id=ball_class_id,
        nms_dist_px=float(pp.get("nms_dist_px", 20.0)),
    )
    tracklets = _build_tracklets(by_frame, pp)
    chain = _select_global_chain(tracklets, pp)
    selected, detours_removed = _rescue_and_clean(chain, by_frame, pp)
    final_dets = _interpolate_pchip(
        selected,
        max_frame_idx=max(1, int(total_frames)),
        ball_class_id=ball_class_id,
        pp=pp,
    )

    if csv_output is not None:
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_output, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "source", "confidence", "x1", "y1", "x2", "y2", "cx", "cy", "width", "height"])
            for frame in sorted(final_dets.keys()):
                d = final_dets[frame]
                x1, y1, x2, y2 = d.xyxy
                writer.writerow([
                    d.frame,
                    d.source,
                    f"{d.confidence:.4f}",
                    f"{x1:.2f}",
                    f"{y1:.2f}",
                    f"{x2:.2f}",
                    f"{y2:.2f}",
                    f"{d.cx:.2f}",
                    f"{d.cy:.2f}",
                    f"{d.width:.2f}",
                    f"{d.height:.2f}",
                ])

    counts = {"observed": 0, "rescued_low_conf": 0, "interpolated": 0, "extrapolated": 0}
    balls_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for frame in sorted(final_dets.keys()):
        d = final_dets[frame]
        counts[d.source] = counts.get(d.source, 0) + 1
        x1, y1, x2, y2 = d.xyxy
        is_interp = d.source in ("interpolated", "extrapolated")
        balls_by_frame[frame] = [
            {
                "id": 1,
                "class_id": d.class_id,
                "role": "Ball",
                "conf": float(d.confidence),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "center_px": (float(d.cx), float(d.cy)),
                "pitch_m": None,
                "source": d.source,
                "is_interpolated": is_interp,
                "state": "INTERPOLATED" if is_interp else "LOCKED",
            }
        ]

    stats = {
        "total_frames": int(total_frames),
        "detected_frames": counts["observed"] + counts["rescued_low_conf"],
        "interpolated_frames": counts["interpolated"] + counts["extrapolated"],
        "active_ball_frames": len(final_dets),
        "coverage_pct": round((len(final_dets) / total_frames) * 100, 2) if total_frames else 0.0,
        "removed_dups": removed_dups,
        "spikes_removed": detours_removed,
        "detours_removed": detours_removed,
        "sources": counts,
    }
    return balls_by_frame, stats


def _detect_aerial_arcs(
    balls_by_frame: Dict[int, List[Dict[str, Any]]],
    min_rise_px: float = 45.0,
    min_vert_speed: float = 0.45,
    min_dur: int = 20,
    max_dur: int = 500,
) -> List[Tuple[int, int]]:
    """
    Detecta parábolas aéreas en (cx, cy) de cámara (réplica exacta de proyectoSOA/combined/pipeline.py)
    para proyectar el balón en línea recta al suelo 2D.
    """
    frames = sorted(f for f, bl in balls_by_frame.items() if bl)
    if len(frames) < min_dur:
        return []

    f_arr = np.array(frames, dtype=np.float64)
    cy_arr = np.array([float(balls_by_frame[f][0]["center_px"][1]) for f in frames], dtype=np.float64)

    all_f = np.arange(frames[0], frames[-1] + 1, dtype=np.float64)
    cy_full = np.interp(all_f, f_arr, cy_arr)
    kernel = np.ones(9, dtype=np.float64) / 9.0
    cy_smooth = np.convolve(np.pad(cy_full, 4, mode="edge"), kernel, mode="valid")

    n = len(all_f)
    win = 15
    arcs: List[Tuple[int, int]] = []
    i = win
    while i < n - win:
        if cy_smooth[i] <= np.min(cy_smooth[i - win : i + win + 1]):
            s = i - 1
            while s > 0 and (i - s) < max_dur // 2:
                if cy_smooth[s - 1] < cy_smooth[s] - 0.5 and (cy_smooth[s] - cy_smooth[i]) >= min_rise_px:
                    look = max(0, s - 12)
                    if np.max(cy_smooth[look:s]) <= cy_smooth[s] + 4.0:
                        break
                s -= 1

            e = i + 1
            while e < n - 1 and (e - i) < max_dur // 2:
                if cy_smooth[e + 1] < cy_smooth[e] - 0.5 and (cy_smooth[e] - cy_smooth[i]) >= min_rise_px:
                    look = min(n, e + 13)
                    if np.max(cy_smooth[e + 1 : look]) <= cy_smooth[e] + 4.0:
                        break
                e += 1

            f_start, f_apex, f_end = int(all_f[s]), int(all_f[i]), int(all_f[e])
            dur = f_end - f_start
            rise_up = float(cy_smooth[s] - cy_smooth[i])
            drop_down = float(cy_smooth[e] - cy_smooth[i])
            if (
                min_dur <= dur <= max_dur
                and rise_up >= min_rise_px
                and drop_down >= min_rise_px
                and (rise_up / max(1, f_apex - f_start)) >= min_vert_speed
                and (drop_down / max(1, f_end - f_apex)) >= min_vert_speed
            ):
                near_s = min(frames, key=lambda fr: abs(fr - f_start))
                near_e = min(frames, key=lambda fr: abs(fr - f_end))
                if near_e > near_s and (not arcs or near_s >= arcs[-1][1]):
                    arcs.append((near_s, near_e))
                    i = e + win
                    continue
        i += 1
    return arcs


def flatten_aerial_ball_for_2d(
    balls_by_frame: Dict[int, List[Dict[str, Any]]],
    h_by_frame: Dict[int, Optional[np.ndarray]],
) -> List[Tuple[int, int]]:
    """
    Proyecta in-place las parábolas aéreas del balón como una línea recta en el plano 2D
    (interpolación lineal entre pitch_m de inicio y fin del arco), manteniendo center_px intacto en cámara.
    """
    from src.homography import pixel_to_pitch

    arcs = _detect_aerial_arcs(balls_by_frame)
    for f_start, f_end in arcs:
        b0_list = balls_by_frame.get(f_start)
        b1_list = balls_by_frame.get(f_end)
        if not b0_list or not b1_list:
            continue
        b0, b1 = b0_list[0], b1_list[0]
        h0, h1 = h_by_frame.get(f_start), h_by_frame.get(f_end)
        p0_m = pixel_to_pitch(float(b0["center_px"][0]), float(b0["center_px"][1]), h0) if h0 is not None else b0.get("pitch_m")
        p1_m = pixel_to_pitch(float(b1["center_px"][0]), float(b1["center_px"][1]), h1) if h1 is not None else b1.get("pitch_m")
        if p0_m is None or p1_m is None:
            continue

        span = max(1, f_end - f_start)
        for f in range(f_start, f_end + 1):
            bl = balls_by_frame.get(f)
            if not bl:
                continue
            u = (f - f_start) / span
            xm = float(p0_m[0] + u * (p1_m[0] - p0_m[0]))
            ym = float(p0_m[1] + u * (p1_m[1] - p0_m[1]))
            bl[0]["pitch_m"] = (xm, ym)
            bl[0]["z_norm"] = 4.0 * u * (1.0 - u)
            bl[0]["source"] = "aerial_proj"
            bl[0]["is_aerial_proj"] = True

    return arcs
