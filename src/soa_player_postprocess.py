"""
src/soa_player_postprocess.py — Réplica exacta del postprocesamiento de jugadores de proyectoSOA
(`player/postprocess.py`):
  1. Deduplicación espacial por cuadro (nms_dist_px / nms_iou_thresh).
  2. Tracking multi-jugador estilo ByteTrack (KalmanPlayer2D + Hungarian linear_sum_assignment):
     - Etapa 1: detecciones de alta confianza (>= high_conf).
     - Etapa 2: rescate de detecciones de baja confianza (low_conf <= conf < high_conf).
  3. Filtrado de tracks cortos y estáticos + re-enlace (stitching) en píxeles.
  4. División de saltos físicamente imposibles + asignación de class_id dominante.
  5. Supresión de tracks duplicados solapados.
  6. Interpolación PCHIP por track_id.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment


@dataclass
class SOAPlayerDetection:
    frame: int
    class_id: int
    confidence: float
    cx: float
    cy: float
    width: float
    height: float
    track_id: int = -1
    source: str = "observed"
    lab_feature: Optional[List[float]] = None
    team_id: Optional[int] = None
    jersey_number: Optional[str] = None

    @property
    def xyxy(self) -> Tuple[float, float, float, float]:
        hw = self.width / 2.0
        hh = self.height / 2.0
        return (self.cx - hw, self.cy - hh, self.cx + hw, self.cy + hh)


class KalmanPlayer2D:
    """Filtro de Kalman 2D con estado [cx, cy, vx, vy] para gating y persistencia de IDs."""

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
        Q = np.diag([4.0 * dt, 4.0 * dt, 10.0 * dt, 10.0 * dt])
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


def _bbox_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _dedup_raw_players(
    raw_by_frame: Dict[int, List[Dict[str, Any]]],
    classes: Optional[List[int]],
    exclude_classes: Optional[List[int]],
    nms_dist_px: float,
    nms_iou_thresh: float,
) -> Tuple[Dict[int, List[SOAPlayerDetection]], int]:
    allowed_classes = set(int(c) for c in classes) if classes is not None else None
    excluded = set(int(c) for c in exclude_classes) if exclude_classes is not None else set()

    deduped: Dict[int, List[SOAPlayerDetection]] = {}
    removed_dups = 0

    for frame, dets in raw_by_frame.items():
        parsed: List[SOAPlayerDetection] = []
        for d in dets:
            cls_id = int(d.get("class_id", 2))
            if cls_id in excluded:
                continue
            if allowed_classes is not None and cls_id not in allowed_classes:
                continue
            x1, y1, x2, y2 = [float(v) for v in d["bbox"]]
            parsed.append(
                SOAPlayerDetection(
                    frame=int(frame),
                    class_id=cls_id,
                    confidence=float(d.get("conf", 0.0)),
                    cx=(x1 + x2) / 2.0,
                    cy=(y1 + y2) / 2.0,
                    width=max(1.0, x2 - x1),
                    height=max(1.0, y2 - y1),
                    lab_feature=d.get("lab_feature"),
                    team_id=d.get("team_id"),
                    jersey_number=d.get("jersey_number"),
                )
            )

        kept: List[SOAPlayerDetection] = []
        for cand in sorted(parsed, key=lambda x: x.confidence, reverse=True):
            is_dup = any(
                np.hypot(cand.cx - k.cx, cand.cy - k.cy) < nms_dist_px
                or _bbox_iou(cand.xyxy, k.xyxy) >= nms_iou_thresh
                for k in kept
            )
            if is_dup:
                removed_dups += 1
                continue
            kept.append(cand)
        if kept:
            deduped[int(frame)] = kept

    return deduped, removed_dups


def _match_tracks_to_dets(
    active_tracks: List[Tuple[int, List[SOAPlayerDetection], KalmanPlayer2D]],
    track_indices: List[int],
    dets: List[SOAPlayerDetection],
    frame: int,
    base_gate: float,
    max_speed: float,
    maha_thresh: float = 25.0,
) -> Tuple[List[Tuple[int, int]], Set[int], Set[int]]:
    if not track_indices or not dets:
        return [], set(), set()

    n_t = len(track_indices)
    n_d = len(dets)
    invalid_cost = 1e9
    cost = np.full((n_t, n_d), invalid_cost, dtype=np.float64)

    for r, t_idx in enumerate(track_indices):
        _, t_dets, kf = active_tracks[t_idx]
        last_det = t_dets[-1]
        dt = frame - last_det.frame
        if dt <= 0:
            continue

        probe = KalmanPlayer2D(kf.x[0], kf.x[1])
        probe.x = kf.x.copy()
        probe.P = kf.P.copy()
        pred_x, _ = probe.predict(dt=dt)

        max_euclid = base_gate + max_speed * dt
        pred_box = (
            pred_x[0] - last_det.width / 2.0,
            pred_x[1] - last_det.height / 2.0,
            pred_x[0] + last_det.width / 2.0,
            pred_x[1] + last_det.height / 2.0,
        )

        for c, d in enumerate(dets):
            euclid = float(np.hypot(d.cx - pred_x[0], d.cy - pred_x[1]))
            if euclid > max_euclid:
                continue
            if probe.mahalanobis_sq(d.cx, d.cy) > maha_thresh:
                continue
            iou = _bbox_iou(pred_box, d.xyxy)
            cost[r, c] = euclid - 25.0 * iou

    row_ind, col_ind = linear_sum_assignment(cost)
    matches: List[Tuple[int, int]] = []
    matched_tracks: Set[int] = set()
    matched_dets: Set[int] = set()

    for r, c in zip(row_ind, col_ind):
        if cost[r, c] >= invalid_cost * 0.5:
            continue
        t_idx = track_indices[r]
        matches.append((t_idx, c))
        matched_tracks.add(t_idx)
        matched_dets.add(c)

    return matches, matched_tracks, matched_dets


def _build_player_tracklets(
    by_frame: Dict[int, List[SOAPlayerDetection]],
    pp: Dict[str, Any],
) -> List[List[SOAPlayerDetection]]:
    high_conf = float(pp.get("high_conf", 0.45))
    low_conf = float(pp.get("low_conf", 0.20))
    max_link_gap = int(pp.get("max_link_gap", 6))
    base_gate = float(pp.get("base_gate_px", 25.0))
    max_speed = float(pp.get("max_speed_px", 8.0))

    active: List[Tuple[int, List[SOAPlayerDetection], KalmanPlayer2D]] = []
    finished: List[List[SOAPlayerDetection]] = []
    next_id = 1

    for frame in sorted(by_frame.keys()):
        still_active = []
        for tid, dets, kf in active:
            if frame - dets[-1].frame > max_link_gap:
                finished.append(dets)
            else:
                still_active.append((tid, dets, kf))
        active = still_active

        frame_dets = by_frame[frame]
        high_dets = [d for d in frame_dets if d.confidence >= high_conf]
        low_dets = [d for d in frame_dets if low_conf <= d.confidence < high_conf]

        all_t_indices = list(range(len(active)))
        matches_hi, matched_t_hi, matched_d_hi = _match_tracks_to_dets(
            active, all_t_indices, high_dets, frame, base_gate, max_speed
        )
        for t_idx, d_idx in matches_hi:
            tid, dets, kf = active[t_idx]
            dt = frame - dets[-1].frame
            chosen = high_dets[d_idx]
            chosen.track_id = tid
            chosen.source = "observed"
            kf.predict(dt=dt)
            kf.update(chosen.cx, chosen.cy)
            dets.append(chosen)

        unmatched_t = [i for i in all_t_indices if i not in matched_t_hi]
        matches_lo, _, _ = _match_tracks_to_dets(
            active, unmatched_t, low_dets, frame, base_gate, max_speed * 0.75
        )
        for t_idx, d_idx in matches_lo:
            tid, dets, kf = active[t_idx]
            dt = frame - dets[-1].frame
            chosen = low_dets[d_idx]
            chosen.track_id = tid
            chosen.source = "rescued_low_conf"
            kf.predict(dt=dt)
            kf.update(chosen.cx, chosen.cy)
            dets.append(chosen)

        for d_idx, d in enumerate(high_dets):
            if d_idx not in matched_d_hi:
                d.track_id = next_id
                d.source = "observed"
                active.append((next_id, [d], KalmanPlayer2D(d.cx, d.cy)))
                next_id += 1

    finished.extend(dets for _, dets, _ in active)
    return finished


def _is_static(track: List[SOAPlayerDetection], min_frames: int, max_disp: float) -> bool:
    if len(track) < min_frames:
        return False
    xs = [d.cx for d in track]
    ys = [d.cy for d in track]
    return float(np.hypot(max(xs) - min(xs), max(ys) - min(ys))) < max_disp


def _estimate_end_velocity(track: List[SOAPlayerDetection], window: int = 5) -> Tuple[float, float]:
    if len(track) < 2:
        return (0.0, 0.0)
    tail = track[-min(len(track), window) :]
    dt = tail[-1].frame - tail[0].frame
    if dt <= 0:
        return (0.0, 0.0)
    return ((tail[-1].cx - tail[0].cx) / dt, (tail[-1].cy - tail[0].cy) / dt)


def _filter_and_stitch_tracklets(
    tracklets: List[List[SOAPlayerDetection]],
    pp: Dict[str, Any],
) -> Tuple[List[List[SOAPlayerDetection]], int, int]:
    min_track_frames = int(pp.get("min_track_frames", 3))
    s_min = int(pp.get("static_min_frames", 45))
    s_disp = float(pp.get("static_max_disp_px", 8.0))
    max_stitch_gap = int(pp.get("max_stitch_gap", min(35, int(pp.get("max_interp_gap", 35)))))
    base_gate = float(pp.get("base_gate_px", 25.0))
    max_speed = float(pp.get("max_speed_px", 8.0))
    max_stitch_dist = float(pp.get("max_stitch_dist_px", 120.0))

    valid: List[List[SOAPlayerDetection]] = []
    removed_short = 0
    removed_static = 0

    for t in tracklets:
        if len(t) < min_track_frames:
            removed_short += 1
            continue
        if _is_static(t, s_min, s_disp):
            removed_static += 1
            continue
        valid.append(t)

    if not valid:
        return [], removed_short, removed_static

    valid.sort(key=lambda t: (t[0].frame, -len(t)))

    stitched: List[List[SOAPlayerDetection]] = []
    for curr in valid:
        best_idx = None
        best_dist = float("inf")
        c_start = curr[0]

        for idx, prev in enumerate(stitched):
            p_end = prev[-1]
            gap = c_start.frame - p_end.frame
            if gap <= 0 or gap > max_stitch_gap:
                continue

            w_ratio = c_start.width / max(1.0, p_end.width)
            h_ratio = c_start.height / max(1.0, p_end.height)
            if not (0.5 <= w_ratio <= 2.0 and 0.5 <= h_ratio <= 2.0):
                continue

            vx, vy = _estimate_end_velocity(prev)
            pred_cx = p_end.cx + vx * gap * 0.7
            pred_cy = p_end.cy + vy * gap * 0.7
            dist = float(np.hypot(c_start.cx - pred_cx, c_start.cy - pred_cy))
            raw_dist = float(np.hypot(c_start.cx - p_end.cx, c_start.cy - p_end.cy))
            max_allowed = min(max_stitch_dist, base_gate + max_speed * gap)
            if dist <= max_allowed and raw_dist <= max_stitch_dist and dist < best_dist:
                best_dist = dist
                best_idx = idx

        if best_idx is not None:
            stitched[best_idx].extend(curr)
        else:
            stitched.append(list(curr))

    stitched.sort(key=lambda t: (t[0].frame, -len(t)))
    for new_id, track in enumerate(stitched, start=1):
        track.sort(key=lambda d: d.frame)
        for d in track:
            d.track_id = new_id

    return stitched, removed_short, removed_static


def _split_impossible_jumps(
    tracks: List[List[SOAPlayerDetection]],
    pp: Dict[str, Any],
) -> List[List[SOAPlayerDetection]]:
    base_gate = float(pp.get("base_gate_px", 25.0))
    max_speed = float(pp.get("max_speed_px", 8.0))
    max_jump_cap = float(pp.get("max_stitch_dist_px", 120.0))
    min_track_frames = int(pp.get("min_track_frames", 3))

    split_tracks: List[List[SOAPlayerDetection]] = []
    for track in tracks:
        if not track:
            continue
        track.sort(key=lambda d: d.frame)
        current = [track[0]]
        for d in track[1:]:
            prev = current[-1]
            dt = max(1, d.frame - prev.frame)
            dist = float(np.hypot(d.cx - prev.cx, d.cy - prev.cy))
            max_allowed = min(max_jump_cap, base_gate + max_speed * dt)
            if dist > max_allowed:
                if len(current) >= min_track_frames:
                    split_tracks.append(current)
                current = [d]
            else:
                current.append(d)
        if len(current) >= min_track_frames:
            split_tracks.append(current)

    split_tracks.sort(key=lambda t: (t[0].frame, -len(t)))
    for new_id, track in enumerate(split_tracks, start=1):
        cls_scores: Dict[int, float] = {}
        for d in track:
            cls_scores[d.class_id] = cls_scores.get(d.class_id, 0.0) + max(0.1, d.confidence)
        dom_cls = max(cls_scores, key=cls_scores.get)
        for d in track:
            d.track_id = new_id
            d.class_id = dom_cls
    return split_tracks


def _suppress_overlapping_tracks(
    tracks: List[List[SOAPlayerDetection]],
    nms_dist_px: float,
    nms_iou_thresh: float,
) -> Tuple[List[List[SOAPlayerDetection]], int]:
    if len(tracks) <= 1:
        return tracks, 0

    ordered = sorted(tracks, key=len, reverse=True)
    kept: List[List[SOAPlayerDetection]] = []
    kept_by_frame: List[Dict[int, SOAPlayerDetection]] = []
    removed = 0

    for track in ordered:
        t_map = {d.frame: d for d in track}
        is_dup = False
        for k_map in kept_by_frame:
            common_frames = [f for f in t_map if f in k_map]
            if not common_frames:
                continue
            overlap_hits = sum(
                1
                for f in common_frames
                if np.hypot(t_map[f].cx - k_map[f].cx, t_map[f].cy - k_map[f].cy) < nms_dist_px
                or _bbox_iou(t_map[f].xyxy, k_map[f].xyxy) >= nms_iou_thresh
            )
            if overlap_hits >= max(2, int(0.5 * len(track))):
                is_dup = True
                break
        if is_dup:
            removed += 1
        else:
            kept.append(track)
            kept_by_frame.append(t_map)

    kept.sort(key=lambda t: (t[0].frame, -len(t)))
    for new_id, track in enumerate(kept, start=1):
        for d in track:
            d.track_id = new_id
    return kept, removed


def _interpolate_tracks_pchip(
    tracks: List[List[SOAPlayerDetection]],
    max_frame_idx: int,
    pp: Dict[str, Any],
) -> List[SOAPlayerDetection]:
    max_gap = int(pp.get("max_interp_gap", 35))
    max_tail = int(pp.get("max_tail_extrap", 0))

    all_dets: List[SOAPlayerDetection] = []
    for track in tracks:
        if not track:
            continue
        by_f = {d.frame: d for d in track}
        tid = track[0].track_id
        cls_id = track[0].class_id

        obs_f = np.array(sorted(by_f.keys()), dtype=np.float64)
        obs_x = np.array([by_f[int(f)].cx for f in obs_f], dtype=np.float64)
        obs_y = np.array([by_f[int(f)].cy for f in obs_f], dtype=np.float64)
        obs_w = np.array([by_f[int(f)].width for f in obs_f], dtype=np.float64)
        obs_h = np.array([by_f[int(f)].height for f in obs_f], dtype=np.float64)

        if len(obs_f) >= 2:
            px, py = PchipInterpolator(obs_f, obs_x), PchipInterpolator(obs_f, obs_y)
            pw, ph = PchipInterpolator(obs_f, obs_w), PchipInterpolator(obs_f, obs_h)
            for i in range(len(obs_f) - 1):
                f1, f2 = int(obs_f[i]), int(obs_f[i + 1])
                if 1 < f2 - f1 <= max_gap:
                    for f in range(f1 + 1, f2):
                        by_f[f] = SOAPlayerDetection(
                            frame=f,
                            class_id=cls_id,
                            confidence=0.0,
                            cx=float(px(f)),
                            cy=float(py(f)),
                            width=float(max(4.0, pw(f))),
                            height=float(max(4.0, ph(f))),
                            track_id=tid,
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
                    by_f[f] = SOAPlayerDetection(
                        frame=f,
                        class_id=cls_id,
                        confidence=0.0,
                        cx=cx,
                        cy=cy,
                        width=w,
                        height=h,
                        track_id=tid,
                        source="extrapolated",
                    )

        all_dets.extend(by_f.values())

    all_dets.sort(key=lambda d: (d.frame, d.track_id))
    return all_dets


def _resolve_track_appearance(
    tracks: List[List[SOAPlayerDetection]],
    team_clusterer: Any = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Determina team_id, team_label, color_bgr y jersey_number consistentes por track_id,
    aprovechando los centroides CIE-LAB calibrados en TeamClusterer si están disponibles.
    """
    palette = (
        getattr(team_clusterer, "team_bgr_palette", None)
        or {1: (255, 190, 0), 2: (50, 60, 245), 3: (0, 230, 120), 4: (0, 215, 255)}
    )
    centroids = getattr(team_clusterer, "centroids_lab", None)

    meta_by_tid: Dict[int, Dict[str, Any]] = {}
    for track in tracks:
        if not track:
            continue
        tid = track[0].track_id
        cls_id = track[0].class_id

        jersey_votes: Dict[str, float] = {}
        for d in track:
            if d.jersey_number:
                jersey_votes[d.jersey_number] = jersey_votes.get(d.jersey_number, 0.0) + max(0.1, d.confidence)
        best_jersey = max(jersey_votes, key=jersey_votes.get) if jersey_votes else None

        if cls_id == 1:
            meta_by_tid[tid] = {
                "team_id": 3,
                "team_label": "GK",
                "color_bgr": palette.get(3, (0, 230, 120)),
                "jersey_number": best_jersey,
            }
            continue
        if cls_id == 3:
            meta_by_tid[tid] = {
                "team_id": 4,
                "team_label": "Referee",
                "color_bgr": palette.get(4, (0, 215, 255)),
                "jersey_number": best_jersey,
            }
            continue

        team_votes: Dict[int, int] = {1: 0, 2: 0}
        labs = [np.asarray(d.lab_feature, dtype=np.float32) for d in track if d.lab_feature is not None]
        if centroids is not None and labs:
            for lab_vec in labs:
                d0 = float(np.linalg.norm(lab_vec - centroids[0]))
                d1 = float(np.linalg.norm(lab_vec - centroids[1]))
                team_votes[1 if d0 <= d1 else 2] += 1
        else:
            for d in track:
                if d.team_id in (1, 2):
                    team_votes[d.team_id] += 1

        team_id = 1 if team_votes[1] >= team_votes[2] else 2
        meta_by_tid[tid] = {
            "team_id": team_id,
            "team_label": "Team_A" if team_id == 1 else "Team_B",
            "color_bgr": palette.get(team_id, (255, 190, 0)),
            "jersey_number": best_jersey,
        }

    return meta_by_tid


def run_soa_player_postprocess(
    raw_players_by_frame: Dict[int, List[Dict[str, Any]]],
    total_frames: int,
    config: Optional[Dict[str, Any]] = None,
    team_clusterer: Any = None,
    csv_output: Optional[Path] = None,
) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[str, Any]]:
    """
    Ejecuta el postprocesamiento de jugadores de proyectoSOA en memoria y retorna:
      - players_by_frame: {frame_idx: [player_dict]} compatible con Tactical2DRenderer y ScoutingJsonExporter
      - stats: métricas de tracks únicos, detecciones limpias y fuentes
    """
    cfg_root = config or {}
    pp = cfg_root.get("player_postprocess", {})
    det_cfg = cfg_root.get("detection", {})

    classes = pp.get("classes", det_cfg.get("player_classes", [1, 2, 3]))
    exclude_classes = pp.get("exclude_classes", det_cfg.get("exclude_player_classes", [0]))
    class_names = det_cfg.get("class_names", {0: "Ball", 1: "GK", 2: "Player", 3: "Referee"})
    nms_dist_px = float(pp.get("nms_dist_px", 20.0))
    nms_iou_thresh = float(pp.get("nms_iou_thresh", 0.70))

    by_frame, removed_dups = _dedup_raw_players(
        raw_players_by_frame,
        classes=classes,
        exclude_classes=exclude_classes,
        nms_dist_px=nms_dist_px,
        nms_iou_thresh=nms_iou_thresh,
    )
    tracklets = _build_player_tracklets(by_frame, pp)
    tracks, removed_short, removed_static = _filter_and_stitch_tracklets(tracklets, pp)
    tracks = _split_impossible_jumps(tracks, pp)
    tracks, removed_overlap_tracks = _suppress_overlapping_tracks(
        tracks,
        nms_dist_px=nms_dist_px,
        nms_iou_thresh=nms_iou_thresh,
    )
    final_dets = _interpolate_tracks_pchip(
        tracks,
        max_frame_idx=max(1, int(total_frames)),
        pp=pp,
    )

    if csv_output is not None:
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_output, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["frame", "track_id", "class_id", "source", "confidence", "x1", "y1", "x2", "y2", "cx", "cy", "width", "height"]
            )
            for d in final_dets:
                x1, y1, x2, y2 = d.xyxy
                writer.writerow([
                    d.frame,
                    d.track_id,
                    d.class_id,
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

    track_meta = _resolve_track_appearance(tracks, team_clusterer=team_clusterer)
    counts = {"observed": 0, "rescued_low_conf": 0, "interpolated": 0, "extrapolated": 0}
    players_by_frame: Dict[int, List[Dict[str, Any]]] = {}

    for d in final_dets:
        counts[d.source] = counts.get(d.source, 0) + 1
        x1, y1, x2, y2 = d.xyxy
        meta = track_meta.get(d.track_id, {"team_id": 1, "team_label": "Team_A", "color_bgr": (255, 190, 0), "jersey_number": None})
        role = class_names.get(int(d.class_id), class_names.get(str(d.class_id), "Player"))
        is_interp = d.source in ("interpolated", "extrapolated")
        players_by_frame.setdefault(d.frame, []).append(
            {
                "id": d.track_id,
                "track_id": d.track_id,
                "global_id": d.track_id,
                "class_id": d.class_id,
                "role": role,
                "conf": float(d.confidence),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "foot_px": (float(d.cx), float(y2)),
                "pitch_m": None,
                "team_id": meta["team_id"],
                "team_label": meta["team_label"],
                "color_bgr": meta["color_bgr"],
                "jersey_number": meta["jersey_number"],
                "source": d.source,
                "is_interpolated": is_interp,
            }
        )

    stats = {
        "raw_tracklets": len(tracklets),
        "stitched_players": len(tracks),
        "unique_tracks": len(tracks),
        "merges_performed": max(0, len(tracklets) - removed_short - removed_static - len(tracks)),
        "jerseys_assigned": sum(1 for m in track_meta.values() if m.get("jersey_number")),
        "total_detections_clean": len(final_dets),
        "frames_with_players": len(players_by_frame),
        "removed_dups": removed_dups,
        "removed_short_tracks": removed_short,
        "removed_static_tracks": removed_static,
        "removed_overlap_tracks": removed_overlap_tracks,
        "sources": counts,
    }
    return players_by_frame, stats
