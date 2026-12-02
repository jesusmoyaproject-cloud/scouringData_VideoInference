"""
Pruebas unitarias para la réplica de postprocesamiento de balón y jugadores de proyectoSOA.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.soa_ball_postprocess import run_soa_ball_postprocess
from src.soa_player_postprocess import run_soa_player_postprocess


def test_soa_ball_postprocess_dedup_rescue_and_pchip():
    # Trayectoria de balón moviéndose suavemente con:
    # - duplicado cercano en frame 1
    # - falso positivo estático en (50, 50) durante 16 frames
    # - hueco en frame 4 (detección low_conf=0.25)
    # - hueco sin detección en frame 5 (debe interpolarse con PCHIP)
    raw = {}
    for f in range(1, 17):
        raw[f] = [{"class_id": 0, "conf": 0.70, "bbox": [45.0, 45.0, 55.0, 55.0]}]  # estático

    raw[1].append({"class_id": 0, "conf": 0.85, "bbox": [100.0, 200.0, 112.0, 212.0]})
    raw[1].append({"class_id": 0, "conf": 0.60, "bbox": [102.0, 202.0, 114.0, 214.0]})  # dup cercano
    raw[2].append({"class_id": 0, "conf": 0.82, "bbox": [110.0, 200.0, 122.0, 212.0]})
    raw[3].append({"class_id": 0, "conf": 0.80, "bbox": [120.0, 200.0, 132.0, 212.0]})
    raw[4].append({"class_id": 0, "conf": 0.25, "bbox": [130.0, 200.0, 142.0, 212.0]})  # low_conf rescatable
    # frame 5 sin detección real -> PCHIP
    raw[6].append({"class_id": 0, "conf": 0.84, "bbox": [150.0, 200.0, 162.0, 212.0]})
    raw[7].append({"class_id": 0, "conf": 0.86, "bbox": [160.0, 200.0, 172.0, 212.0]})

    cfg = {
        "ball_postprocess": {
            "class_id": 0,
            "high_conf": 0.45,
            "low_conf": 0.20,
            "nms_dist_px": 20.0,
            "max_link_gap": 4,
            "base_gate_px": 25.0,
            "max_speed_px": 25.0,
            "static_min_frames": 15,
            "static_max_disp_px": 12.0,
            "max_interp_gap": 75,
            "max_tail_extrap": 0,
        }
    }

    balls_by_frame, stats = run_soa_ball_postprocess(raw, total_frames=16, config=cfg)

    assert stats["removed_dups"] == 1
    assert 4 in balls_by_frame
    assert balls_by_frame[4][0]["source"] == "rescued_low_conf"
    assert 5 in balls_by_frame
    assert balls_by_frame[5][0]["source"] == "interpolated"
    assert balls_by_frame[5][0]["is_interpolated"] is True
    assert abs(balls_by_frame[5][0]["center_px"][0] - 146.0) < 3.0
    # El falso positivo estático (50, 50) en frames 8..16 no debe aparecer
    assert 12 not in balls_by_frame


def test_soa_player_postprocess_bytetrack_stitch_and_pchip():
    # Jugador moviéndose en línea recta de x=200 a x=260 en frames 1..7,
    # con frame 4 de baja confianza (rescate ByteTrack) y frame 5 sin detección (PCHIP).
    # Además excluye class_id=0 (ball) y filtra track corto de 1 frame.
    raw = {
        1: [
            {"class_id": 2, "conf": 0.85, "bbox": [190.0, 300.0, 210.0, 360.0]},
            {"class_id": 0, "conf": 0.95, "bbox": [500.0, 500.0, 512.0, 512.0]},  # ball excluido
            {"class_id": 2, "conf": 0.75, "bbox": [900.0, 100.0, 920.0, 150.0]},  # ruido 1 frame
        ],
        2: [{"class_id": 2, "conf": 0.82, "bbox": [198.0, 300.0, 218.0, 360.0]}],
        3: [{"class_id": 2, "conf": 0.80, "bbox": [206.0, 300.0, 226.0, 360.0]}],
        4: [{"class_id": 2, "conf": 0.25, "bbox": [214.0, 300.0, 234.0, 360.0]}],  # low_conf
        5: [],  # hueco -> PCHIP
        6: [{"class_id": 2, "conf": 0.84, "bbox": [230.0, 300.0, 250.0, 360.0]}],
        7: [{"class_id": 2, "conf": 0.88, "bbox": [238.0, 300.0, 258.0, 360.0]}],
    }

    cfg = {
        "player_postprocess": {
            "classes": [1, 2, 3],
            "exclude_classes": [0],
            "high_conf": 0.45,
            "low_conf": 0.20,
            "nms_dist_px": 20.0,
            "nms_iou_thresh": 0.70,
            "max_link_gap": 6,
            "base_gate_px": 25.0,
            "max_speed_px": 12.0,
            "max_stitch_gap": 35,
            "max_stitch_dist_px": 120.0,
            "min_track_frames": 3,
            "static_min_frames": 45,
            "static_max_disp_px": 8.0,
            "max_interp_gap": 35,
            "max_tail_extrap": 0,
        }
    }

    players_by_frame, stats = run_soa_player_postprocess(raw, total_frames=7, config=cfg)

    assert stats["unique_tracks"] == 1
    assert stats["removed_short_tracks"] == 1
    assert players_by_frame[4][0]["source"] == "rescued_low_conf"
    assert players_by_frame[5][0]["source"] == "interpolated"
    assert players_by_frame[5][0]["track_id"] == players_by_frame[1][0]["track_id"]
    cx_5 = (players_by_frame[5][0]["bbox"][0] + players_by_frame[5][0]["bbox"][2]) / 2.0
    assert abs(cx_5 - 232.0) < 2.0
