#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
match_sim_to_real.py — 실물 CSV 에서 sim 실행 인자를 역산한다.

mujoco 폴더(= sim_pick_place_logger.py, armpi_sim_logger.py 가 있는 곳)에서 실행:

    python match_sim_to_real.py newtest_0821_*.csv

하는 일
  1. grasp / place_descend 시점의 서보 카운트를 읽는다
  2. armpi_sim_logger 의 rad_to_count 를 수치적으로 역산해 관절각을 얻는다
  3. sim_pick_place_logger 의 순기구학으로 world (x, y) 를 계산한다
  4. 그대로 붙여넣을 수 있는 실행 명령을 출력한다

카운트 매핑과 링크 길이를 시뮬 모듈에서 직접 가져오므로, 내가 손으로 추정한
값이 아니라 실제 모델과 일관된 결과가 나온다.
"""
import sys
import glob
import math

import numpy as np
import pandas as pd

from armpi_sim_logger import SERVO_JOINT_MAP, COUNT_MIN, COUNT_MAX, rad_to_count
from sim_pick_place_logger import L2, L3, L4, SHOULDER_Z


# ── 카운트 -> 라디안 (rad_to_count 를 수치 역산) ──────────────────────
def count_to_rad(sid, count, lo=-3.2, hi=3.2, n=4001):
    grid = np.linspace(lo, hi, n)
    cnt = np.array([rad_to_count(sid, r) for r in grid], dtype=float)
    ok = np.isfinite(cnt)
    grid, cnt = grid[ok], cnt[ok]
    order = np.argsort(cnt)
    return float(np.interp(count, cnt[order], grid[order]))


def servo_of(joint_name):
    for sid, mp in SERVO_JOINT_MAP.items():
        if mp["joint"] == joint_name:
            return sid
    raise KeyError(joint_name)


S1 = servo_of("joint1")   # 베이스 요
S2 = servo_of("joint2")
S3 = servo_of("joint3")
S4 = servo_of("joint4")


def fk(counts):
    """counts = {servo_id: count} -> world (x, y, z) of TCP."""
    q1 = count_to_rad(S1, counts[S1])
    q2 = count_to_rad(S2, counts[S2])
    q3 = count_to_rad(S3, counts[S3])
    q4 = count_to_rad(S4, counts[S4])
    t = q2 + q3 + q4
    Xc = L2 * math.cos(q2) + L3 * math.cos(q2 + q3)
    Yc = L2 * math.sin(q2) + L3 * math.sin(q2 + q3)
    h = Xc + L4 * math.cos(t)
    rho = -(Yc + L4 * math.sin(t))
    return (-rho * math.sin(q1), rho * math.cos(q1), h + SHOULDER_Z)


def main():
    pats = sys.argv[1:] or ["newtest_0821_*.csv"]
    files = sorted({f for p in pats for f in glob.glob(p)})
    if not files:
        sys.exit("CSV 를 찾지 못했습니다: %s" % pats)

    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["_src"] = f
        frames.append(d)
    a = pd.concat(frames, ignore_index=True)
    if "phase" not in a.columns:
        sys.exit("phase 컬럼이 없습니다. 태그가 들어간 CSV 인지 확인하세요.")
    a["_blk"] = ((a.tag != a.tag.shift()) | (a._src != a._src.shift())).cumsum()

    def poses(phase):
        seg = a[a.phase == phase]
        return [g.iloc[-1] for _, g in seg.groupby("_blk")] if len(seg) else []

    print("=" * 66)
    print("파일 %d개, 사이클 %d개" % (len(files), a.cycle.nunique()))
    print("=" * 66)

    # ── 파지 위치 ──────────────────────────────────────────────────
    picks = []
    for r in poses("grasp"):
        picks.append(fk({s: r["pos%d" % s] for s in (S1, S2, S3, S4)}))
    picks = np.array(picks)
    print("\n[파지 위치] n=%d" % len(picks))
    print("  x = %+.4f ± %.4f m" % (picks[:, 0].mean(), picks[:, 0].std()))
    print("  y = %+.4f ± %.4f m" % (picks[:, 1].mean(), picks[:, 1].std()))
    print("  z = %+.4f ± %.4f m" % (picks[:, 2].mean(), picks[:, 2].std()))

    # ── 적재 위치 (1단만: 가장 낮은 z) ────────────────────────────
    places = []
    for r in poses("place_descend"):
        places.append(fk({s: r["pos%d" % s] for s in (S1, S2, S3, S4)}))
    places = np.array(places)
    lo = places[places[:, 2] <= np.percentile(places[:, 2], 40)]
    print("\n[적재 위치] n=%d (1단 %d개 기준)" % (len(places), len(lo)))
    print("  x = %+.4f ± %.4f m" % (lo[:, 0].mean(), lo[:, 0].std()))
    print("  y = %+.4f ± %.4f m" % (lo[:, 1].mean(), lo[:, 1].std()))

    px, py = lo[:, 0].mean(), lo[:, 1].mean()
    ox, oy = picks[:, 0].mean(), picks[:, 1].mean()
    n_cyc = int(a.cycle.nunique())

    print("\n" + "=" * 66)
    print("실행 명령 (그대로 복사)")
    print("=" * 66)
    print("""
python sim_pick_place_logger.py \\
    --obj %.3f %.3f --obj %.3f %.3f --obj %.3f %.3f \\
    --place %.3f %.3f \\
    --speed 1.0 --cycles %d --tag real_match --outdir ./sim_data
""" % (ox, oy, ox, oy, ox, oy, px, py, max(1, round(n_cyc / 3))))

    print("주의 — 부호 확인이 필요합니다.")
    print("  실물 적재 시 servo%d 카운트 = %.0f (HOME 500 대비 %+.0f)"
          % (S1, np.mean([r["pos%d" % S1] for r in poses("place_descend")]),
             np.mean([r["pos%d" % S1] for r in poses("place_descend")]) - 500))
    print("  sim CSV 의 pos%d 가 같은 방향으로 움직이는지 확인하고," % S1)
    print("  반대라면 --place 의 x 부호를 뒤집으세요.")


if __name__ == "__main__":
    main()