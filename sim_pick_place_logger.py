#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
sim_pick_place_logger.py
═══════════════════════════════════════════════════════════════════════
armpi_final.xml (실측 정합 MJCF) 로 run_sorting_demo.py 의 pick & place
궤적을 재현하면서, 실물 서보 CSV(experiments/*.csv)와 동일한 포맷으로
pos/vin/temp 데이터를 뽑는다.

한 사이클 = 큐브 3개를 하나씩 집어 왼쪽(-x, 정면 기준 90도)에 탑으로 쌓기.

run_sorting_demo.py 와 다른 점
------------------------------
- 카메라(OverheadDetector) 물체 인식을 쓰지 않는다. 물체 위치를 인자로
  직접 지정(--obj x y, 3번까지)한다. 동작 궤적·단계 구성·이동시간·
  그리퍼 개폐는 run_sorting_demo.py 그대로.
- 로깅은 armpi_sim_logger.py 의 전기-열 모델(τ,ω → I → V → T)을 재사용해
  pos1..6 / vin1..6 / temp1..6 / curr_mA / vbus_V / power_mW 를 만든다.

출력 포맷 (experiments/*.csv 와 100% 동일):
    t, pos1..pos6, vin1..vin6, temp1..temp6,
    curr_mA, vbus_V, power_mW, status, tag

tag 규칙:  <prefix>:<cube>:<segment>:<phase>
    segment = startup | pick | place | return | idle
      pick   - 물체로 접근해 집기까지 (aim/approach/descend/align/grasp/lift)
      place  - 탑으로 옮겨 놓기까지 (rotate_place/place_approach/
               place_descend/release)
      return - 쌓고 나서 다음 물체 집으러 복귀 (place_retreat/recover/
               face_front)
    예) stack:cube2:place:place_descend

Usage:
    python sim_pick_place_logger.py                        # 기본 3점 + 왼쪽 탑
    python sim_pick_place_logger.py --view --speed 4
    python sim_pick_place_logger.py --obj -0.07 0.11 --obj 0.0 0.14 \
           --obj 0.07 0.11 --place -0.15 0.0 --tag posA
"""

import argparse
import csv
import math
import os
import tempfile
import time

import numpy as np
import mujoco

# armpi_sim_logger 의 서보 전기-열 모델 / 카운트 변환 / 베이스라인 재사용
from armpi_sim_logger import (
    SERVO_JOINT_MAP, COUNT_MIN, COUNT_MAX,
    ServoElectroThermal, rad_to_count, grip_count_to_rad,
    BASELINE, V_BATT_NOMINAL, R_BUS, P_AUX_A, LOG_DT, NOISE,
    GRIP_OPEN, GRIP_CLOSE,
)

# ═══════════════════════════════════════════════════════════════════════
# 1. 기구학 파라미터 (armpi_final.xml body pos 에서 그대로 읽은 값)
# ═══════════════════════════════════════════════════════════════════════
L2 = 0.10048              # joint2 -> joint3
L3 = 0.094714             # joint3 -> joint4
TCP_LOCAL_Z = 0.104064    # link5 원점 -> TCP(touch_l/touch_r 중점) 계산값
L4 = 0.05071 + TCP_LOCAL_Z    # joint4 -> TCP
SHOULDER_Z = 0.028505 + 0.0361  # joint2 피벗 월드 z
REACH_MAX = L2 + L3
REACH_MIN = abs(L2 - L3)
ELBOW_SIGN = -1.0

# armpi_final.xml 관절 가동범위
J2_LIM, J3_LIM, J4_LIM = (-1.5708, 1.5708), (-2.0944, 2.0944), (-2.0944, 2.0944)

ARM_ACT = ["m_joint1", "m_joint2", "m_joint3", "m_joint4"]
WRIST_ACT = "m_joint5"
GRIP_ACT = "m_r_joint"

# 접힌 대기(home) 자세 = keyframe "open_home" (joint1..5)
HOME_Q = np.array([0.0, 0.523599, -1.36136, -1.75929, 0.0])

GRIPPER_OPEN = grip_count_to_rad(GRIP_OPEN)    # count 200 (열림)
GRIPPER_CLOSE = grip_count_to_rad(GRIP_CLOSE)  # count 560 (30mm 큐브 파지)

CUBE_SIZE = 0.030      # 큐브 한 변 (armpi_final.xml geom size 0.015 * 2)
CUBE_Z0 = 0.0152       # 바닥에 놓였을 때 큐브 중심 z
GRASP_Z = 0.018        # 바닥 큐브 파지 시 TCP 높이
GRASP_DIST = 0.06      # weld 로 잡을 물체 탐색 반경
STACK_CLEARANCE = 0.004  # 2단 이상 놓을 때 아래 큐브 위로 띄우는 여유

# ── run_sorting_demo.py 의 접근/후퇴 오프셋 (world x,y,z) ──────────────
PICK_APPROACH_OFFSET = np.array([0.0, -0.01, 0.02])
PICK_RETREAT_OFFSET = np.array([0.0, 0.0, 0.04])
PLACE_APPROACH_OFFSET = np.array([0.0, 0.0, 0.02])
PLACE_RETREAT_OFFSET = np.array([0.0, 0.0, 0.04])

# ── run_sorting_demo.py 의 동작 타이밍(초) ─────────────────────────────
T_BASE_AIM = 1.5
T_APPROACH = 2.0
T_DESCEND = 2.0
T_ALIGN = 0.8
T_CLOSE = 0.8
T_LIFT = 1.0
T_HOME_PICK = 1.5
T_BASE_PLACE = 1.0
T_PLACE_APPROACH = 1.6
T_PLACE_DESCEND = 1.5
T_RELEASE = 1.8
T_PLACE_RETREAT = 0.6
T_HOME_PLACE = 1.0
T_FACE_FRONT = 1.5

# 탑 위치: 정면(+y) 기준 왼쪽 90도 = -x 방향 (run_sorting_demo.STACK_XY 와 동일)
STACK_XY = (-0.15, 0.0)

# 큐브 3개와 기본 초기 위치 (팔 도달 반경 안, 서로 간섭 없는 배치)
CUBES = ["cube_red", "cube_green", "cube_blue"]
DEFAULT_OBJ_XY = [(-0.07, 0.11), (0.00, 0.14), (0.07, 0.11)]


# ═══════════════════════════════════════════════════════════════════════
# 2. 해석적 IK (run_sorting_demo.ik_position 과 동일, L4 만 이 모델 값)
# ═══════════════════════════════════════════════════════════════════════
def _limit_violation(q2, q3, q4):
    return max(0.0, J2_LIM[0] - q2, q2 - J2_LIM[1],
               J3_LIM[0] - q3, q3 - J3_LIM[1],
               J4_LIM[0] - q4, q4 - J4_LIM[1])


def ik_position(x, y, z, elbow_sign=ELBOW_SIGN, margin=0.003, n_search=240):
    """joint1(요) + joint2,3,4(수직면) 로 TCP 를 (x,y,z) 에 보낸다.
    피치를 '수직 아래'부터 훑어 도달 + 관절한계를 만족하는 첫 해를 채택."""
    q1 = math.atan2(-x, y)
    rho = math.hypot(x, y)
    h = z - SHOULDER_Z
    best = None
    for t in np.linspace(-math.pi, -math.pi / 2, n_search):
        Xc = h - L4 * math.cos(t)
        Yc = -(rho + L4 * math.sin(t))
        d = math.hypot(Xc, Yc)
        if not (REACH_MIN + margin <= d <= REACH_MAX - margin):
            continue
        cosb = max(-1.0, min(1.0, (d * d - L2 * L2 - L3 * L3) / (2 * L2 * L3)))
        q3 = elbow_sign * math.acos(cosb)
        q2 = math.atan2(Yc, Xc) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))
        q4 = t - (q2 + q3)
        viol = _limit_violation(q2, q3, q4)
        q = np.array([q1, q2, q3, q4])
        if viol <= 1e-6:
            return q, 0.0
        if best is None or viol < best[0]:
            best = (viol, q)
    if best is not None:
        return best[1], best[0]
    theta4 = -math.pi / 2
    Xc = h - L4 * math.cos(theta4)
    Yc = -(rho + L4 * math.sin(theta4))
    cosb = max(-1.0, min(1.0, (Xc * Xc + Yc * Yc - L2 * L2 - L3 * L3) / (2 * L2 * L3)))
    q3 = elbow_sign * math.acos(cosb)
    q2 = math.atan2(Yc, Xc) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))
    return np.array([q1, q2, q3, theta4 - (q2 + q3)]), float("inf")


# ═══════════════════════════════════════════════════════════════════════
# 3. 모델 빌드 - meshdir 교정 + 파지용 weld 주입
# ═══════════════════════════════════════════════════════════════════════
def build_model(xml_path):
    """armpi_final.xml 은 meshdir 가 'STL, STP, FINAL' 로 박혀 있고 파지용
    weld 도 없다. 원본은 건드리지 않고 임시 XML 로 보정해 컴파일한다."""
    src = open(xml_path, encoding="utf-8").read()
    src = src.replace('meshdir="STL, STP, FINAL"', 'meshdir="meshes"')
    welds = "\n".join(
        '    <weld name="hold_{0}" body1="link5" body2="{0}" '
        'active="false" solref="0.02 1" />'.format(c) for c in CUBES)
    src = src.replace("<equality>", "<equality>\n" + welds, 1)

    d = os.path.dirname(os.path.abspath(xml_path))
    fd, tmp = tempfile.mkstemp(suffix=".xml", prefix="_armpi_sim_", dir=d)
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(src)
        return mujoco.MjModel.from_xml_path(tmp)
    finally:
        os.remove(tmp)


def relative_pose(model, data, parent_bid, child_bid):
    """child 의 pose 를 parent 프레임 기준 (pos3, quat4) 로."""
    p_par = data.xpos[parent_bid].copy()
    R_par = data.xmat[parent_bid].reshape(3, 3).copy()
    q_par = np.zeros(4)
    mujoco.mju_mat2Quat(q_par, R_par.flatten())
    q_ch = np.zeros(4)
    mujoco.mju_mat2Quat(q_ch, data.xmat[child_bid].copy())
    rel_pos = R_par.T @ (data.xpos[child_bid] - p_par)
    q_par_inv = np.zeros(4)
    mujoco.mju_negQuat(q_par_inv, q_par)
    rel_quat = np.zeros(4)
    mujoco.mju_mulQuat(rel_quat, q_par_inv, q_ch)
    return rel_pos, rel_quat


# ═══════════════════════════════════════════════════════════════════════
# 4. 실행
# ═══════════════════════════════════════════════════════════════════════
def run(xml_path, obj_list, place_xy, out_path, obj_yaws=None, seed=0,
        view=False, tag_prefix="stack", speed=1.0, cycles=1):
    """obj_list = [(x,y), ...] 최대 3개. 앞에서부터 cube_red/green/blue 에 배정."""
    rng = np.random.default_rng(seed)
    obj_yaws = obj_yaws or [0.0] * len(obj_list)

    # 이동시간 = run_sorting_demo 기준값 / speed. speed>1 이면 그만큼 빠르게 동작.
    def sp(d):
        return d / speed

    model = build_model(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # ── 물체 배치: 지정 위치, 안 쓰는 큐브는 작업공간 밖으로 ──────────
    def put_cube(name, x, y, yaw=0.0):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        adr = model.jnt_qposadr[model.body_jntadr[bid]]
        data.qpos[adr:adr + 3] = [x, y, CUBE_Z0]
        data.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    for i, name in enumerate(CUBES):
        if i < len(obj_list):
            put_cube(name, obj_list[i][0], obj_list[i][1], obj_yaws[i])
        else:
            put_cube(name, 0.45, 0.45 - 0.1 * i)
    mujoco.mj_forward(model, data)

    arm_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in ARM_ACT]
    wrist_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, WRIST_ACT)
    grip_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIP_ACT)
    link5_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link5")
    cube_bid = {c: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, c) for c in CUBES}
    weld_eq = {c: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "hold_" + c)
               for c in CUBES}
    tl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "touch_l")
    tr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "touch_r")

    # 서보별 관절/액추에이터 인덱스 + 전기-열 모델
    idx = {}
    for sid, mp in SERVO_JOINT_MAP.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mp["joint"])
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, mp["actuator"])
        idx[sid] = dict(q=model.jnt_qposadr[jid], v=model.jnt_dofadr[jid],
                        a=aid, model=mp["model"])
    servos = {s: ServoElectroThermal(s, idx[s]["model"], BASELINE["temp"][s], {})
              for s in SERVO_JOINT_MAP}

    sim_dt = model.opt.timestep
    log_every = max(1, int(round(LOG_DT / sim_dt)))
    t0 = time.time()
    rows = []
    state = dict(t=0.0, step=0, cube="", seg="startup", phase="init",
                 I_prev=BASELINE["idle_curr_mA"] / 1000.0,
                 v_bus=V_BATT_NOMINAL, wmax=0.0,
                 wall0=time.perf_counter(), sync_at=0.0)

    viewer = None
    if view:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)
        state["wall0"] = time.perf_counter()

    def tcp():
        return (data.site_xpos[tl] + data.site_xpos[tr]) / 2.0

    def make_tag():
        parts = [tag_prefix]
        if state["cube"]:
            parts.append(state["cube"])
        parts += [state["seg"], state["phase"]]
        return ":".join(parts)

    def log_row():
        I_total = P_AUX_A
        for sid, ix in idx.items():
            tau = float(data.actuator_force[ix["a"]])
            om = float(data.qvel[ix["v"]])
            I_total += servos[sid].step(tau, om, state["v_bus"], sim_dt)[1]
        state["I_prev"] = I_total

        if state["step"] % log_every:
            return
        v_batt = V_BATT_NOMINAL - R_BUS * I_total + rng.normal(0, NOISE["vbus_V"])
        v_batt = round(v_batt / 0.00125) * 0.00125            # INA260 LSB
        row = {"t": round(t0 + state["t"], 3)}
        for sid, ix in idx.items():
            c = rad_to_count(sid, float(data.qpos[ix["q"]])) + rng.normal(0, NOISE["pos_count"])
            row["pos%d" % sid] = int(np.clip(round(c), COUNT_MIN, COUNT_MAX))
            sv = servos[sid]
            vin = sv.read_vin(V_BATT_NOMINAL, I_total,
                              BASELINE["vin_offset"][sid], LOG_DT) * 1000
            vin += rng.normal(0, NOISE["vin_mV"])
            row["vin%d" % sid] = int(round(vin / 2) * 2)
            row["temp%d" % sid] = int(round(sv.read_temp()))
        cur = I_total * 1000 + rng.normal(0, NOISE["curr_mA"])
        row["curr_mA"] = round(cur / 1.25) * 1.25
        row["vbus_V"] = round(v_batt, 5)
        row["power_mW"] = round(row["curr_mA"] * v_batt / 10) * 10.0
        row["status"] = 0
        row["tag"] = make_tag()
        rows.append(row)

    def sim_step():
        state["v_bus"] = V_BATT_NOMINAL - R_BUS * state["I_prev"]
        mujoco.mj_step(model, data)
        state["wmax"] = max(state["wmax"], float(np.abs(data.qvel[:5]).max()))
        state["t"] += sim_dt
        state["step"] += 1
        log_row()
        if viewer is not None:
            # 벽시계 기준 실시간 동기화. 스텝마다 sleep(sim_dt) 하면 Windows 의
            # sleep 분해능(1ms 요청 -> 실측 1.48ms)과 1kHz sync 비용이 누적돼
            # 시뮬 시간보다 1.5배 이상 느리게 보인다. 그래서 (1) 목표 시각까지
            # 남은 만큼만 자고, (2) 화면 갱신은 60Hz 로만 한다.
            now = time.perf_counter()
            if now - state["sync_at"] >= 1.0 / 60.0:
                viewer.sync()
                state["sync_at"] = now
            lag = state["wall0"] + state["t"] - time.perf_counter()
            if lag > 0:
                time.sleep(lag)

    def hold(duration):
        for _ in range(max(1, int(duration / sim_dt))):
            sim_step()

    # ── run_sorting_demo 의 move_arm: ctrl setpoint 를 duration 동안 램프 ──
    def move_arm(target_q4, duration, wrist=None):
        start_q = np.array([data.ctrl[a] for a in arm_act])
        start_w = data.ctrl[wrist_act]
        w_to = start_w if wrist is None else wrist
        n = max(1, int(duration / sim_dt))
        for i in range(1, n + 1):
            a = i / n
            q = start_q + (target_q4 - start_q) * a
            for act, v in zip(arm_act, q):
                data.ctrl[act] = v
            data.ctrl[wrist_act] = start_w + (w_to - start_w) * a
            sim_step()

    def goto_xyz(pos, duration, wrist=None, name=""):
        q, err = ik_position(*pos)
        if err > 1e-6:
            print("  ! IK 한계 초과 %s %s (viol=%.4f)" % (name, np.round(pos, 3), err))
        move_arm(q, duration, wrist=wrist)

    def goto_home(duration, keep_yaw=True):
        q = HOME_Q[:4].copy()
        if keep_yaw:
            q[0] = data.ctrl[arm_act[0]]
        move_arm(q, duration, wrist=HOME_Q[4])

    def rotate_base_to(x, y, duration):
        q = np.array([data.ctrl[a] for a in arm_act])
        q[0] = math.atan2(-x, y)
        move_arm(q, duration)

    def set_gripper(value, duration):
        start = data.ctrl[grip_act]
        n = max(1, int(duration / sim_dt))
        for i in range(1, n + 1):
            data.ctrl[grip_act] = start + (value - start) * (i / n)
            sim_step()

    def weld_grasp(name):
        if np.linalg.norm(data.xpos[cube_bid[name]] - tcp()) > GRASP_DIST:
            print("  ! 파지 실패: %s 가 TCP 반경 밖" % name)
            return False
        rel_pos, rel_quat = relative_pose(model, data, link5_bid, cube_bid[name])
        model.eq_data[weld_eq[name]][3:6] = rel_pos
        model.eq_data[weld_eq[name]][6:10] = rel_quat
        data.eq_active[weld_eq[name]] = 1
        return True

    def ph(segment, phase):
        state["seg"] = segment
        state["phase"] = phase

    px, py = place_xy
    print("[stack] 탑 위치 (%+.3f, %+.3f), 큐브 %d개, speed x%.1f, cycles %d"
          % (px, py, len(obj_list), speed, cycles))

    # ── 0) 시작: home 자세 정착, 그리퍼 열림 ──────────────────────────
    state["cube"] = ""
    ph("startup", "startup")
    set_gripper(GRIPPER_OPEN, sp(0.3))
    hold(sp(1.0))

    for cycle in range(cycles):
        if cycle > 0:
            print(f"--- Cycle {cycle+1}/{cycles} ---")
            for i, name in enumerate(CUBES):
                if i < len(obj_list):
                    put_cube(name, obj_list[i][0], obj_list[i][1], obj_yaws[i])
                else:
                    put_cube(name, 0.45, 0.45 - 0.1 * i)
            mujoco.mj_forward(model, data)
            hold(sp(0.5))

        for level, (name, (gx, gy)) in enumerate(zip(CUBES, obj_list)):
            yaw = obj_yaws[level]
            state["cube"] = "cube%d" % (level + 1)
            grasp_pos = np.array([gx, gy, GRASP_Z])
            theta1 = math.atan2(-gx, gy)
            # 그리퍼는 180°, 정사각 큐브는 90° 대칭 -> ±45° 로 정규화된 최단 정렬각
            theta5 = (theta1 - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
            # 탑 level 단에 놓을 때의 TCP 높이 (2단부터는 아래 큐브 위로 살짝 띄움)
            place_z = GRASP_Z + level * CUBE_SIZE + (STACK_CLEARANCE if level else 0.0)
            place_pos = np.array([px, py, place_z])
            print("  [%s=%s] 집기 (%+.3f,%+.3f) yaw=%+.1fdeg -> %d단 놓기 z=%.3f"
                  % (state["cube"], name, gx, gy, math.degrees(yaw), level + 1, place_z))

            # ===== PICK: 조준 -> 접근 -> 하강 -> 정렬 -> 닫기 -> 들어올리기 =====
            ph("pick", "aim")
            rotate_base_to(gx, gy, sp(T_BASE_AIM))
            set_gripper(GRIPPER_OPEN, sp(0.1))
            ph("pick", "approach")
            goto_xyz(grasp_pos + PICK_APPROACH_OFFSET, sp(T_APPROACH), name="approach")
            ph("pick", "descend")
            goto_xyz(grasp_pos, sp(T_DESCEND), name="descend")
            hold(sp(0.12))
            ph("pick", "align")
            move_arm(np.array([data.ctrl[a] for a in arm_act]), sp(T_ALIGN), wrist=theta5)
            hold(sp(0.05))
            ph("pick", "grasp")
            set_gripper(GRIPPER_CLOSE, sp(T_CLOSE))
            held = weld_grasp(name)
            ph("pick", "lift")
            goto_xyz(grasp_pos + PICK_RETREAT_OFFSET, sp(T_LIFT), wrist=theta5, name="lift")

            # ===== PLACE: home 복귀 -> 탑 방향 회전 -> 접근 -> 하강 -> 해제 =====
            ph("place", "home")
            goto_home(sp(T_HOME_PICK), keep_yaw=False)
            ph("place", "rotate_place")
            rotate_base_to(px, py, sp(T_BASE_PLACE))
            # 놓을 때는 손목을 돌리지 않는다 - 집은 자세 그대로 내려놓기만 한다
            ph("place", "place_approach")
            goto_xyz(place_pos + PLACE_APPROACH_OFFSET, sp(T_PLACE_APPROACH),
                     name="place_approach")
            ph("place", "place_descend")
            goto_xyz(place_pos, sp(T_PLACE_DESCEND), name="place_descend")
            if held:
                data.eq_active[weld_eq[name]] = 0
            ph("place", "release")
            set_gripper(GRIPPER_OPEN, sp(T_RELEASE))

            # ===== RETURN: 후퇴 -> 자세 복구 -> 정면 복귀 (다음 물체 집으러) =====
            ph("return", "place_retreat")
            goto_xyz(place_pos + PLACE_RETREAT_OFFSET, sp(T_PLACE_RETREAT), name="retreat")
            ph("return", "recover")
            goto_home(sp(T_HOME_PLACE), keep_yaw=True)
            ph("return", "face_front")
            rotate_base_to(0.0, 0.1, sp(T_FACE_FRONT))

    state["cube"] = ""
    ph("idle", "idle")
    hold(sp(1.0))

    print("[result] 탑 결과:")
    for level, name in enumerate(CUBES[:len(obj_list)]):
        p = data.xpos[cube_bid[name]]
        want_z = CUBE_Z0 + level * CUBE_SIZE
        dxy = math.hypot(p[0] - px, p[1] - py)
        ok = "OK" if (dxy < 0.03 and abs(p[2] - want_z) < 0.012) else "FAIL"
        print("  %d단 %-11s (%+.3f, %+.3f, %.3f)  목표z=%.3f  xy오차=%.3f  %s"
              % (level + 1, name, p[0], p[1], p[2], want_z, dxy, ok))

    fields = (["t"] + ["pos%d" % i for i in range(1, 7)]
              + ["vin%d" % i for i in range(1, 7)]
              + ["temp%d" % i for i in range(1, 7)]
              + ["curr_mA", "vbus_V", "power_mW", "status", "tag"])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("[speed] x%.2f  최고 관절속도 = %.0f deg/s (실물 한계 273 deg/s)"
          % (speed, math.degrees(state["wmax"])))
    print("[done] %s  rows=%d  duration=%.1fs (%.1f Hz)"
          % (out_path, len(rows), state["t"], 1.0 / LOG_DT))

    if viewer is not None:
        while viewer.is_running():
            hold(0.05)
    return out_path


def main():
    p = argparse.ArgumentParser(description="armpi_final 3-큐브 픽앤스택 시뮬 데이터 로거")
    p.add_argument("--xml", default="armpi_final.xml")
    p.add_argument("--obj", nargs=2, type=float, action="append", metavar=("X", "Y"),
                   help="물체 위치 (m, world). 최대 3번 반복 지정")
    p.add_argument("--obj-yaw", type=float, action="append",
                   help="물체 회전각 (deg). --obj 순서대로")
    p.add_argument("--place", nargs=2, type=float, default=list(STACK_XY),
                   metavar=("X", "Y"), help="탑 쌓을 위치 (m). 기본 = 정면 기준 왼쪽 90도")
    p.add_argument("--outdir", default="./sim_data")
    p.add_argument("--tag", default="stack")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--speed", type=float, default=3.0,
                   help="동작 속도 배수 (1.0 = run_sorting_demo 원본 타이밍)")
    p.add_argument("--view", action="store_true", help="뷰어 실행(실시간)")
    p.add_argument("--cycles", type=int, default=1, help="탑 쌓기 반복 횟수 (기본=1)")
    a = p.parse_args()

    objs = [tuple(o) for o in (a.obj or DEFAULT_OBJ_XY)][:len(CUBES)]
    yaws = [math.radians(v) for v in (a.obj_yaw or [])]
    yaws += [0.0] * (len(objs) - len(yaws))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(a.outdir, "sim_%s_%s.csv" % (a.tag, stamp))
    run(a.xml, objs, a.place, out, obj_yaws=yaws, seed=a.seed,
        view=a.view, tag_prefix=a.tag, speed=a.speed, cycles=a.cycles)


if __name__ == "__main__":
    main()
