#!/usr/bin/env python3
"""
ArmPi FPV - 원본 object_sorting(sorting.py) 의 pick()/place() 동작 구조를 최대한 반영한
MuJoCo pick & stack 데모. 카메라/색상·AprilTag 인식은 사용하지 않고, obj_* 물체의 위치를
시뮬레이터에서 직접 읽어와 그 자리에서 집어 지정된 위치에 쌓는다.

이번 버전에서 실제 로봇에 맞춘 부분
-----------------------------------
- 액추에이터 kp/kv/forcerange: 실제 로봇과 연동해 구한 캘리브레이션 값(armpi_fpv_mujoco_kpkv).
- 접힌 대기(home) 자세: kpkv 버전의 <keyframe name="home"> 값
  (joint2=+30°, joint3=-78°, joint4=-100.8°) 을 그대로 사용. 예전처럼 "전부 0"(수직 신전)이
  아니라 실제로 접힌 모습이 된다.
- 링크 길이/서보 매핑은 Hiwonder 공식 저장소(armpi_fpv_kinematics/transform.py)로 교차검증됨
  (base_link=0.064605, link1=0.10048, link2=0.094714, link3+tool=0.05071+0.1126).
- 서보<->관절 대응: 서보6=joint1(베이스), 5=joint2, 4=joint3, 3=joint4, 2=joint5, 1=그리퍼.

원본 pick()/place() 구조
------------------------
접근점(approach) -> 목표점(target) -> 그립/해제 -> 후퇴점(retreat) -> 대기(home) 복귀.
접근/후퇴 오프셋도 원본 move() 상수 그대로: pick 접근(y=-0.01,z=+0.02)/후퇴(z=+0.04),
place 접근(z=+0.02)/후퇴(z=+0.04).

근사한 부분
-----------
- IK: 원본 armpi_fpv_kinematics 는 컴파일된 .so(소스 비공개)라, 동일한 기구학 체인(이 MJCF)에
  대해 직접 유도한 해석적 IK를 쓴다. 링크 길이가 동일하므로 위치는 정확히 일치.
- 그립: 이 MJCF 손가락 mesh(convex hull)는 접촉이 부실해 마찰만으로 물체를 들지 못한다
  (무조코 mesh 그리퍼의 알려진 한계). 그래서 닫히는 순간 잡은 물체를 gripper_base 에 weld 로
  붙였다가 놓을 때 해제한다(그리퍼 자체는 실제처럼 위치제어로 닫힘). => 파지력 데이터가 필요하면
  이 부분은 접촉 튜닝으로 대체해야 함.
"""

import csv
import math
import time
import argparse
import contextlib
import numpy as np
import mujoco
import mujoco.viewer

from perception import OverheadDetector

MODEL_PATH = "sorting_scene.xml"

# --- MuJoCo 관절각(rad) -> 실제 Hiwonder 서보 pulse(0~1000) 변환 ---
# 기준점 = home 자세의 서보 실측값(initMove), 스케일 = 1000pulse / 240deg.
# joint2,3,4 는 Hiwonder transform.py 의 pulse<->angle 매핑과 교차검증됨.
# joint1,5 는 회전 방향 부호를 (+)로 가정한 값 -> 실제 서보 로그가 생기면 slope 부호 확정 필요.
# (servo_id, home_pulse, home_deg, slope_pulse_per_deg)
SERVO_MAP = {
    "joint1": (6, 500, 0.0, +4.16667),     # 방향 부호 가정
    "joint2": (5, 625, 30.0, +4.16667),    # 검증됨
    "joint3": (4, 825, -78.0, -4.16667),   # 검증됨
    "joint4": (3, 80, -100.8, +4.16667),   # 검증됨
    "joint5": (2, 500, 0.0, +4.16667),     # 방향 부호 가정
}


def angle_to_pulse(joint_name, angle_rad):
    sid, p0, d0, slope = SERVO_MAP[joint_name]
    p = p0 + slope * (math.degrees(angle_rad) - d0)
    return sid, max(0.0, min(1000.0, p))

# ---- 기구학 파라미터 (armpi_fpv.xml body pos = Hiwonder transform.py 와 일치 확인) ----
L2 = 0.10048       # joint2 -> joint3   (transform.link1)
L3 = 0.094714      # joint3 -> joint4   (transform.link2)
L4 = 0.05071 + 0.1126  # joint4 -> grasping_frame (transform.link3 + tool_link)
SHOULDER_Z = 0.028505 + 0.0361  # joint2 피벗 월드 z (transform.base_link=0.064605)
REACH_MAX = L2 + L3
REACH_MIN = abs(L2 - L3)
ELBOW_SIGN = -1.0

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4"]
WRIST_ACTUATOR = "m_joint5"
GRIPPER_ACTUATOR = "m_gripper"
EE_BODY = "grasping_frame"
GRIPPER_BODY = "gripper_base"

# 접힌 대기(home) 자세 - kpkv keyframe 과 동일 (joint1..5)
HOME_Q = np.array([0.0, 0.523599, -1.36136, -1.75929, 0.0])

# 그리퍼 위치제어 목표각(rad). 열림≈-2.0944(홈), 닫힘은 30mm 물체 표면에 살짝 닿는 정도
GRIPPER_OPEN = -2.0944
GRIPPER_CLOSE = -0.3

# 놓는 위치: 로봇 정면(+y)을 바라볼 때 왼쪽 90도 = -x 방향. joint1 가동범위(±2.09) 안.
STACK_XY = (-0.15, 0.0)
GRASP_DIST = 0.05           # 그립 시 이 반경 안의 물체를 weld 로 잡는다

# --- 동작 타이밍(초): 실제 로봇 관찰값에 맞춤 ---
# 시작->집기 ~9초
T_BASE_AIM = 1.5        # 물체 방향으로 베이스 회전
T_APPROACH = 2.6        # 물체 위 호버로 접근
T_DESCEND = 2.0         # 물체까지 하강
T_ALIGN = 0.8          # 집기 직전 그리퍼 정렬
T_CLOSE = 1.0          # 그리퍼 닫기(집기)
# 들어올려 중앙 복귀 ~3초
T_LIFT = 1.0           # 들어올리기
T_HOME_PICK = 2.0      # home 자세 + 정면(중앙) 복귀
# 놓을 방향(왼쪽 90도)으로 회전 ~1.5초
T_BASE_PLACE = 1.5
# 굽혀 내려놓기 ~4초
T_PLACE_APPROACH = 1.8
T_PLACE_DESCEND = 1.5
T_RELEASE = 0.7
# 자세 복구 + 정면 복귀 ~4초
T_PLACE_RETREAT = 1.0
T_HOME_PLACE = 1.5
T_FACE_FRONT = 1.5

# 원본 move() 의 접근/후퇴 오프셋 (world x,y,z)
PICK_APPROACH_OFFSET = np.array([0.0, -0.01, 0.02])
PICK_RETREAT_OFFSET = np.array([0.0, 0.0, 0.04])
PLACE_APPROACH_OFFSET = np.array([0.0, 0.0, 0.02])
PLACE_RETREAT_OFFSET = np.array([0.0, 0.0, 0.04])


# joint2,3,4 가동범위(rad) - armpi_fpv.xml 과 동일. 피치 탐색에서 한계 위반 해를 걸러낸다.
J2_LIM, J3_LIM, J4_LIM = (-1.57, 1.57), (-2.09, 2.09), (-2.09, 2.09)


def _limit_violation(q2, q3, q4):
    return max(0.0, J2_LIM[0] - q2, q2 - J2_LIM[1],
               J3_LIM[0] - q3, q3 - J3_LIM[1],
               J4_LIM[0] - q4, q4 - J4_LIM[1])


def ik_position(x, y, z, elbow_sign=ELBOW_SIGN, margin=0.003, n_search=240):
    """해석적 IK: joint1(요) + joint2,3,4(수직면 3관절) -> grasping_frame 이 (x,y,z) 에 오도록.
    피치각을 '수직 아래(-180deg)'부터 탐색하되, 팔 도달 가능 + 관절 한계까지 만족하는
    첫 해(가장 아래를 향하는 유효해)를 쓴다. 유효해가 없으면 한계 위반이 가장 작은 해."""
    q1 = math.atan2(-x, y)
    rho = math.hypot(x, y)
    h = z - SHOULDER_Z
    best = None  # (violation, q) 폴백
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
            return q
        if best is None or viol < best[0]:
            best = (viol, q)
    if best is not None:
        return best[1]
    # 완전 도달 불가: 수직 아래 자세로 폴백
    theta4 = -math.pi / 2
    Xc = h - L4 * math.cos(theta4)
    Yc = -(rho + L4 * math.sin(theta4))
    cosb = max(-1.0, min(1.0, (Xc * Xc + Yc * Yc - L2 * L2 - L3 * L3) / (2 * L2 * L3)))
    q3 = elbow_sign * math.acos(cosb)
    q2 = math.atan2(Yc, Xc) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))
    return np.array([q1, q2, q3, theta4 - (q2 + q3)])


def relative_pose(model, data, parent_bid, child_bid):
    """child 강체의 pose 를 parent 강체 프레임 기준으로 (pos3, quat4) 반환."""
    p_par = data.xpos[parent_bid].copy()
    R_par = data.xmat[parent_bid].reshape(3, 3).copy()
    q_par = np.zeros(4); mujoco.mju_mat2Quat(q_par, R_par.flatten())
    p_ch = data.xpos[child_bid].copy()
    q_ch = np.zeros(4); mujoco.mju_mat2Quat(q_ch, data.xmat[child_bid].copy())
    rel_pos = R_par.T @ (p_ch - p_par)
    q_par_inv = np.zeros(4); mujoco.mju_negQuat(q_par_inv, q_par)
    rel_quat = np.zeros(4); mujoco.mju_mulQuat(rel_quat, q_par_inv, q_ch)
    return rel_pos, rel_quat


def main(headless=False, csv_path="sorting_data.csv", log_every=10):
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)   # 접힌 home 자세 + 물체 초기 위치
    mujoco.mj_forward(model, data)

    arm_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"m_{j}") for j in ARM_JOINTS]
    wrist_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, WRIST_ACTUATOR)
    grip_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR)
    gripper_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, GRIPPER_BODY)
    ee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY)

    # 로깅용 관절 id / 액추에이터 id
    jname_all = ["joint1", "joint2", "joint3", "joint4", "joint5"]
    jid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jname_all + ["r_joint"]}
    jact = {"joint1": arm_act[0], "joint2": arm_act[1], "joint3": arm_act[2],
            "joint4": arm_act[3], "joint5": wrist_act}

    # 물체별 body id 와 대응 weld equality id
    object_names = sorted(model.body(i).name for i in range(model.nbody)
                          if model.body(i).name.startswith("obj_"))
    obj_bid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in object_names}
    weld_eqid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"hold_{n}") for n in object_names}

    detector = OverheadDetector(model)   # 오버헤드 카메라 물체 검출기(색상 미사용, 깊이 기반)

    log_rows = []
    phase = ["init"]          # 현재 동작 단계 라벨(로그에 기록)
    counter = [0]

    def record():
        row = {"t": round(data.time, 4), "phase": phase[0]}
        for jn in jname_all:
            qadr = model.jnt_qposadr[jid[jn]]
            vadr = model.jnt_dofadr[jid[jn]]
            ang = float(data.qpos[qadr])
            sid, pulse = angle_to_pulse(jn, ang)
            row[f"{jn}_rad"] = round(ang, 6)
            row[f"{jn}_deg"] = round(math.degrees(ang), 3)
            row[f"{jn}_servo{sid}_pulse"] = round(pulse, 1)
            row[f"{jn}_vel"] = round(float(data.qvel[vadr]), 6)
            row[f"{jn}_torque_Nm"] = round(float(data.actuator_force[jact[jn]]), 6)
        # 그리퍼(r_joint = servo1)
        rq = model.jnt_qposadr[jid["r_joint"]]
        rang = float(data.qpos[rq])
        row["gripper_rad"] = round(rang, 6)
        row["gripper_torque_Nm"] = round(float(data.actuator_force[grip_act]), 6)
        row["gripper_servo1_pulse"] = round(max(0.0, min(1000.0, 200.6 * rang + 620.2)), 1)
        ee = data.xpos[ee_bid]
        row["ee_x"] = round(float(ee[0]), 5)
        row["ee_y"] = round(float(ee[1]), 5)
        row["ee_z"] = round(float(ee[2]), 5)
        log_rows.append(row)

    viewer_cm = (contextlib.nullcontext(None) if headless
                 else mujoco.viewer.launch_passive(model, data))
    with viewer_cm as viewer:

        def sim_step():
            mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()
                time.sleep(model.opt.timestep)
            counter[0] += 1
            if counter[0] % log_every == 0:
                record()

        def step(n):
            for _ in range(n):
                sim_step()

        def move_arm(target_q4, duration, wrist=0.0):
            """joint1~4(+손목 joint5) 를 target 으로 duration(초) 선형보간 이동."""
            start_q = np.array([data.ctrl[a] for a in arm_act])
            start_w = data.ctrl[wrist_act]
            n = max(1, int(duration / model.opt.timestep))
            for i in range(1, n + 1):
                a = i / n
                q = start_q + (target_q4 - start_q) * a
                for act, v in zip(arm_act, q):
                    data.ctrl[act] = v
                data.ctrl[wrist_act] = start_w + (wrist - start_w) * a
                sim_step()

        def goto_xyz(pos, duration, wrist=0.0):
            move_arm(ik_position(*pos), duration, wrist=wrist)

        def align_wrist(wrist, duration):
            """팔(joint1~4)은 그대로 두고 손목(joint5)만 회전 — 집기 직전 그리퍼 정렬용."""
            q = np.array([data.ctrl[a] for a in arm_act])
            move_arm(q, duration, wrist=wrist)

        def goto_home(duration, keep_yaw=True):
            q = HOME_Q[:4].copy()
            if keep_yaw:
                q[0] = data.ctrl[arm_act[0]]
            move_arm(q, duration, wrist=HOME_Q[4])

        def rotate_base_to(x, y, duration):
            q = np.array([data.ctrl[a] for a in arm_act])
            q[0] = math.atan2(-x, y)
            move_arm(q, duration, wrist=data.ctrl[wrist_act])

        def set_gripper(value, duration):
            data.ctrl[grip_act] = value
            step(max(1, int(duration / model.opt.timestep)))

        def weld_grasp():
            """그리퍼 TCP(grasping_frame) 근처의 물체를 gripper_base 에 weld 로 부착."""
            ee_pos = data.xpos[ee_bid]
            nearest, best = None, GRASP_DIST
            for n, bid in obj_bid.items():
                dist = np.linalg.norm(data.xpos[bid] - ee_pos)
                if dist < best:
                    nearest, best = n, dist
            if nearest is None:
                return None
            eqid = weld_eqid[nearest]
            rel_pos, rel_quat = relative_pose(model, data, gripper_bid, obj_bid[nearest])
            model.eq_data[eqid][3:6] = rel_pos      # 현재 상대 pose 로 고정 -> snap 방지
            model.eq_data[eqid][6:10] = rel_quat
            data.eq_active[eqid] = 1
            return nearest

        def weld_release(name):
            if name is not None:
                data.eq_active[weld_eqid[name]] = 0

        # ---- 0) 시작: 접힌 home 자세로 정착 (그리퍼 열림) ----
        phase[0] = "startup"
        set_gripper(GRIPPER_OPEN, 0.2)
        step(300)

        # ---- 1) 오버헤드 카메라로 물체 검출 (위치 x,y,z + 회전각 yaw), 색상 인식 없음 ----
        detections = detector.detect(data)
        print(f"검출된 물체 {len(detections)}개:")
        for i, o in enumerate(detections):
            print(f"  [{i}] x={o['x']:+.3f} y={o['y']:+.3f} z_top={o['z']:+.3f} "
                  f"yaw={math.degrees(o['yaw']):+.1f}deg area={o['area']}")

        stack_x, stack_y = STACK_XY
        stack_top_z = 0.0

        for idx, o in enumerate(detections):
            gx, gy, yaw = o["x"], o["y"], o["yaw"]
            half_h = max(o["z"] / 2.0, 0.014)          # 윗면 z_top -> 반높이(중심) 추정
            grasp_pos = np.array([gx, gy, half_h])
            theta1 = math.atan2(-gx, gy)
            # 그리퍼를 물체 회전각에 정렬(θ5=θ1-φ). 단 그리퍼는 180도, 정사각형 물체는 90도 대칭이라
            # θ5 에 ±90도를 더/빼도 동일하게 잡히므로, -45~45도로 정규화해 항상 최단각으로 돌린다.
            theta5 = (theta1 - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
            tag = f"obj{idx}"
            print(f"[pick] xy=({gx:+.3f},{gy:+.3f}) yaw={math.degrees(yaw):+.1f}deg -> joint5={theta5:+.2f}rad")

            # ===== PICK (시작->집기 ~9초): 베이스 조준 -> 접근 -> 하강 -> 집기직전 정렬 -> 닫기 =====
            phase[0] = f"{tag}_aim"
            rotate_base_to(gx, gy, T_BASE_AIM)
            set_gripper(GRIPPER_OPEN, 0.1)
            phase[0] = f"{tag}_approach"
            goto_xyz(grasp_pos + PICK_APPROACH_OFFSET, T_APPROACH)  # 접근(정렬 X, 손목 0)
            phase[0] = f"{tag}_descend"
            goto_xyz(grasp_pos, T_DESCEND)                          # 물체까지 하강(정렬 X, 그리퍼 열림)
            step(120)                        # 팔이 목표점에 안착
            phase[0] = f"{tag}_align"
            align_wrist(theta5, T_ALIGN)      # 집기 직전, 열린 그리퍼를 물체 회전각에 정렬
            step(50)
            phase[0] = f"{tag}_grip"
            set_gripper(GRIPPER_CLOSE, T_CLOSE)  # 더 내리지 않고 그리퍼만 닫아 집기
            held = weld_grasp()              # 닿아서 잡은 뒤에 부착

            # ===== 들어올려 중앙(정면) 복귀 ~3초 =====
            phase[0] = f"{tag}_lift"
            goto_xyz(grasp_pos + PICK_RETREAT_OFFSET, T_LIFT, wrist=theta5)
            phase[0] = f"{tag}_home"
            goto_home(T_HOME_PICK, keep_yaw=False)   # home 자세 + 정면 복귀

            # ===== 놓을 방향(왼쪽 90도)으로 베이스 회전 ~1.5초 =====
            phase[0] = f"{tag}_rotate_place"
            rotate_base_to(stack_x, stack_y, T_BASE_PLACE)

            # ===== 굽혀 내려놓기 ~4초 =====
            place_z = stack_top_z + half_h
            place_xyz = np.array([stack_x, stack_y, place_z])
            phase[0] = f"{tag}_place_approach"
            goto_xyz(place_xyz + PLACE_APPROACH_OFFSET, T_PLACE_APPROACH)
            phase[0] = f"{tag}_place_descend"
            goto_xyz(place_xyz, T_PLACE_DESCEND)
            weld_release(held)
            phase[0] = f"{tag}_release"
            set_gripper(GRIPPER_OPEN, T_RELEASE)

            # ===== 자세 복구 + 정면 복귀 ~4초 =====
            phase[0] = f"{tag}_retreat"
            goto_xyz(place_xyz + PLACE_RETREAT_OFFSET, T_PLACE_RETREAT)
            phase[0] = f"{tag}_recover"
            goto_home(T_HOME_PLACE, keep_yaw=True)   # 자세(팔) 복구
            phase[0] = f"{tag}_face_front"
            rotate_base_to(0.0, 0.1, T_FACE_FRONT)   # 정면으로 베이스 복귀

            stack_top_z += 2 * half_h

        # ---- 데이터 저장 ----
        if log_rows:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
                writer.writeheader()
                writer.writerows(log_rows)
            print(f"데이터 {len(log_rows)}행을 {csv_path} 에 저장했습니다 "
                  f"(약 {1.0 / (model.opt.timestep * log_every):.0f}Hz).")

        if viewer is not None:
            print("모든 물체를 쌓았습니다. 창을 닫으면 종료됩니다.")
            while viewer.is_running():
                step(50)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ArmPi FPV pick&stack 데모 + 데이터 로깅")
    ap.add_argument("--headless", action="store_true", help="뷰어 없이 빠르게 실행(데이터 추출용)")
    ap.add_argument("--csv", default="sorting_data.csv", help="저장할 CSV 경로")
    ap.add_argument("--log-every", type=int, default=10, help="N 스텝마다 1행 기록(기본 10=50Hz)")
    args = ap.parse_args()
    main(headless=args.headless, csv_path=args.csv, log_every=args.log_every)
