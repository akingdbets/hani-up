#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
armpi_sim_logger.py  (rev.2 — Hiwonder object_sorting 궤적 정합판)
═══════════════════════════════════════════════════════════════════════
ARMPi-FPV MuJoCo 시뮬레이션 → 실물 서보 CSV 포맷 데이터 추출기

출력 포맷은 ke_servo6_*.csv 와 100% 동일:
    t, pos1..pos6, vin1..vin6, temp1..temp6,
    curr_mA, vbus_V, power_mW, status, tag

궤적은 Hiwonder object_sorting.py 의 픽앤플레이스 시퀀스를 그대로 따르되
비전/PID/AprilTag 부분만 고정 목표점으로 치환했다. 단계 구성·이동시간·
그리퍼 개폐 카운트는 순정 코드값 그대로.

물리 체인 (실측 상수 기반):
    MuJoCo 관절토크 τ, 각속도 ω
      → I_motor = |τ|/Kt + I0(ω)
      → V_drive = Ke·ω + I_motor·R_motor       (전압 클램핑)
      → D = V_drive / V_bus                     (PWM 듀티)
      → I_bus = D · I_motor                     (버스 전류 ≠ 모터 전류)
      → P_loss = I_motor²·R_motor
      → C_th·dT/dt = P_loss − (T−T_amb)/R_th
      → vin_i = V_batt − R_BUS·I_total − R_wire_i·ΔI_bus_i + offset_i

Usage:
    python armpi_sim_logger.py --xml armpi_final.xml --dump-traj
    python armpi_sim_logger.py --xml armpi_final.xml --scenario normal \
           --cycles 5 --baseline-csv ke_servo6_20260731_150509.csv
    python armpi_sim_logger.py --xml armpi_final.xml --all --cycles 5
"""

import argparse
import csv
import os
import time

import numpy as np
import mujoco

# ═══════════════════════════════════════════════════════════════════════
# 1. 서보 ↔ 관절 매핑  [Hiwonder initMove 로 검증 완료]
# ═══════════════════════════════════════════════════════════════════════
#   initMove: (1,200) (2,500) (3,80) (4,825) (5,625) (6,500)
#   keyframe: j1=0  j2=+30°  j3=-78°  j4=-100.8°  j5=0
#     servo5 = 500 + 30/0.24       = 625  → joint2, sign +1  ✓
#     servo4 = 500 - (-78)/0.24    = 825  → joint3, sign -1  ✓
#     servo3 = 500 + (-100.8)/0.24 =  80  → joint4, sign +1  ✓
#     servo6 = 500                        → joint1, sign 미확정(아래 주석)
# ═══════════════════════════════════════════════════════════════════════
SERVO_JOINT_MAP = {
    1: dict(joint="r_joint", actuator="m_r_joint", model="HTS-16L"),  # 그리퍼
    2: dict(joint="joint5",  actuator="m_joint5", model="LX-15D"),    # 손목 회전
    3: dict(joint="joint4",  actuator="m_joint4", model="LX-15D"),    # 손목 피치
    4: dict(joint="joint3",  actuator="m_joint3", model="LX-15D"),    # 팔꿈치
    5: dict(joint="joint2",  actuator="m_joint2", model="LX-225"),    # 어깨
    6: dict(joint="joint1",  actuator="m_joint1", model="LX-15D"),    # 베이스
}

DEG_PER_COUNT = 0.24        # F = 1000/240, 순정 코드와 동일
COUNT_MIN, COUNT_MAX = 0, 1000

# servo_id: (count @ joint=0, sign)
#   ★ servo6(joint1) sign 만 미확정. 순정 코드의
#     rotation_angle = 240*(x_dis-500)/1000 ; X = -Y*tan(rotation_angle)
#     에서 X 축 방향이 MuJoCo x 와 같은지 반대인지 확정 불가.
#     실물에서 베이스를 한쪽으로 돌려 카운트 증감을 보고 확정할 것.
#     (부호만 뒤집히므로 나중에 후처리 교정도 가능)
COUNT_CALIB = {
    2: (500, +1),
    3: (500, +1),
    4: (500, -1),
    5: (500, +1),
    6: (500, -1),
}

# 그리퍼(servo1)는 4절 링크라 0.24°/count 가 성립하지 않음 → 2점 앵커 선형보간.
#   200 = pre_grasp_posture(열림) ↔ XML ctrl 0.0873 rad  (검증됨)
#   560 = grasp_posture(30 mm 큐브) → 라디안값은 추정. 시뮬에서 큐브가
#         미끄러지면 -0.62 쪽, 밀려나면 -0.48 쪽으로 조정할 것.
GRIP_ANCHORS = [(200, 0.0873), (560, -0.55)]

COUNTS_INIT = {1: 200, 2: 500, 3: 80, 4: 825, 5: 625, 6: 500}   # initMove

GRIP_OPEN = 200             # pre_grasp_posture
GRIP_CLOSE = 530            # grasp_posture
GRIP_PRE = GRIP_CLOSE - 80  # 480, 2단 파지 1단계
GRIP_REL = 540              # places.pre_grasp_posture - 20


# ═══════════════════════════════════════════════════════════════════════
# 2. 서보 물리 상수 (실측값)
# ═══════════════════════════════════════════════════════════════════════
SERVO_SPECS = {
    "LX-15D": dict(R_motor=2.40, Ke=1.55, Kt=0.96, I0=0.386,
                   R_th=15.1, C_th=28.1, thermal_valid=True),
    "LX-225": dict(R_motor=1.50, Ke=1.41, Kt=0.91, I0=0.536,
                   R_th=22.0, C_th=21.0, thermal_valid=True),
    # HTS-16L: 펌웨어 anti-blocking 으로 고정상수 모델이 성립하지 않음.
    #          LX-15D 값 차용 — temp1/vin1 은 참고용으로만 볼 것.
    "HTS-16L": dict(R_motor=2.40, Ke=1.55, Kt=0.96, I0=0.386,
                    R_th=15.1, C_th=28.1, thermal_valid=False,
                    I_stall_max=0.15),
}

I0_STATIC_FRAC = 0.45                # I0 중 속도 무관 성분 비율
OMEGA_NOLOAD = np.deg2rad(273.0)     # 실측 최대속도 273 deg/s
KT_SCALE = 1.0          # <<< 추가: 전역 토크→전류 보정. 1.0 = 원본

# ── 전원/배선 (ke_servo6 회귀: vbus = 7.703 − 0.318·I) ────────────────
V_BATT_NOMINAL = 7.703
R_BUS = 0.318
R_WIRE = {1: 0.59, 2: 0.48, 3: 0.43, 4: 0.28, 5: 0.290, 6: 0.201}
VIN_ADC_TAU = 0.30          # s   서보 vin 판독 1차 지연
VIN_ADC_LSB = 2             # mV  실측 최소 계단

BASELINE = dict(
    temp={1: 50.0, 2: 43.0, 3: 39.0, 4: 45.0, 5: 48.0, 6: 38.0},
    vin_offset={1: -0.264, 2: -0.180, 3: -0.186,
                4: -0.196, 5: -0.232, 6: -0.169},
    idle_curr_mA=485.5,
)

K_ADC_INFLATE = 12.0        # °C @ 스톨 — 뻥튀기 정량화 후 갱신
I_STALL_REF = 1.7           # A

P_AUX_A = 0.30              # A  RPi5 + 확장보드 + 카메라 상시 부하

LOG_DT = 0.1            # s  실측 CSV 평균 주기 (≈10.0 Hz)
NOISE = dict(pos_count=0.6, vin_mV=4.0, curr_mA=6.0, vbus_V=0.004)


# ═══════════════════════════════════════════════════════════════════════
# 3. 작업 좌표 (MuJoCo world, forward = +y)
# ═══════════════════════════════════════════════════════════════════════
# ⚠ XML 원본 큐브는 y=-0.15 (팔 뒤쪽)라 joint1 ±120° 로 도달 불가.
#   기본적으로 아래 위치로 재배치. --keep-cubes 로 원위치 유지 가능.
#   반경 0.13 m 이내여야 retreat(z=0.058)까지 수직 그리퍼로 도달 가능.
#   (팔 최대 도달 반경은 어깨 기준 L2+L3=0.195 m 이고, TCP 가 link5 아래
#    0.104 m 에 있어 수직 파지 시 실효 반경이 크게 줄어든다 — --dump-traj 로 확인)
CUBE_POS = {
    "red":   (-0.055, 0.118),
    "green": (0.000, 0.130),
    "blue":  (0.055, 0.118),
}
# 순정 place_position 의 배치(측면 3분할)를 도달 가능 반경으로 축소
PLACE_POS = {
    "red":   (0.050, 0.120),
    "green": (0.000, 0.130),
    "blue":  (-0.050, 0.120),
}
GRASP_Z = 0.018        # m  파지 시 TCP 높이
APPROACH_DZ = 0.02     # 순정 grasp_approach.z
RETREAT_DZ = 0.035     # 순정 0.04 → 도달범위 여유 위해 소폭 축소
TILT_DEG = 5.0         # 순정 rotation.r = -175° → 수직에서 5°


# ═══════════════════════════════════════════════════════════════════════
# 4. 고장 시나리오
# ═══════════════════════════════════════════════════════════════════════
SCENARIOS = {
    "normal": dict(label=0, desc="정상 구동"),

    "friction_j3": dict(label=1, desc="관절3 마찰 증가(베어링 마모)",
                        joint_frictionloss={"joint3": 0.35}),
    "friction_j2": dict(label=1, desc="관절2 마찰 증가",
                        joint_frictionloss={"joint2": 0.40}),
    "damping_j4":  dict(label=1, desc="관절4 감쇠 증가(윤활 저하)",
                        joint_damping={"joint4": 0.90}),
    "backlash":    dict(label=1, desc="그리퍼 백래시 증가",
                        joint_frictionloss={"l_joint": 0.05, "r_joint": 0.05}),

    "coil_degrade_s5": dict(label=1, desc="서보5 권선저항 상승(층간단락 전조)",
                            servo_R_scale={5: 1.45}),
    "cooling_fail_s5": dict(label=1, desc="서보5 방열 악화(R_th 상승)",
                            servo_Rth_scale={5: 1.8}),
    "torque_loss_s4":  dict(label=1, desc="서보4 자속 감소(Kt 저하)",
                            servo_Kt_scale={4: 0.72}),

    "gain_drop_s5": dict(label=1, desc="서보5 게인 저하(제어 열화)",
                         actuator_kp_scale={"m_joint2": 0.55}),
    "overload":     dict(label=1, desc="과부하 페이로드(3배 질량)",
                         payload_scale=3.0),
    "stall_j2":     dict(label=1, desc="관절2 기계적 구속(모터 블락)",
                         stall={"joint2": (12.0, 4.0)}),
    "supply_sag":   dict(label=1, desc="전원 불안정(내부저항 3배)",
                         batt_sag_scale=3.0),
}


# ═══════════════════════════════════════════════════════════════════════
# 5. 카운트 변환
# ═══════════════════════════════════════════════════════════════════════
def grip_count_to_rad(count):
    (c0, q0), (c1, q1) = GRIP_ANCHORS
    return q0 + (q1 - q0) * (count - c0) / (c1 - c0)


def grip_rad_to_count(q):
    (c0, q0), (c1, q1) = GRIP_ANCHORS
    c = c0 + (c1 - c0) * (q - q0) / (q1 - q0)
    return int(np.clip(round(c), COUNT_MIN, COUNT_MAX))


def rad_to_count(servo_id, q_rad):
    if servo_id == 1:
        return grip_rad_to_count(q_rad)
    center, sign = COUNT_CALIB[servo_id]
    c = center + sign * (np.rad2deg(q_rad) / DEG_PER_COUNT)
    return int(np.clip(round(c), COUNT_MIN, COUNT_MAX))


def count_to_rad(servo_id, count):
    if servo_id == 1:
        return grip_count_to_rad(count)
    center, sign = COUNT_CALIB[servo_id]
    return np.deg2rad((count - center) * DEG_PER_COUNT / sign)


# ═══════════════════════════════════════════════════════════════════════
# 6. 전기-열 모델
# ═══════════════════════════════════════════════════════════════════════
class ServoElectroThermal:
    def __init__(self, servo_id, model_name, T_init, mods=None):
        s = dict(SERVO_SPECS[model_name])
        mods = mods or {}
        s["R_motor"] *= mods.get("servo_R_scale", {}).get(servo_id, 1.0)
        s["R_th"] *= mods.get("servo_Rth_scale", {}).get(servo_id, 1.0)
        s["Kt"] *= KT_SCALE * mods.get("servo_Kt_scale", {}).get(servo_id, 1.0)

        self.id, self.spec = servo_id, s
        self.R_wire = R_WIRE[servo_id]

        # idle 손실이 이미 반영된 상태에서 출발하도록 주변온도를 역산
        P_idle = (s["I0"] * I0_STATIC_FRAC) ** 2 * s["R_motor"]
        self.T_amb = T_init - s["R_th"] * P_idle
        self.T = float(T_init)

        self.I_motor = self.I_bus = self.duty = 0.0
        self.I_bus_ref = None
        self.vin_filt = None

    def step(self, tau, omega, v_bus, dt):
        s = self.spec
        i_load = abs(tau) / s["Kt"]
        cap = s.get("I_stall_max")                          # <<< 추가
        if cap is not None:                                 # <<< 추가
            i_load = min(i_load, cap)                       # <<< 추가
        i_idle = s["I0"] * (I0_STATIC_FRAC + (1 - I0_STATIC_FRAC)
                            * min(1.0, abs(omega) / OMEGA_NOLOAD))
        self.I_motor = i_load + i_idle

        v_drive = min(abs(s["Ke"] * omega) + self.I_motor * s["R_motor"], v_bus)
        self.duty = float(np.clip(v_drive / max(v_bus, 1e-6), 0.0, 1.0))
        self.I_bus = self.duty * self.I_motor

        P_loss = self.I_motor ** 2 * s["R_motor"]
        self.T += (P_loss - (self.T - self.T_amb) / s["R_th"]) / s["C_th"] * dt

        if self.I_bus_ref is None:
            self.I_bus_ref = self.I_bus
        return self.I_motor, self.I_bus

    def read_vin(self, v_batt, I_total, offset, dt):
        """공통 버스 강하 + 자기 분기 강하의 '편차분' + ADC 오프셋.

        분기항을 편차로 잡아야 idle 에서 공통항과 이중 계산되지 않고,
        단일 서보 고장이 그 서보 vin 에만 국소적으로 나타난다.
        """
        v = (v_batt - R_BUS * I_total
             - self.R_wire * (self.I_bus - (self.I_bus_ref or 0.0)) + offset)
        if self.vin_filt is None:
            self.vin_filt = v
        self.vin_filt += dt / (VIN_ADC_TAU + dt) * (v - self.vin_filt)
        return self.vin_filt

    def read_temp(self):
        # inflate = K_ADC_INFLATE * min(1.0, self.I_motor / I_STALL_REF) ** 2
        return self.T # + inflate


# ═══════════════════════════════════════════════════════════════════════
# 7. IK — joint1~4 (위치 3 + 접근축 정렬), Gauss-Newton
# ═══════════════════════════════════════════════════════════════════════
class ArmIK:
    def __init__(self, model, data):
        self.m, self.d = model, data
        self.bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link5")
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")
                for i in range(1, 5)]
        self.qadr = [model.jnt_qposadr[j] for j in jids]
        self.lim = [model.jnt_range[j] for j in jids]
        self.tcp_local = self._measure_tcp()

    def _measure_tcp(self):
        """현재 자세에서 touch_l/touch_r 중점을 link5 로컬 좌표로 환산."""
        mujoco.mj_forward(self.m, self.d)
        p = [self.d.site_xpos[
            mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, s)].copy()
            for s in ("touch_l", "touch_r")]
        tcp = (p[0] + p[1]) / 2
        R = self.d.xmat[self.bid].reshape(3, 3)
        return R.T @ (tcp - self.d.xpos[self.bid])

    def fk(self, q4):
        qsave = self.d.qpos.copy()
        for a, v in zip(self.qadr, q4):
            self.d.qpos[a] = v
        mujoco.mj_kinematics(self.m, self.d)
        R = self.d.xmat[self.bid].reshape(3, 3)
        pos = self.d.xpos[self.bid] + R @ self.tcp_local
        axis = R @ np.array([0.0, 0.0, 1.0])       # 그리퍼 접근축
        self.d.qpos[:] = qsave
        mujoco.mj_kinematics(self.m, self.d)
        return pos.copy(), axis.copy()

    def residual(self, q4, target, axis_t, w=0.08):
        pos, axis = self.fk(q4)
        return np.concatenate([pos - target, w * (axis - axis_t)])

    def solve_multi(self, target, axis_t, seeds, tol=2e-4):
        """여러 초기값에서 풀고 최선을 채택 (국소최소 회피)."""
        best_q, best_e = None, np.inf
        for s0 in seeds:
            q, e = self.solve(target, axis_t, s0, tol=tol)
            if e < best_e:
                best_q, best_e = q, e
            if best_e < tol:
                break
        return best_q, best_e

    def solve(self, target, axis_t, q0, iters=200, tol=2e-4):
        q = np.array(q0, dtype=float)
        for _ in range(iters):
            r = self.residual(q, target, axis_t)
            if np.linalg.norm(r[:3]) < tol:
                break
            J = np.zeros((len(r), 4))
            for k in range(4):
                dq = np.zeros(4)
                dq[k] = 1e-5
                J[:, k] = (self.residual(q + dq, target, axis_t) - r) / 1e-5
            step = np.linalg.solve(J.T @ J + 1e-4 * np.eye(4), -J.T @ r)
            q = q + np.clip(step, -0.25, 0.25)
            for k in range(4):
                q[k] = float(np.clip(q[k], self.lim[k][0], self.lim[k][1]))
        return q, float(np.linalg.norm(self.residual(q, target, axis_t)[:3]))


# ═══════════════════════════════════════════════════════════════════════
# 8. Hiwonder 시퀀스 → 웨이포인트
#    (phase, q[5], grip_rad, move_t, hold_t)
#    move_t/hold_t 는 순정 set_servos(time) / rospy.sleep 값 그대로
# ═══════════════════════════════════════════════════════════════════════
Q_INIT = np.array([count_to_rad(6, COUNTS_INIT[6]),
                   count_to_rad(5, COUNTS_INIT[5]),
                   count_to_rad(4, COUNTS_INIT[4]),
                   count_to_rad(3, COUNTS_INIT[3]),
                   count_to_rad(2, COUNTS_INIT[2])])


def approach_axis(tilt_deg, yaw):
    """수직에서 tilt 만큼 기울인 하향 접근축 (yaw 평면 안)."""
    t = np.deg2rad(tilt_deg)
    return np.array([np.sin(t) * np.sin(yaw), np.sin(t) * np.cos(yaw), -np.cos(t)])


def build_sequence(ik, cubes, places, verbose=False):
    wps = []

    def add(phase, q4, j5, grip, mt, ht):
        wps.append((phase, np.array([q4[0], q4[1], q4[2], q4[3], j5]),
                    grip, mt, ht))

    g_open = grip_count_to_rad(GRIP_OPEN)
    g_pre = grip_count_to_rad(GRIP_PRE)
    g_close = grip_count_to_rad(GRIP_CLOSE)
    g_rel = grip_count_to_rad(GRIP_REL)

    def ik_at(x, y, z, yaw, ref, tagname=""):
        seeds = [np.asarray(ref, float), Q_INIT[:4].copy(),
                 np.array([yaw, 0.9, -1.0, -1.4]),
                 np.array([yaw, 0.3, -1.6, -1.2]),
                 np.array([yaw, 1.2, -0.6, -1.9])]
        q, e = ik.solve_multi(np.array([x, y, z]),
                              approach_axis(TILT_DEG, yaw), seeds)
        if verbose:
            flag = "  <-- 도달 실패" if e > 0.005 else ""
            print(f"    IK {tagname:14s} ({x:+.3f},{y:+.3f},{z:.3f}) "
                  f"err={e*1000:5.1f} mm{flag}")
        return q

    add("init", Q_INIT[:4], Q_INIT[4], g_open, 1.5, 0.5)

    for color in ("red", "green", "blue"):
        cx, cy = cubes[color]
        pf, pl = places[color]                 # (forward, lateral)
        yaw_c, yaw_p = np.arctan2(cx, cy), np.arctan2(pl, pf)
        ref = Q_INIT[:4].copy()

        q_app = ik_at(cx, cy, GRASP_Z + APPROACH_DZ, yaw_c, ref, f"{color} app")
        q_grp = ik_at(cx, cy, GRASP_Z, yaw_c, q_app, f"{color} grasp")
        q_ret = ik_at(cx, cy, GRASP_Z + RETREAT_DZ, yaw_c, q_grp, f"{color} ret")
        q_pap = ik_at(pl, pf, GRASP_Z + APPROACH_DZ, yaw_p, ref, f"{color} p_app")
        q_ptg = ik_at(pl, pf, GRASP_Z, yaw_p, q_pap, f"{color} p_tgt")
        q_prt = ik_at(pl, pf, GRASP_Z + RETREAT_DZ, yaw_p, q_ptg, f"{color} p_ret")

        # ── pick (순정 pick() 1~9단계) ────────────────────────────────
        add(f"{color}_yaw",      [q_app[0], *Q_INIT[1:4]], Q_INIT[4], g_open, 1.0, 0.1)
        add(f"{color}_approach", q_app, Q_INIT[4], g_open,  1.8, 0.2)
        add(f"{color}_descend",  q_grp, Q_INIT[4], g_open,  1.5, 0.5)
        add(f"{color}_align",    q_grp, Q_INIT[4], g_open,  0.5, 0.0)
        add(f"{color}_pregrasp", q_grp, Q_INIT[4], g_pre,   0.5, 0.1)
        add(f"{color}_grasp",    q_grp, Q_INIT[4], g_close, 0.5, 0.3)
        add(f"{color}_retreat",  q_ret, Q_INIT[4], g_close, 1.0, 0.0)
        add(f"{color}_stable",   Q_INIT[:4], Q_INIT[4], g_close, 1.5, 0.0)

        # ── place (순정 place() 1~7단계) ──────────────────────────────
        add(f"{color}_p_yaw",      [q_pap[0], *Q_INIT[1:4]], yaw_p, g_close, 1.0, 0.0)
        add(f"{color}_p_approach", q_pap, yaw_p, g_close, 1.5, 0.1)
        add(f"{color}_p_target",   q_ptg, yaw_p, g_close, 1.0, 0.0)
        add(f"{color}_p_rel1",     q_ptg, yaw_p, g_rel,   0.1, 0.1)
        add(f"{color}_p_rel2",     q_ptg, yaw_p, g_open,  0.5, 0.5)
        add(f"{color}_p_retreat",  q_prt, yaw_p, g_open,  0.6, 0.0)
        add(f"{color}_p_stable",   Q_INIT[:4], Q_INIT[4], g_open, 1.0, 0.0)
        add(f"{color}_home",       Q_INIT[:4], Q_INIT[4], g_open, 1.5, 0.5)

    return wps


class TrajectoryPlayer:
    """servo.py 방식 setpoint 램프. ctrl 직접 지정 시 4배 빨라짐(XML 주석)."""

    def __init__(self, wps, q0, g0):
        self.wp, self.i, self.t = wps, 0, 0.0
        self.q_from, self.g_from = np.array(q0, float), float(g0)

    def step(self, dt):
        phase, q_to, g_to, mt, ht = self.wp[self.i]
        self.t += dt
        if self.t <= mt:
            s = self.t / max(mt, 1e-9)
            s = s * s * (3 - 2 * s)              # smoothstep (최소저크 근사)
            q = self.q_from + (q_to - self.q_from) * s
            g = self.g_from + (g_to - self.g_from) * s
        else:
            q, g = q_to, g_to
            if self.t >= mt + ht:
                self.q_from, self.g_from = np.array(q_to), g_to
                self.t = 0.0
                self.i = (self.i + 1) % len(self.wp)
        return q, g, phase


# ═══════════════════════════════════════════════════════════════════════
# 9. 실측 CSV → 베이스라인
# ═══════════════════════════════════════════════════════════════════════
def load_baseline_from_csv(path, n_idle=200):
    import pandas as pd
    df = pd.read_csv(path)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    I = df["curr_mA"].to_numpy() / 1000.0

    b, a = np.polyfit(I, df["vbus_V"].to_numpy(), 1)
    global V_BATT_NOMINAL, R_BUS
    V_BATT_NOMINAL, R_BUS = float(a), float(-b)

    idle = df.iloc[:n_idle]
    temp, voff, rw = {}, {}, {}
    for sid in range(1, 7):
        temp[sid] = float(idle[f"temp{sid}"].mean())
        bi, ai = np.polyfit(I, df[f"vin{sid}"].to_numpy() / 1000.0, 1)
        voff[sid] = float(ai) - V_BATT_NOMINAL
        rw[sid] = round(max(0.0, -bi - R_BUS) * 6.0, 3)

    BASELINE.update(temp=temp, vin_offset=voff,
                    idle_curr_mA=float(idle["curr_mA"].mean()))
    print(f"[baseline] {os.path.basename(path)}")
    print(f"           vbus = {V_BATT_NOMINAL:.4f} - {R_BUS:.4f}*I   "
          f"idle = {BASELINE['idle_curr_mA']:.1f} mA")
    print(f"           temp    = {temp}")
    print(f"           vin_off = { {k: round(v, 4) for k, v in voff.items()} } V")
    print(f"           R_wire~ = {rw}  (설정값 {R_WIRE})")


# ═══════════════════════════════════════════════════════════════════════
# 10. 시뮬레이션
# ═══════════════════════════════════════════════════════════════════════
def build_model(xml_path, mods, keep_cubes=False):
    model = mujoco.MjModel.from_xml_path(xml_path)

    if not keep_cubes:
        for color, (x, y) in CUBE_POS.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"cube_{color}")
            if bid >= 0:
                model.body_pos[bid][0] = x
                model.body_pos[bid][1] = y

    for j, v in mods.get("joint_frictionloss", {}).items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        model.dof_frictionloss[model.jnt_dofadr[jid]] = v
    for j, v in mods.get("joint_damping", {}).items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        model.dof_damping[model.jnt_dofadr[jid]] = v
    for a, s in mods.get("actuator_kp_scale", {}).items():
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        model.actuator_gainprm[aid, 0] *= s
        model.actuator_biasprm[aid, 1] *= s
    if "payload_scale" in mods:
        for c in ("red", "green", "blue"):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"cube_{c}")
            if bid >= 0:
                model.body_mass[bid] *= mods["payload_scale"]
    return model


def reset_home(model, data):
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "open_home")
    if kid >= 0:
        mujoco.mj_resetDataKeyframe(model, data, kid)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)


def run(xml_path, scenario, cycles, out_path, seed=0,
        keep_cubes=False, verbose=False):
    rng = np.random.default_rng(seed)
    sc = SCENARIOS[scenario]

    model = build_model(xml_path, sc, keep_cubes)
    data = mujoco.MjData(model)
    reset_home(model, data)

    ik = ArmIK(model, data)
    wps = build_sequence(ik, CUBE_POS, PLACE_POS, verbose)
    cycle_t = sum(w[3] + w[4] for w in wps)
    reset_home(model, data)

    idx = {}
    for sid, mp in SERVO_JOINT_MAP.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mp["joint"])
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, mp["actuator"])
        idx[sid] = dict(q=model.jnt_qposadr[jid], v=model.jnt_dofadr[jid],
                        a=aid, model=mp["model"])

    arm_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"m_joint{i}")
               for i in range(1, 6)]
    grip_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "m_r_joint")

    servos = {s: ServoElectroThermal(s, idx[s]["model"], BASELINE["temp"][s], sc)
              for s in SERVO_JOINT_MAP}
    player = TrajectoryPlayer(wps, Q_INIT, grip_count_to_rad(GRIP_OPEN))

    sim_dt = model.opt.timestep
    log_every = max(1, int(round(LOG_DT / sim_dt)))
    total_t = cycle_t * cycles
    r_bus = R_BUS * sc.get("batt_sag_scale", 1.0)
    stall = sc.get("stall")

    t0, t, step_i = time.time(), 0.0, 0
    I_prev = BASELINE["idle_curr_mA"] / 1000.0
    rows = []

    while t < total_t:
        q_cmd, g_cmd, phase = player.step(sim_dt)

        stalling = False
        if stall:
            for j, (ts, dur) in stall.items():
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                adr = model.jnt_dofadr[jid]
                inw = ts <= (t % cycle_t) < ts + dur
                model.dof_frictionloss[adr] = 8.0 if inw else 0.02
                stalling |= inw

        for k, aid in enumerate(arm_act):
            data.ctrl[aid] = q_cmd[k]
        data.ctrl[grip_act] = g_cmd
        mujoco.mj_step(model, data)
        t += sim_dt

        v_bus_est = V_BATT_NOMINAL - r_bus * I_prev
        I_total = P_AUX_A
        for sid, ix in idx.items():
            tau = float(data.actuator_force[ix["a"]])
            om = float(data.qvel[ix["v"]])
            I_total += servos[sid].step(tau, om, v_bus_est, sim_dt)[1]
        I_prev = I_total

        if step_i % log_every == 0:
            v_batt = V_BATT_NOMINAL - r_bus * I_total + rng.normal(0, NOISE["vbus_V"])
            v_batt = round(v_batt / 0.00125) * 0.00125          # INA260 LSB

            row = {"t": round(t0 + t, 3)}
            for sid, ix in idx.items():
                c = rad_to_count(sid, float(data.qpos[ix["q"]])) \
                    + rng.normal(0, NOISE["pos_count"])
                row[f"pos{sid}"] = int(np.clip(round(c), COUNT_MIN, COUNT_MAX))

                sv = servos[sid]
                vin = sv.read_vin(V_BATT_NOMINAL, I_total,
                                  BASELINE["vin_offset"][sid], LOG_DT) * 1000
                vin += rng.normal(0, NOISE["vin_mV"])
                row[f"vin{sid}"] = int(round(vin / VIN_ADC_LSB) * VIN_ADC_LSB)
                row[f"temp{sid}"] = int(round(sv.read_temp()))

            cur = I_total * 1000 + rng.normal(0, NOISE["curr_mA"])
            row["curr_mA"] = round(cur / 1.25) * 1.25            # INA260 LSB
            row["vbus_V"] = round(v_batt, 5)
            row["power_mW"] = round(row["curr_mA"] * v_batt / 10) * 10.0
            row["status"] = 1 if (sc["label"] or stalling) else 0
            row["tag"] = f"{scenario}:{phase}"
            rows.append(row)
        step_i += 1

    fields = (["t"] + [f"pos{i}" for i in range(1, 7)]
              + [f"vin{i}" for i in range(1, 7)]
              + [f"temp{i}" for i in range(1, 7)]
              + ["curr_mA", "vbus_V", "power_mW", "status", "tag"])
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"[done] {out_path}  rows={len(rows)}  "
          f"cycle={cycle_t:.1f}s x{cycles}  {scenario} ({sc['desc']})")


def dump_traj(xml_path, keep_cubes=False):
    """궤적 점검 — IK 오차와 단계별 서보 카운트 출력. 데이터는 안 뽑음."""
    model = build_model(xml_path, {}, keep_cubes)
    data = mujoco.MjData(model)
    reset_home(model, data)

    ik = ArmIK(model, data)
    print(f"TCP offset (link5 local) = {ik.tcp_local.round(5)}\n")
    wps = build_sequence(ik, CUBE_POS, PLACE_POS, verbose=True)

    print(f"\n{'phase':20s} {'s1':>4} {'s2':>4} {'s3':>4} "
          f"{'s4':>4} {'s5':>4} {'s6':>4}   move/hold")
    print("-" * 68)
    for phase, q, g, mt, ht in wps:
        c = [grip_rad_to_count(g), rad_to_count(2, q[4]), rad_to_count(3, q[3]),
             rad_to_count(4, q[2]), rad_to_count(5, q[1]), rad_to_count(6, q[0])]
        print(f"{phase:20s} " + " ".join(f"{v:4d}" for v in c)
              + f"   {mt:.1f}/{ht:.1f}")
    print(f"\ncycle = {sum(w[3] + w[4] for w in wps):.1f} s"
          f"   (initMove = 200 500 80 825 625 500)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", default="armpi_final.xml")
    p.add_argument("--scenario", default="normal", choices=list(SCENARIOS))
    p.add_argument("--all", action="store_true")
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline-csv", default=None)
    p.add_argument("--outdir", default="./sim_data")
    p.add_argument("--keep-cubes", action="store_true",
                   help="XML 원본 큐브 위치 유지 (기본은 도달 가능 위치로 재배치)")
    p.add_argument("--dump-traj", action="store_true",
                   help="궤적/IK 오차만 출력하고 종료")
    a = p.parse_args()

    if a.dump_traj:
        dump_traj(a.xml, a.keep_cubes)
        return

    if a.baseline_csv:
        load_baseline_from_csv(a.baseline_csv)

    os.makedirs(a.outdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for i, sc in enumerate(list(SCENARIOS) if a.all else [a.scenario]):
        run(a.xml, sc, a.cycles,
            os.path.join(a.outdir, f"sim_{sc}_{stamp}.csv"),
            seed=a.seed + i, keep_cubes=a.keep_cubes, verbose=(i == 0))


if __name__ == "__main__":
    main()
