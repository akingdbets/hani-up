import mujoco
import mujoco.viewer
import time
import numpy as np
import csv
from datetime import datetime

model = mujoco.MjModel.from_xml_path('robot.xml')
data  = mujoco.MjData(model)

# ── MG995 스펙 (5V 기준) ─────────────────────────────────────────────────────
MG995_STALL_TORQUE   = 0.92   # Nm
MG995_STALL_CURRENT  = 0.700  # A
MG995_NO_LOAD_CURRENT = 0.170 # A

def estimate_current(torque_nm: float) -> float:
    """토크 → 전류 선형 추정 (무부하 ~ 스톨 구간)"""
    ratio = min(abs(torque_nm), MG995_STALL_TORQUE) / MG995_STALL_TORQUE
    return MG995_NO_LOAD_CURRENT + (MG995_STALL_CURRENT - MG995_NO_LOAD_CURRENT) * ratio

# ── 운동 파라미터 ──────────────────────────────────────────────────────────────
AMPLITUDE  = np.radians(70)   # ±70° (라디안)
FREQUENCY  = 0.3              # Hz  → 약 3.3초 주기

# ── 센서 주소 ─────────────────────────────────────────────────────────────────
def sensor_adr(name: str) -> int:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    return model.sensor_adr[sid]

pos_adr    = sensor_adr('joint_pos')
vel_adr    = sensor_adr('joint_vel')
torque_adr = sensor_adr('joint_torque')

# ── CSV 로그 설정 ─────────────────────────────────────────────────────────────
log_file = f"sensor_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
log_rows: list[list] = []

print("=" * 62)
print("  MG995 서보모터 시뮬레이션")
print(f"  운동: 사인파  진폭=±{np.degrees(AMPLITUDE):.0f}°  주파수={FREQUENCY}Hz")
print(f"  로그 파일: {log_file}")
print("=" * 62)
print(f"{'시간':>6}  {'각도':>8}  {'속도':>10}  {'토크':>9}  {'전류':>8}")
print(f"{'(s)':>6}  {'(°)':>8}  {'(°/s)':>10}  {'(Nm)':>9}  {'(mA)':>8}")
print("-" * 62)

last_print_t = -0.1

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        t = data.time

        # 사인파 위치 명령
        data.ctrl[0] = AMPLITUDE * np.sin(2 * np.pi * FREQUENCY * t)

        mujoco.mj_step(model, data)

        # 센서 읽기
        pos_rad  = data.sensordata[pos_adr]
        vel_rads = data.sensordata[vel_adr]
        torque   = data.sensordata[torque_adr]   # Nm
        current  = estimate_current(torque) * 1000  # mA

        # CSV 버퍼
        log_rows.append([
            round(t, 4),
            round(np.degrees(pos_rad), 3),
            round(np.degrees(vel_rads), 3),
            round(torque, 5),
            round(current, 2),
        ])

        # 0.1초마다 콘솔 출력
        if t - last_print_t >= 0.1:
            print(f"{t:6.2f}  {np.degrees(pos_rad):+8.2f}  "
                  f"{np.degrees(vel_rads):+10.2f}  "
                  f"{torque:+9.4f}  {current:8.1f}")
            last_print_t = t

        viewer.sync()
        time.sleep(model.opt.timestep)

# 뷰어 종료 후 CSV 저장
with open(log_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['time_s', 'angle_deg', 'velocity_deg_s', 'torque_Nm', 'current_mA'])
    writer.writerows(log_rows)

print(f"\n센서 데이터 저장 완료 → {log_file}  ({len(log_rows)} 행)")
