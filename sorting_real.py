#!/usr/bin/python3
# coding=utf8
# 실제 ArmPi FPV 로봇용 - 색상/AprilTag 인식 없이 물체를 검출해 "왼쪽 90도"에 탑으로 쌓기
# ---------------------------------------------------------------------------------------
# 이 파일은 제조사 코드(sorting.py)의 실제 로봇 API 를 그대로 사용한다:
#   - set_pose_target((전방Y, 측면X, 높이Z), pitch도, [pitch범위], roll)  -> 서보 pulse 해
#   - bus_servo_control.set_servos(joints_pub, 이동시간초, ((서보id, pulse), ...))
#   - 서보 매핑: 6=베이스(요), 5/4/3=팔(어깨/팔꿈치/손목피치), 2=손목회전(joint5), 1=그리퍼
# 시뮬(run_sorting_demo.py)의 동작 흐름/타이밍/왼쪽-90도 스택/그리퍼 정렬을 실제 API 로 옮긴 것.
#
# !!! 중요: 이 코드는 시뮬레이션이 아니라 실제 하드웨어에서만 의미가 있고, 여기서 테스트 불가하다.
#     실제 로봇에서 아래 3가지를 반드시 튜닝/검증해야 한다:
#       (1) 물체 검출 임계값(그레이스케일/윤곽선) - 조명/테이블 색에 따라 조정
#       (2) 픽셀->월드 좌표 매핑(Y_MAP, 카메라 시야) - sorting.py 값 기반, 로봇마다 캘리브레이션
#       (3) 그립 pulse(GRASP_PULSE/RELEASE_PULSE)와 pitch(GRASP_PITCH)
# ---------------------------------------------------------------------------------------
import cv2
import math
import rospy
import numpy as np

from sensor_msgs.msg import Image
from hiwonder_servo_msgs.msg import MultiRawIdPosDur

from armpi_fpv_common import misc, common
from hiwonder_servo_controllers import bus_servo_control
from armpi_fpv_kinematics.kinematics_control import set_pose_target

# ================== 설정값 (실제 로봇에서 튜닝) ==================
F = 1000 / 240.0            # 각도(도) -> 서보 pulse 변환 (Hiwonder 버스서보)

GRASP_PITCH = -175          # 그립 시 손목 피치(도). 아래를 향하게. (원본 sorting.py 와 동일)
PLACE_PITCH = -180

GRASP_PULSE = 560           # 그리퍼 닫힘 pulse (원본 grasp_posture)
RELEASE_PULSE = 200         # 그리퍼 열림 pulse (원본 pre_grasp_posture)

# 접근/후퇴 오프셋 (m). 시뮬과 동일한 값.
PICK_APPROACH = (-0.01, 0.0, 0.02)   # (전방Y, 측면X, 높이Z)
PICK_RETREAT = (0.0, 0.0, 0.04)
PLACE_APPROACH = (0.0, 0.0, 0.02)
PLACE_RETREAT = (0.0, 0.0, 0.04)

# 놓을 위치: 로봇 정면(전방 +Y) 기준 왼쪽 90도 = 측면 -X 방향, 전방 거의 0.
# set_pose_target 은 (전방Y, 측면X, 높이Z) 순서. 왼쪽 90도는 X 음수, Y 작게.
PLACE_Y = 0.0
PLACE_X = -0.15
PLACE_Z0 = 0.015           # 첫 블록(맨 아래) 중심 높이
BLOCK_H = 0.03             # 블록 한 변 (쌓기 간격). 실제 물체 크기로 수정.

# 동작 타이밍(초) - 시뮬과 맞춘 값 (실제 서보 이동시간)
T_APPROACH = 2.6
T_DESCEND = 2.0
T_ALIGN = 0.8
T_CLOSE = 1.0
T_LIFT = 1.0
T_HOME = 2.0
T_BASE_PLACE = 1.5
T_PLACE_APPROACH = 1.8
T_PLACE_DESCEND = 1.5
T_RELEASE = 0.7
T_PLACE_RETREAT = 1.0
T_FACE_FRONT = 1.5

# 검출 파라미터
MIN_OBJ_AREA = 300         # 최소 물체 윤곽 면적(px) - 노이즈 제거
CENTER_X = 320             # 카메라 영상 중심 x (640x480 기준)
# ============================================================

joints_pub = None


# 접힌 대기(home) 자세 - 실제 로봇 initMove 값 (servo id, pulse)
def init_move(delay=True):
    bus_servo_control.set_servos(joints_pub, 1.5,
                                 ((1, RELEASE_PULSE), (2, 500), (3, 80), (4, 825), (5, 625), (6, 500)))
    if delay:
        rospy.sleep(2)


# ---------- 물체 검출 (색상 없이, 그레이스케일 윤곽선) ----------
def detect_object(bgr_image):
    """작업공간 위 물체를 색상 없이 검출. 가장 큰 윤곽 하나를 반환.
    return: (center_x_px, center_y_px, angle_deg) 또는 None
    angle_deg: minAreaRect 각도 (그리퍼 정렬용, 물체 변의 회전각).
    ※ 임계값/ROI 는 실제 조명·테이블에 맞춰 조정 필요."""
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # 테이블(배경)과 물체의 밝기 차로 분리. Otsu 자동 임계값.
    # 물체가 배경보다 밝으면 THRESH_BINARY, 어두우면 THRESH_BINARY_INV 로 바꿀 것.
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    th = cv2.erode(th, kernel)
    th = cv2.dilate(th, kernel)

    contours = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < MIN_OBJ_AREA:
        return None

    rect = cv2.minAreaRect(biggest)          # ((cx,cy),(w,h),angle)
    (cx, cy), _, angle = rect
    # minAreaRect 각도를 -45~45 로 정규화 (정사각형 90도 대칭 -> 최단 정렬각)
    if angle > 45:
        angle -= 90
    return int(cx), int(cy), angle


# ---------- 픽셀 -> 월드 좌표 매핑 (sorting.py 기반, 로봇마다 캘리브레이션) ----------
# 원본 color_sort 의 centerY -> 전방거리 Y 매핑 표를 그대로 사용. d 는 오프셋 보정.
D_MAP = 30
def pixel_to_forward(center_y):
    """영상 세로좌표(center_y) -> 전방 거리 Y(m). 원본 sorting.py color_sort 표."""
    cy = center_y
    if 298 + D_MAP < cy <= 424 + D_MAP:
        return misc.map(cy, 298 + D_MAP, 424 + D_MAP, 0.12, 0.12 - 0.04)
    elif 198 + D_MAP < cy <= 298 + D_MAP:
        return misc.map(cy, 198 + D_MAP, 298 + D_MAP, 0.12 + 0.04, 0.12)
    elif 114 + D_MAP < cy <= 198 + D_MAP:
        return misc.map(cy, 114 + D_MAP, 198 + D_MAP, 0.12 + 0.08, 0.12 + 0.04)
    elif 50 + D_MAP < cy <= 114 + D_MAP:
        return misc.map(cy, 50 + D_MAP, 114 + D_MAP, 0.12 + 0.12, 0.12 + 0.08)
    elif 0 + D_MAP < cy <= 50 + D_MAP:
        return misc.map(cy, 0 + D_MAP, 50 + D_MAP, 0.12 + 0.16, 0.12 + 0.12)
    return None


def center_object_and_map(get_image, detect):
    """서보6(베이스)를 돌려 물체를 영상 가로 중앙으로 맞춘 뒤, 전방거리 Y 와 측면 X 계산.
    원본 color_sort 의 시각 서보잉을 단순화한 형태.
    return: (Y, X, angle_deg) 또는 None"""
    x_dis = 500
    for _ in range(200):                     # 최대 반복(수렴하면 조기 종료)
        img = get_image()
        det = detect(img)
        if det is None:
            rospy.sleep(0.03)
            continue
        cx, cy, angle = det
        err = cx - CENTER_X
        # 서보6 을 돌려 물체를 가로 중앙으로 (P 제어)
        x_dis += -err * 0.2
        x_dis = max(0, min(1000, x_dis))
        bus_servo_control.set_servos(joints_pub, 0.05, ((6, int(x_dis)), ))
        rospy.sleep(0.05)
        if abs(err) <= 8:                    # 중앙 정렬 완료
            Y = pixel_to_forward(cy)
            if Y is None:
                return None
            # 베이스 회전각 -> 측면 X (원본과 동일한 관계)
            rotation_angle = 240 * (x_dis - 500) / 1000.0
            X = round(-Y * math.tan(math.radians(rotation_angle)), 4)
            return Y, X, angle
    return None


# ---------- 팔 이동 헬퍼 ----------
def go_arm(Y, X, Z, pitch, t):
    """set_pose_target 으로 (전방Y, 측면X, 높이Z) 위치로 팔(서보3,4,5)+베이스(6) 이동."""
    res = set_pose_target((Y, X, Z), pitch, [-90, 90], 0)
    pulse = res[1]
    if not pulse:
        rospy.loginfo('set_pose_target 실패: (%.3f, %.3f, %.3f)' % (Y, X, Z))
        return False
    bus_servo_control.set_servos(joints_pub, t,
                                 ((3, pulse[3]), (4, pulse[2]), (5, pulse[1]), (6, pulse[0])))
    rospy.sleep(t)
    return True


def set_gripper(pulse, t):
    bus_servo_control.set_servos(joints_pub, t, ((1, pulse), ))
    rospy.sleep(t)


def align_gripper(angle_deg, t):
    """물체 회전각에 그리퍼(서보2=손목회전) 정렬. 원본과 동일: 500 + F*각도."""
    bus_servo_control.set_servos(joints_pub, t, ((2, int(500 + F * angle_deg)), ))
    rospy.sleep(t)


def face_front(t):
    bus_servo_control.set_servos(joints_pub, t, ((6, 500), ))
    rospy.sleep(t)


# ---------- pick & place(stack) : 시뮬 run_sorting_demo.py 의 동작 흐름 ----------
def pick_and_stack(Y, X, angle_deg, stack_index):
    # ===== PICK: 접근 -> 하강 -> 집기직전 정렬 -> 그리퍼만 닫기 -> 들어올림 =====
    set_gripper(RELEASE_PULSE, 0.3)                                   # 그리퍼 열기
    go_arm(Y + PICK_APPROACH[0], X + PICK_APPROACH[1], PLACE_Z0 + PICK_APPROACH[2],
           GRASP_PITCH, T_APPROACH)                                  # 물체 위 접근(정렬 X)
    go_arm(Y, X, PLACE_Z0, GRASP_PITCH, T_DESCEND)                    # 물체까지 하강(정렬 X)
    align_gripper(angle_deg, T_ALIGN)                                # 집기 직전 그리퍼 정렬
    set_gripper(GRASP_PULSE, T_CLOSE)                                 # 더 안 내리고 닫아서 집기
    go_arm(Y + PICK_RETREAT[0], X + PICK_RETREAT[1], PLACE_Z0 + PICK_RETREAT[2],
           GRASP_PITCH, T_LIFT)                                      # 들어올림

    # ===== 중앙(정면) 복귀 =====
    init_move(delay=False)
    rospy.sleep(T_HOME)
    align_gripper(0, 0.3)                                             # 손목 정렬 원위치

    # ===== 왼쪽 90도로 베이스 회전 + 굽혀 내려놓기(스택) =====
    place_z = PLACE_Z0 + stack_index * BLOCK_H                        # 쌓는 높이
    go_arm(PLACE_Y + PLACE_APPROACH[0], PLACE_X + PLACE_APPROACH[1], place_z + PLACE_APPROACH[2],
           PLACE_PITCH, T_BASE_PLACE + T_PLACE_APPROACH)             # 회전+접근
    go_arm(PLACE_Y, PLACE_X, place_z, PLACE_PITCH, T_PLACE_DESCEND)  # 내려놓기 위치
    set_gripper(RELEASE_PULSE, T_RELEASE)                            # 그리퍼 열어 놓기
    go_arm(PLACE_Y + PLACE_RETREAT[0], PLACE_X + PLACE_RETREAT[1], place_z + PLACE_RETREAT[2],
           PLACE_PITCH, T_PLACE_RETREAT)                            # 후퇴

    # ===== 자세 복구 + 정면 복귀 =====
    init_move(delay=False)
    rospy.sleep(T_HOME)
    face_front(T_FACE_FRONT)


# ---------- 카메라 ----------
latest_image = [None]
def image_callback(ros_image):
    rgb = np.ndarray(shape=(ros_image.height, ros_image.width, 3), dtype=np.uint8, buffer=ros_image.data)
    latest_image[0] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def get_image():
    while latest_image[0] is None and not rospy.is_shutdown():
        rospy.sleep(0.03)
    return latest_image[0]


def main():
    global joints_pub
    rospy.init_node('sorting_real', log_level=rospy.INFO)
    joints_pub = rospy.Publisher('/servo_controllers/port_id_1/multi_id_pos_dur',
                                 MultiRawIdPosDur, queue_size=1)
    rospy.Subscriber('/usb_cam/image_raw', Image, image_callback)
    rospy.sleep(0.5)

    init_move()                    # 시작: 접힌 대기 자세
    rospy.loginfo('색상 인식 없이 물체 검출 시작')

    stack_index = 0
    while not rospy.is_shutdown():
        # 1) 물체 검출 + 중앙 정렬 + 월드 좌표 매핑
        result = center_object_and_map(get_image, detect_object)
        if result is None:
            rospy.loginfo('물체 없음 - 대기')
            rospy.sleep(1.0)
            continue
        Y, X, angle = result
        rospy.loginfo('물체 검출: 전방Y=%.3f 측면X=%.3f 각도=%.1f -> 스택 %d층' % (Y, X, angle, stack_index))

        # 2) 집어서 왼쪽 90도에 쌓기
        pick_and_stack(Y, X, angle, stack_index)
        stack_index += 1


if __name__ == '__main__':
    main()
