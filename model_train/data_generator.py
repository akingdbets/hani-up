import mujoco
import mujoco.viewer # 공식 내장 뷰어로 변경
import numpy as np
import time

def generate_normal_data(xml_path, num_steps=5000, save_path="normal_data.npy"):
    """
    MuJoCo 로봇을 구동하여 정상 센서 데이터를 수집하는 함수
    """
    print("MuJoCo 시뮬레이터 로드 중...")
    try:
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
    except Exception as e:
        print(f"모델 로드 실패! xml 경로를 확인하세요: {xml_path}")
        print(f"에러 메시지: {e}")
        return

    # 데이터를 모을 리스트 (버퍼)
    sensor_data_buffer = []
    
    # 모니터링할 타겟 조인트 (예: 1축, 2축)
    target_joints = [0, 1] 

    print(f"데이터 수집 시작 (총 {num_steps} 스텝)...")
    
    # ---------------------------------------------------------
    # [변경됨] MuJoCo 공식 Passive 뷰어 사용 (with context manager)
    # ---------------------------------------------------------
    with mujoco.viewer.launch_passive(model, data) as viewer:
        for step in range(num_steps):
            
            # 시각화 창이 닫히면 강제 종료
            if not viewer.is_running():
                print("뷰어 창이 닫혀 시뮬레이션을 중단합니다.")
                break

            # 1. 로봇에게 '정상적인' 움직임 명령 주기 (랜덤 사인파)
            for i in range(model.nu): 
                data.ctrl[i] = np.sin(data.time * (i + 1)) * 0.5 

            # 2. 물리 엔진 1스텝 진행
            mujoco.mj_step(model, data)
            
            # 3. 뷰어 화면 업데이트 (60Hz 정도로 동기화)
            viewer.sync()

            # 4. 현재 스텝의 센서 데이터 추출
            current_state = []
            for joint_id in target_joints:
                velocity = data.qvel[joint_id]
                torque = data.qfrc_actuator[joint_id] 
                current_state.extend([velocity, torque])
                
            # 5. 버퍼에 데이터 추가
            sensor_data_buffer.append(current_state)

            # 약간의 딜레이를 주어 실제 시간과 비슷하게 시각화
            time.sleep(model.opt.timestep)

            # 진행률 출력 (1000스텝마다)
            if step % 1000 == 0:
                print(f"진행 중: {step}/{num_steps} steps... ")

    # 6. 수집된 데이터를 Numpy 배열로 변환 및 저장
    dataset = np.array(sensor_data_buffer, dtype=np.float32)
    np.save(save_path, dataset)
    
    print(f"\n데이터 수집 완료! '{save_path}'에 저장되었습니다.")
    print(f"수집된 데이터 형태(Shape): {dataset.shape}")

if __name__ == "__main__":
    # 다운받은 ur5e 모델의 xml 파일 경로 지정
    ur5e_xml_path = "ur5e/ur5e.xml" 
    
    generate_normal_data(ur5e_xml_path, num_steps=5000)