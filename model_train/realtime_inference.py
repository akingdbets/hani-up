import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
import time
from collections import deque

def run_realtime_inference(xml_path, onnx_path, scaler_path, window_size=100):
    print("AI 모델 및 스케일러 로딩 중...")
    # 1. ONNX 모델 및 정규화 스케일러 로드
    ort_session = ort.InferenceSession(onnx_path)
    input_name = ort_session.get_inputs()[0].name
    
    scaler = np.load(scaler_path)
    mean, std = scaler['mean'], scaler['std']

    # 2. MuJoCo 시뮬레이터 세팅
    print("MuJoCo 시뮬레이터 세팅 중...")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    target_joints = [0, 1]
    # 슬라이딩 윈도우 버퍼 (최대 길이를 100으로 설정해두면 오래된 데이터는 자동으로 빠짐)
    buffer = deque(maxlen=window_size)
    
    # 알람 임계치 (Threshold) - 정상일 때는 보통 0.1 이하로 나옵니다.
    THRESHOLD = 0.5 

    print("실시간 예지보전(PdM) 모니터링을 시작합니다!\n")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_time = data.time

            # ---------------------------------------------------------
            # 🚨 [핵심: 가짜 고장 주입] 시뮬레이션 5초 경과 시, 
            # 1번 조인트의 마찰력을 50배 증가시켜 기구적 결함(베어링 마모 등)을 모사합니다.
            # ---------------------------------------------------------
            if step_time > 5.0 and model.dof_frictionloss[target_joints[0]] < 10.0:
                print("\n" + "="*50)
                print("💥 [SYSTEM] 5초 경과: 1번 관절에 심각한 마찰(고장) 발생!!!")
                print("="*50 + "\n")
                model.dof_frictionloss[target_joints[0]] = 50.0 # 마찰력 강제 증가

            # 로봇 구동 명령 (정상 때와 동일한 사인파 입력)
            for i in range(model.nu):
                data.ctrl[i] = np.sin(step_time * (i + 1)) * 0.5

            # 물리 엔진 1스텝 진행 및 화면 업데이트
            mujoco.mj_step(model, data)
            viewer.sync()

            # 3. 실시간 센서 데이터 추출
            current_state = []
            for j_id in target_joints:
                current_state.extend([data.qvel[j_id], data.qfrc_actuator[j_id]])
            
            # 4. 실시간 데이터 정규화 (학습할 때 썼던 mean, std 재사용)
            current_state_norm = (np.array(current_state) - mean) / (std + 1e-6)
            buffer.append(current_state_norm)

            # 5. 버퍼가 100개(window_size) 꽉 차면 실시간 AI 추론 시작
            if len(buffer) == window_size:
                # 차원 변환: (100, 4) -> (4, 100) -> (1, 4, 100) (Batch, Channel, Length)
                input_data = np.array(buffer, dtype=np.float32).transpose(1, 0)
                input_data = np.expand_dims(input_data, axis=0)

                # ONNX 모델 추론 진행
                ort_outs = ort_session.run(None, {input_name: input_data})
                reconstructed = ort_outs[0]

                # MSE (복원 오차) 계산: 입력된 100스텝과 복원된 100스텝 간의 차이
                mse_error = np.mean((input_data - reconstructed) ** 2)

                # 결과 출력 (0.1초마다 한 번씩만 출력하여 콘솔 도배 방지)
                if int(step_time * 1000) % 100 == 0:
                    if mse_error > THRESHOLD:
                        print(f"[{step_time:.2f}s] 🔴 이상 탐지! 오차: {mse_error:.4f} (임계치 초과)")
                    else:
                        print(f"[{step_time:.2f}s] 🟢 정상 작동 중. 오차: {mse_error:.4f}")

            # 시각화를 위해 실제 시간과 동기화
            time.sleep(model.opt.timestep)

if __name__ == "__main__":
    xml_file = "ur5e/ur5e.xml"
    onnx_file = "pdm_autoencoder.onnx"
    scaler_file = "scaler.npz"
    
    run_realtime_inference(xml_file, onnx_file, scaler_file)