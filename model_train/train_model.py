import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------------------
# 1. 1D-CNN 오토인코더 모델 정의
# -----------------------------------------
class Autoencoder1D(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        # 인코더 (데이터 압축)
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        # 디코더 (데이터 복원)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(16, in_channels, kernel_size=3, stride=2, padding=1, output_padding=1)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# -----------------------------------------
# 2. 데이터 전처리 및 데이터로더 세팅
# -----------------------------------------
def prepare_data(data_path, window_size=100):
    # npy 파일 로드
    data = np.load(data_path)  # Shape: (5000, 4)

    # [중요] 정규화 (Normalization) : AI가 학습하기 쉽게 평균 0, 분산 1로 맞춰줍니다.
    mean = data.mean(axis=0)
    std = data.std(axis=0)
    data_norm = (data - mean) / (std + 1e-6)
    
    # 나중에 실시간 테스트(Phase 3)때 쓰기 위해 mean, std 값을 저장해둡니다.
    np.savez("scaler.npz", mean=mean, std=std)

    # 슬라이딩 윈도우 생성 (최근 100스텝씩 잘라서 패턴 생성)
    windows = []
    for i in range(len(data_norm) - window_size + 1):
        windows.append(data_norm[i : i + window_size])
    
    windows = np.array(windows) # Shape: (4901, 100, 4)
    
    # PyTorch 1D CNN은 (Batch, Channel, Length) 형태를 요구하므로 차원 순서를 바꿈
    windows = np.transpose(windows, (0, 2, 1)) # Shape: (4901, 4, 100)

    # 텐서로 변환 후 DataLoader에 넣기
    tensor_data = torch.tensor(windows, dtype=torch.float32)
    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    return dataloader

# -----------------------------------------
# 3. 모델 학습 및 ONNX 추출
# -----------------------------------------
if __name__ == "__main__":
    print("데이터 로딩 및 전처리 중...")
    dataloader = prepare_data("normal_data.npy", window_size=100)
    
    model = Autoencoder1D(in_channels=4)
    criterion = nn.MSELoss() # 입력값과 복원값의 차이(오차)를 계산
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 30
    print("모델 학습 시작!")
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            x = batch[0]
            
            # 모델 통과 (복원)
            reconstructed = model(x)
            
            # 오차 계산 및 가중치 업데이트
            loss = criterion(reconstructed, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        # 에포크마다 평균 손실(Loss) 출력
        avg_loss = total_loss / len(dataloader)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.6f}")

    print("\n학습 완료! 모델을 엣지 배포용 ONNX 포맷으로 추출합니다...")
    
    # ONNX 추출을 위한 더미 입력 (배치 사이즈 1, 채널 4, 길이 100)
    dummy_input = torch.randn(1, 4, 100)
    onnx_path = "pdm_autoencoder.onnx"
    
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_path, 
        input_names=["input"], 
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    
    print(f"변환 성공! '{onnx_path}' 파일이 생성되었습니다.")
    print("나중에 엣지에서 데이터 정규화에 사용할 'scaler.npz' 파일도 함께 생성되었습니다.")


    # onnx - AI 모델의 뇌
    # onnx.data - 가중치 분리 파일
    # npz - 데이터 정규화 파일. (data - min) / std