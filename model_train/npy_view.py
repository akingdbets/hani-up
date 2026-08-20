import numpy as np

# 1. npy 파일 불러오기
data = np.load("normal_data.npy")

# 2. 데이터의 전체 형태(Shape)와 타입 확인
print(f"데이터 형태: {data.shape}") # 출력 예상: (5000, 4)
print(f"데이터 타입: {data.dtype}") # 출력 예상: float32

# 3. 처음 5스텝의 데이터만 살짝 훔쳐보기
print("\n--- 처음 5스텝의 데이터 (관절1 속도, 관절1 토크, 관절2 속도, 관절2 토크) ---")
print(data[:5])