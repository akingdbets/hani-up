# receiver_v5.py — 입력이 명령이면 로봇에 전송, 아니면 태그
# 명령: stall 6 / pose vertical / servo 6 400 / unload
# 태그: 그 외 아무 문자열 (stall1, rest 등)
import socket
import json
import time
import sys
import threading

ROBOT_IP = '192.168.149.1'
PORT = 9999
COMMANDS = ("stall", "pose", "servo", "unload", "step")

exp_name = sys.argv[1] if len(sys.argv) > 1 else "exp"
filename = f"{exp_name}_{time.strftime('%Y%m%d_%H%M%S')}.csv"

current_tag = [""]
client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

def tag_input():
    while True:
        try:
            s = input()
        except (EOFError, KeyboardInterrupt):
            return
        s = s.strip()
        if s.split()[0:1] and s.split()[0] in COMMANDS:
            client.send((s + '\n').encode('utf-8'))
            print(f"\n  >> 명령 전송: {s}")
        else:
            current_tag[0] = s
            print(f"\n  >> 태그: '{s}'" if s else "\n  >> 태그 해제")

print("로봇에 접속 시도 중 ...")
client.connect((ROBOT_IP, PORT))
print(f"연결 성공! 저장: {filename}")
print("입력: stall 6 → 스톨 명령 / stall1 → 태그 / 빈 엔터 → 태그 해제\n")
threading.Thread(target=tag_input, daemon=True).start()

header = (
    "t," +
    ",".join(f"pos{i}" for i in range(1, 7)) + "," +
    ",".join(f"vin{i}" for i in range(1, 7)) + "," +
    ",".join(f"temp{i}" for i in range(1, 7)) + "," +
    "curr_mA,vbus_V,power_mW,status,tag\n"
)

buf = ""
n_rows = 0
last_print = 0.0
with open(filename, 'w', encoding='utf-8-sig', newline='') as f:
    f.write(header)
    try:
        while True:
            try:
                chunk = client.recv(4096).decode('utf-8')
            except (ConnectionAbortedError, ConnectionResetError):
                print("\n서버 연결 종료됨")
                break
            if not chunk:
                break
            buf += chunk
            while '\n' in buf:
                line, buf = buf.split('\n', 1)
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pos = d.get('position', [None]*6)
                vin = d.get('voltage', [None]*6)
                tmp = d.get('temperature', [None]*6)
                row = (
                    f"{d['t']:.3f}," +
                    ",".join(str(x) for x in pos) + "," +
                    ",".join(str(x) for x in vin) + "," +
                    ",".join(str(x) for x in tmp) + "," +
                    f"{d.get('curr_mA')},{d.get('vbus_V')},{d.get('power_mW')},"
                    f"{d.get('status','')},{current_tag[0]}\n"
                )
                f.write(row)
                n_rows += 1
                now = time.time()
                if now - last_print > 0.5:
                    f.flush()
                    print(f"rows={n_rows:>7} | I={d.get('curr_mA')} mA | "
                          f"temp6={tmp[5]}C | status={d.get('status','')} | "
                          f"tag={current_tag[0]}      ", end='\r')
                    last_print = now
    except KeyboardInterrupt:
        pass
    finally:
        client.close()
        print(f"\n종료. 총 {n_rows}행 저장: {filename}")