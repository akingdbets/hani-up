# thermal_receiver.py
import socket, json, time, sys, threading

ROBOT_IP = '192.168.149.1'
PORT = 9999
COMMANDS = ("pulse", "stop", "unload", "servo")

exp = sys.argv[1] if len(sys.argv) > 1 else "thermal"
fn = f"{exp}_{time.strftime('%Y%m%d_%H%M%S')}.csv"

tag = [""]
cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

def inp():
    while True:
        try:
            s = input().strip()
        except (EOFError, KeyboardInterrupt):
            return
        p = s.split()
        if p and p[0] in COMMANDS:
            try:
                cli.sendall((s + '\n').encode('utf-8'))
                print(f"\n  >> {s}")
            except Exception as e:
                print(f"\n  !! 전송 실패: {e}")
        else:
            tag[0] = s
            print(f"\n  >> 태그: '{s}'")

print("접속 중...")
cli.connect((ROBOT_IP, PORT))
print(f"연결 성공! 저장: {fn}")
print("명령: pulse 5 1 5 / stop / unload\n")
threading.Thread(target=inp, daemon=True).start()

hdr = ("t," + ",".join(f"pos{i}" for i in range(1,7)) + "," +
       ",".join(f"temp{i}" for i in range(1,7)) +
       ",curr_mA,vbus_V,power_mW,status,tag\n")

buf = ""; n = 0; lastp = 0.0; t_start = time.time()
with open(fn, 'w', encoding='utf-8-sig', newline='') as f:
    f.write(hdr)
    try:
        while True:
            try:
                ch = cli.recv(4096).decode('utf-8')
            except (ConnectionAbortedError, ConnectionResetError):
                print("\n연결 종료됨"); break
            if not ch: break
            buf += ch
            while '\n' in buf:
                line, buf = buf.split('\n', 1)
                if not line.strip(): continue
                try: d = json.loads(line)
                except json.JSONDecodeError: continue
                pos = d.get('position', [None]*6)
                tmp = d.get('temperature', [None]*6)
                f.write(f"{d['t']:.3f}," + ",".join(str(x) for x in pos) + "," +
                        ",".join(str(x) for x in tmp) + "," +
                        f"{d.get('curr_mA')},{d.get('vbus_V')},{d.get('power_mW')},"
                        f"{d.get('status','')},{tag[0]}\n")
                n += 1
                now = time.time()
                if now - lastp > 2.0:
                    f.flush()
                    el = (now - t_start)/60
                    print(f"{el:5.1f}분 | n={n:>5} | I={d.get('curr_mA'):>7} mA | "
                          f"T={tmp} | {d.get('status',''):>3}   ", end='\r')
                    lastp = now
    except KeyboardInterrupt:
        pass
    finally:
        cli.close()
        print(f"\n종료. {n}행 저장: {fn}")