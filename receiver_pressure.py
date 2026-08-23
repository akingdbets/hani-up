# receiver_v6.py
import socket, json, time, sys, threading

ROBOT_IP = '192.168.100.2'
PORT = 9999
COMMANDS = ("unload", "home", "servo")

exp = sys.argv[1] if len(sys.argv) > 1 else "exp"
fn = "%s_%s.csv" % (exp, time.strftime('%Y%m%d_%H%M%S'))
tag = [""]

cl = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

def tag_input():
    while True:
        try:
            s = input()
        except (EOFError, KeyboardInterrupt):
            return
        s = s.strip()
        if s.split()[0:1] and s.split()[0] in COMMANDS:
            cl.send((s + '\n').encode('utf-8'))
            print("\n  >> command: %s" % s)
        else:
            tag[0] = s
            print("\n  >> tag: '%s'" % s if s else "\n  >> tag cleared")

print("connecting ...")
cl.connect((ROBOT_IP, PORT))
print("connected! saving to: %s" % fn)
print("type: any text -> tag / unload, home, servo 6 400 -> command\n")
threading.Thread(target=tag_input, daemon=True).start()

header = ("t," +
          ",".join("pos%d" % i for i in range(1, 7)) + "," +
          ",".join("vin%d" % i for i in range(1, 7)) + "," +
          ",".join("temp%d" % i for i in range(1, 7)) + "," +
          "curr_mA,vbus_V,power_mW,press_L,press_R,fail,tag\n")

buf = ""
n = 0
last = 0.0
with open(fn, 'w', encoding='utf-8-sig', newline='') as f:
    f.write(header)
    try:
        while True:
            try:
                chunk = cl.recv(8192).decode('utf-8')
            except (ConnectionAbortedError, ConnectionResetError):
                print("\nserver closed")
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
                pos = d.get('position', [None] * 6)
                vin = d.get('voltage', [None] * 6)
                tmp = d.get('temperature', [None] * 6)
                f.write("%.3f," % d['t'] +
                        ",".join(str(x) for x in pos) + "," +
                        ",".join(str(x) for x in vin) + "," +
                        ",".join(str(x) for x in tmp) + "," +
                        "%s,%s,%s,%s,%s,%s,%s\n" % (
                            d.get('curr_mA'), d.get('vbus_V'), d.get('power_mW'),
                            d.get('press_L'), d.get('press_R'),
                            d.get('fail', 0), tag[0]))
                n += 1
                now = time.time()
                if now - last > 0.5:
                    f.flush()
                    print("rows=%7d | I=%smA | temp5=%sC | P=(%s,%s) | pos6=%s | tag=%s     "
                          % (n, d.get('curr_mA'), tmp[4], d.get('press_L'),
                             d.get('press_R'), pos[5], tag[0]), end='\r')
                    last = now
    except KeyboardInterrupt:
        pass
    finally:
        cl.close()
        print("\ndone. %d rows saved: %s" % (n, fn))
