#!/usr/bin/env python3
# coding=utf-8
"""
로그 수신 + CSV 저장 (PC 쪽에서 실행)

log_server.py 가 보내는 JSON 을 받아 CSV 로 쓴다.
컬럼 순서를 sim_pick_place_logger.py 출력과 최대한 맞췄다.

    python3 log_receiver.py 192.168.0.xx --name test_0821_1

사용 중인 기존 수신 스크립트가 있다면 이걸 통째로 쓰지 말고,
아래 FIELDS 목록과 flatten() 부분만 옮겨 넣어도 된다.
"""
import argparse
import csv
import json
import socket
import sys
import time

PORT = 9999

# sim CSV 와 같은 순서. tag 뒤의 5개는 실물 전용 부가 정보.
FIELDS = (
    ['t']
    + ['pos%d' % i for i in range(1, 7)]
    + ['vin%d' % i for i in range(1, 7)]
    + ['temp%d' % i for i in range(1, 7)]
    + ['curr_mA', 'vbus_V', 'power_mW']
    + ['press_L', 'press_R', 'fail']
    + ['tag']                                    # <<< sim 과 동일 포맷
    + ['segment', 'phase', 'cube', 'level', 'cycle', 'target', 'tag_age']
)


def flatten(d):
    """서버가 보낸 dict -> CSV 한 행."""
    row = {'t': d.get('t')}

    pos = d.get('position') or [None] * 6
    vin = d.get('voltage') or [None] * 6
    tmp = d.get('temperature') or [None] * 6
    for i in range(6):
        row['pos%d' % (i + 1)] = pos[i] if i < len(pos) else None
        row['vin%d' % (i + 1)] = vin[i] if i < len(vin) else None
        row['temp%d' % (i + 1)] = tmp[i] if i < len(tmp) else None

    for k in ('curr_mA', 'vbus_V', 'power_mW', 'press_L', 'press_R', 'fail',
              'tag', 'segment', 'phase', 'cube', 'level', 'cycle',
              'target', 'tag_age'):
        row[k] = d.get(k)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('host', help='로봇 IP')
    p.add_argument('--port', type=int, default=PORT)
    p.add_argument('--name', default='test', help='파일명 접두어')
    a = p.parse_args()

    out = '%s_%s.csv' % (a.name, time.strftime('%Y%m%d_%H%M%S'))
    s = socket.create_connection((a.host, a.port))
    print('connected %s:%d -> %s' % (a.host, a.port, out))
    print('Ctrl-C 로 종료')

    f = open(out, 'w', newline='', encoding='utf-8-sig')
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
    w.writeheader()

    buf = ''
    n = 0
    last_tag = None
    t0 = time.time()
    try:
        while True:
            chunk = s.recv(8192).decode('utf-8', 'ignore')
            if not chunk:
                break
            buf += chunk
            while '\n' in buf:
                ln, buf = buf.split('\n', 1)
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                w.writerow(flatten(d))
                n += 1

                tg = d.get('tag')
                if tg != last_tag:            # 태그 전환을 눈으로 확인
                    last_tag = tg
                    print('\n[%7.2fs] %s' % (time.time() - t0, tg))
                if n % 50 == 0:
                    f.flush()
                    print('\r  rows %6d  %4.1fHz' % (n, n / (time.time() - t0)),
                          end='')
                    sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        s.close()
        print('\nsaved %s  rows=%d' % (out, n))


if __name__ == '__main__':
    main()