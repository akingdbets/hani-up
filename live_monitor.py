#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
live_monitor.py — 실시간 이상 감지 + FCM 푸시 (시연용)

    python live_monitor.py 192.168.100.2 --model model.npz \
        --fcm-key serviceAccount.json --fcm-project my-project-id

구조
  1층 (즉각판단)  매 샘플 0.1초. 전류/전압/온도 임계 초과 -> 즉시 경보
  2층 (패턴판단)  페이즈 종료 시. 학습된 정상 프로파일과의 마할라노비스 거리

손으로 관절을 막으면 저항 토크가 늘어 전류가 튀고 위치 오차가 생긴다.
1층이 먼저 잡고(0.1초), 2층이 구간 종료 시 확증한다.

FCM 은 HTTP v1 API (OAuth2 / 서비스 계정) 를 쓴다. 구 legacy 서버키는 폐지됐다.
google-auth 가 없으면 콘솔 경보만 동작한다.
"""
import argparse
import csv
import json
import os
import socket
import sys
import threading
import time
from collections import deque

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline import feat_one, FEATCOLS, PHASES          # noqa: E402

# ── 1층 임계값 (2026-08-22 실측 51사이클 근거) ───────────────────────
L1 = dict(
    curr_max=1400,        # 관측 최대 1308
    vbus_min=7.20,        # 관측 최소 7.33
    vin_min=5400,         # 관측 최소 5651
    temp_max={1: 76, 2: 64, 3: 65, 4: 63, 5: 71, 6: 67},   # p99 + 15
)
L1_HOLD = 3               # 연속 N 샘플 위반해야 경보 (순간 노이즈 무시)

C = dict(R='\033[91m', Y='\033[93m', G='\033[92m', B='\033[94m',
         W='\033[97m', D='\033[0m', BOLD='\033[1m')


# ══════════════════════════════════════════════════════════════════
class FCM:
    """Firebase Cloud Messaging HTTP v1. 토픽 발행 방식."""

    def __init__(self, key_path, project_id, topic='robot_alerts'):
        self.ok = False
        self.topic = topic
        self.project = project_id
        if not key_path or not project_id:
            print('[FCM] 미설정 — 콘솔 경보만 동작합니다')
            return
        try:
            from google.oauth2 import service_account
            import google.auth.transport.requests
            import requests
            self.requests = requests
            self._areq = google.auth.transport.requests.Request()
            self.creds = service_account.Credentials.from_service_account_file(
                key_path,
                scopes=['https://www.googleapis.com/auth/firebase.messaging'])
            self.creds.refresh(self._areq)
            self.ok = True
            print('[FCM] 준비 완료 — project=%s topic=%s' % (project_id, topic))
        except ImportError:
            print('[FCM] 라이브러리 없음. 설치: '
                  'pip install google-auth requests')
        except Exception as e:
            print('[FCM] 초기화 실패: %s' % e)

    def send(self, title, body, data=None):
        if not self.ok:
            return False
        try:
            if not self.creds.valid:
                self.creds.refresh(self._areq)
            msg = {
                'message': {
                    'topic': self.topic,
                    'notification': {'title': title, 'body': body},
                    'data': {k: str(v) for k, v in (data or {}).items()},
                    'android': {'priority': 'HIGH',
                                'notification': {'channel_id': 'robot_alert',
                                                 'sound': 'default'}},
                }
            }
            r = self.requests.post(
                'https://fcm.googleapis.com/v1/projects/%s/messages:send'
                % self.project,
                headers={'Authorization': 'Bearer %s' % self.creds.token,
                         'Content-Type': 'application/json; UTF-8'},
                json=msg, timeout=5)
            if r.status_code != 200:
                print('\n[FCM] 전송 실패 %d: %s' % (r.status_code, r.text[:200]))
                return False
            return True
        except Exception as e:
            print('\n[FCM] 예외: %s' % e)
            return False


# ══════════════════════════════════════════════════════════════════
class Detector:
    def __init__(self, model_path, k=1.0):
        z = np.load(model_path, allow_pickle=True)
        M = json.loads(str(z['model']))
        self.M = {}
        for p, v in M.items():
            self.M[p] = dict(mu=np.array(v['mu']), P=np.array(v['P']),
                             keep=np.array(v['keep'], dtype=bool),
                             thr=(v['thr'] or 3.0) * k)
        print('[모델] 페이즈 %d개 로드' % len(self.M))
        for p in PHASES:
            if p in self.M:
                print('   %-16s 임계 %.2f' % (p, self.M[p]['thr']))

    def score(self, phase, block):
        m = self.M.get(phase)
        if m is None or len(block) < 3:
            return None, None
        x = pd.DataFrame(block)
        x['_rt'] = x.t - x.t.min()
        try:
            f = feat_one(x)
        except Exception:
            return None, None
        v = np.array([f[c] for c in FEATCOLS], dtype=float)[m['keep']]
        if not np.isfinite(v).all():
            return None, None
        d = v - m['mu']
        return float(np.sqrt(max(d @ m['P'] @ d, 0))), m['thr']


# ══════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('host')
    ap.add_argument('--port', type=int, default=9999)
    ap.add_argument('--model', default='model.npz')
    ap.add_argument('--name', default='live')
    ap.add_argument('--fcm-key', default=None, help='서비스 계정 JSON 경로')
    ap.add_argument('--fcm-project', default=None, help='Firebase 프로젝트 ID')
    ap.add_argument('--fcm-topic', default='robot_alerts')
    ap.add_argument('--sensitivity', type=float, default=1.0,
                    help='2층 임계 배율. 낮출수록 민감 (시연 0.8 권장)')
    ap.add_argument('--cooldown', type=float, default=6.0, help='알림 최소 간격(초)')
    ap.add_argument('--no-l1', action='store_true', help='1층 끄기')
    a = ap.parse_args()

    det = Detector(a.model, k=a.sensitivity)
    fcm = FCM(a.fcm_key, a.fcm_project, a.fcm_topic)

    out = '%s_%s.csv' % (a.name, time.strftime('%Y%m%d_%H%M%S'))
    fout = open(out, 'w', newline='', encoding='utf-8-sig')
    W = None

    s = socket.create_connection((a.host, a.port))
    print('\n%s접속 %s:%d  ->  %s%s' % (C['G'], a.host, a.port, out, C['D']))
    print('%s%s감시 시작 — Ctrl-C 종료%s\n' % (C['BOLD'], C['W'], C['D']))

    buf = ''
    block, cur_phase = [], None
    last_alert = 0.0
    l1_streak = 0
    n = 0
    alerts = 0
    state_bad = False
    recent = deque(maxlen=5)

    def alert(kind, title, body, data, color):
        nonlocal last_alert, alerts
        now = time.time()
        print('\n%s%s%s  %s%s' % (color, C['BOLD'], title, body, C['D']))
        if now - last_alert < a.cooldown:
            print('   (쿨다운 중 — 푸시 생략)')
            return
        last_alert = now
        alerts += 1
        if fcm.send(title, body, data):
            print('   %s✓ 푸시 전송%s' % (C['G'], C['D']))

    try:
        while True:
            chunk = s.recv(8192).decode('utf-8', 'ignore')
            if not chunk:
                break
            buf += chunk
            while '\n' in buf:
                ln, buf = buf.split('\n', 1)
                if not ln.strip():
                    continue
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                n += 1

                # ── CSV 저장 ─────────────────────────────────────
                flat = {'t': d.get('t')}
                for i, key in enumerate(['position', 'voltage', 'temperature']):
                    arr = d.get(key) or [None] * 6
                    pre = ['pos', 'vin', 'temp'][i]
                    for j in range(6):
                        flat['%s%d' % (pre, j + 1)] = arr[j] if j < len(arr) else None
                for k in ('curr_mA', 'vbus_V', 'power_mW', 'press_L', 'press_R',
                          'fail', 'tag', 'segment', 'phase', 'cube', 'level',
                          'cycle', 'target', 'tag_age'):
                    flat[k] = d.get(k)
                if W is None:
                    W = csv.DictWriter(fout, fieldnames=list(flat), extrasaction='ignore')
                    W.writeheader()
                W.writerow(flat)

                # ── 1층: 즉각 판단 ───────────────────────────────
                if not a.no_l1:
                    hits = []
                    cu = flat.get('curr_mA')
                    if cu and cu > L1['curr_max']:
                        hits.append('전류 %.0f mA (>%d)' % (cu, L1['curr_max']))
                    vb = flat.get('vbus_V')
                    if vb and vb < L1['vbus_min']:
                        hits.append('버스전압 %.2f V (<%.2f)' % (vb, L1['vbus_min']))
                    for j in range(1, 7):
                        tv = flat.get('temp%d' % j)
                        if tv and tv > L1['temp_max'][j]:
                            hits.append('서보%d 온도 %d°C' % (j, tv))
                        vv = flat.get('vin%d' % j)
                        if vv and vv < L1['vin_min']:
                            hits.append('서보%d 전압 %d mV' % (j, vv))
                    if hits:
                        l1_streak += 1
                        if l1_streak == L1_HOLD:
                            alert('L1', '🚨 [1층] 즉각 이상',
                                  ' / '.join(hits[:2]),
                                  dict(layer=1, phase=flat.get('phase'),
                                       detail=' / '.join(hits)), C['R'])
                    else:
                        l1_streak = 0

                # ── 2층: 페이즈 종료 시 판정 ─────────────────────
                ph = flat.get('phase')
                if ph != cur_phase:
                    if cur_phase in PHASES and len(block) >= 3:
                        sc, thr = det.score(cur_phase, block)
                        if sc is not None:
                            recent.append(sc)
                            bad = sc > thr
                            r = min(sc / thr, 2.5)
                            bar = ('█' * int(r * 18)).ljust(45)
                            col = C['R'] if bad else (C['Y'] if r > .7 else C['G'])
                            print('\r%s%-16s %5.2f /%5.2f %s%s%s'
                                  % (col, cur_phase, sc, thr, bar, C['D'], ''),
                                  flush=True)
                            if bad:
                                state_bad = True
                                alert('L2', '⚠️ [2층] 패턴 이상 감지',
                                      '%s 구간 · 점수 %.2f (정상 기준 %.2f)'
                                      % (cur_phase, sc, thr),
                                      dict(layer=2, phase=cur_phase,
                                           score=round(sc, 2), thr=round(thr, 2),
                                           cycle=flat.get('cycle')), C['R'])
                            elif state_bad and len(recent) >= 3 and \
                                    all(v < thr for v in list(recent)[-3:]):
                                state_bad = False
                                print('%s   ✓ 정상 복귀%s' % (C['G'], C['D']))
                    block, cur_phase = [], ph
                block.append(flat)

                if n % 20 == 0:
                    fout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        fout.close()
        s.close()
        print('\n\n저장 %s  행 %d  경보 %d회' % (out, n, alerts))


if __name__ == '__main__':
    main()