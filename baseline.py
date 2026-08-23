#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
baseline.py — 2층(패턴 판단) 베이스라인: 페이즈 조건부 Mahalanobis

설계 근거
  - 파형 매칭 불가: 페이즈가 0.7~2초 x 10Hz = 7~20 샘플. 사이클 간 파형
    상관 중앙값 0.33. 윈도우 기반(USAD/TranAD)이 성립하지 않는다.
  - 그래서 페이즈별 '스칼라 특징 벡터'를 쓴다. 실물 CV 4~19% 로 안정적.
  - 소요시간은 rospy.sleep 고정값이라 열화를 못 담는다 -> 대신
    '구간 종료 시점 위치'를 넣는다. 서보가 느려지면 정해진 시간 안에
    목표에 못 가서 끝점이 어긋난다.
  - n 이 작으므로 full covariance 불가 -> shrinkage.

사용:
    python baseline.py fit  newtest_0821_*.csv --out model.npz
    python baseline.py score model.npz  new_run.csv
"""
import argparse
import glob
import json
import sys

import numpy as np
import pandas as pd

# sim 과 공통인 12개 페이즈만 사용 (aim/adjust 는 비전 구간이라 제외)
PHASES = ['approach', 'descend', 'align', 'grasp', 'lift', 'home',
          'rotate_place', 'place_approach', 'place_descend', 'release',
          'place_retreat', 'recover']
JOINTS = [3, 4, 5, 6]          # 팔 관절 (1=그리퍼, 2=손목회전은 별도)


# ══════════════════════════════════════════════════════════════════
def load(patterns):
    fs = sorted({f for p in patterns for f in glob.glob(p)})
    if not fs:
        sys.exit('CSV 없음: %s' % patterns)
    D = []
    for f in fs:
        d = pd.read_csv(f)
        d['_src'] = f
        D.append(d)
    a = pd.concat(D, ignore_index=True)
    if 'phase' not in a.columns:
        sys.exit('phase 컬럼 없음 — 태그가 들어간 CSV 인지 확인')
    a['_rt'] = a.groupby('_src').t.transform(lambda s: s - s.min())
    a['_blk'] = ((a.tag != a.tag.shift()) | (a._src != a._src.shift())).cumsum()
    # 사이클 키: cycle 번호는 pallezting 재시작 시 초기화되므로 파일명과 묶는다
    a['_key'] = a._src + '#' + a.cycle.astype('Int64').astype(str)
    return a, fs


HOLD = ['lift', 'home', 'rotate_place', 'place_approach', 'place_descend']


def grip_failed(a, med_thr=500, verbose=True):
    """운반 구간 압력 중앙값으로 파지 실패를 판정한다.

    press 센서는 실물에만 있으므로 '입력'이 아니라 '라벨'로 쓴다.
    fail 컬럼이 전부 0 이라 이게 지금 유일한 정답 라벨이다.

    ★ 임계값 근거 (실측 0822, 50 사이클)
        정상 파지 : 중앙값 793 ~ 858
        완전 실패 : 중앙값  98 ~ 184
        부분 파지 : 중앙값 206 ~ 207   <- 큐브를 겨우 걸친 상태
      '압력 0 비율' 로 판정하면 부분 파지를 놓친다(0비율 0.03~0.14).
      중앙값 기준이면 500 근처에 큰 간극이 있어 깔끔하게 갈린다.
    """
    if 'press_L' not in a.columns:
        return set()
    p = a[['press_L', 'press_R']].max(axis=1)
    h = a[a.phase.isin(HOLD)].copy()
    h['_p'] = p[h.index]
    bad = set()
    for k, x in h.groupby('_key'):
        if len(x) < 20:
            continue
        if x._p.median() < med_thr:
            bad.add(k)
    if verbose and bad:
        print('  [파지실패] %d 사이클 제외: %s'
              % (len(bad), ', '.join(sorted(b.split('#')[0][-12:] + '#' + b.split('#')[1]
                                            for b in bad))))
    return bad


def features(a, verbose=True):
    """(cycle, phase) 하나당 특징 벡터 1개.

    위생 처리 3가지 — 이거 안 하면 잘린 구간이 이상치로 잡힌다:
      1) 각 파일의 첫/마지막 블록 제거 (로깅 시작·종료 시점에 잘림)
      2) 같은 페이즈 중앙값의 60% 미만 길이 블록 제거 (부분 기록)
      3) 위치 결측(NaN) 블록 제거 (서보 판독 실패)
    """
    bad_cycles = grip_failed(a, verbose=verbose)
    edge = set(a.groupby('_src')._blk.min()) | set(a.groupby('_src')._blk.max())
    dur = a.groupby('_blk').agg(ph=('phase', 'first'),
                                d=('_rt', lambda v: v.max() - v.min()))
    med = dur.groupby('ph').d.median()

    rows, drop = [], {'edge': 0, 'short': 0, 'nan': 0, 'grip': 0}
    for blk, x in a.groupby('_blk'):
        p = x.phase.iloc[0]
        if p not in PHASES or len(x) < 3:
            continue
        if x._key.iloc[0] in bad_cycles:
            drop['grip'] += 1
            continue
        if blk in edge:
            drop['edge'] += 1
            continue
        if (x._rt.max() - x._rt.min()) < 0.6 * med.get(p, 0):
            drop['short'] += 1
            continue
        pcols = ['pos%d' % j for j in JOINTS]
        if x[pcols + ['curr_mA', 'vbus_V']].isna().any().any():
            drop['nan'] += 1
            continue
        f = feat_one(x)
        f.update(phase=p, cycle=x.cycle.iloc[0],
                 src=x._src.iloc[0], key=x._key.iloc[0])
        rows.append(f)
    if verbose:
        print('  [위생] 제외 — 파지실패 %d, 파일경계 %d, 길이미달 %d, 결측 %d'
              % (drop['grip'], drop['edge'], drop['short'], drop['nan']))
    return pd.DataFrame(rows)


def feat_one(x):
    """블록 하나(한 페이즈 구간) -> 특징 딕셔너리.

    baseline 학습과 live_monitor 추론이 반드시 같은 식을 쓰도록 한 곳에 둔다.
    x 는 _rt(구간내 상대시각) 컬럼을 가진 DataFrame.
    """
    c = x.curr_mA.values.astype(float)
    dt = np.median(np.diff(x._rt.values)) if len(x) > 1 else 0.1
    f = {
        'c_mean': c.mean(),
        'c_max': c.max(),
        'c_std': c.std(),
        'c_int': c.sum() * dt,
        'p_mean': x.power_mW.mean(),
        'v_min': x.vbus_V.min(),
        'v_drop': x.vbus_V.max() - x.vbus_V.min(),
        'dur': x._rt.max() - x._rt.min(),
    }
    for j in JOINTS:
        f['end%d' % j] = float(x['pos%d' % j].iloc[-1])
        f['rng%d' % j] = float(x['pos%d' % j].max() - x['pos%d' % j].min())
    return f


FEATCOLS = (['c_mean', 'c_max', 'c_std', 'c_int', 'p_mean', 'v_min',
             'v_drop', 'dur']
            + ['end%d' % j for j in JOINTS] + ['rng%d' % j for j in JOINTS])


def shrunk_cov(X, alpha=None):
    """Ledoit-Wolf 유사 수축. n < d 여도 역행렬이 존재하도록."""
    n, d = X.shape
    S = np.cov(X, rowvar=False)
    if d == 1:
        S = np.array([[float(S)]])
    mu = np.trace(S) / d
    if alpha is None:                      # n 이 작을수록 강하게 수축
        alpha = float(np.clip(d / max(n, 1) * 0.5, 0.15, 0.9))
    return (1 - alpha) * S + alpha * mu * np.eye(d), alpha


def fit(F, min_n=6, quiet=False):
    model = {}
    for p in PHASES:
        g = F[F.phase == p]
        if len(g) < min_n:
            if not quiet:
                print('  [skip] %-16s n=%d (< %d)' % (p, len(g), min_n))
            continue
        X = g[FEATCOLS].values.astype(float)
        keep = X.std(axis=0) > 1e-9        # 상수 특징 제거
        X = X[:, keep]
        mu = X.mean(axis=0)
        S, al = shrunk_cov(X - mu)
        model[p] = dict(mu=mu, P=np.linalg.pinv(S), keep=keep, n=len(g), alpha=al)
    return model


def mahal(model, F):
    out = []
    for _, r in F.iterrows():
        m = model.get(r.phase)
        if m is None:
            continue
        x = r[FEATCOLS].values.astype(float)[m['keep']]
        d = x - m['mu']
        out.append(dict(cycle=r.cycle, src=r.src, key=r.key, phase=r.phase,
                        score=float(np.sqrt(max(d @ m['P'] @ d, 0)))))
    return pd.DataFrame(out)


def loo_scores(F):
    """Leave-one-out: 자기 자신을 뺀 모델로 채점 -> 낙관 편향 제거."""
    res = []
    for i in range(len(F)):
        tr = F.drop(F.index[i])
        te = F.iloc[[i]]
        m = fit(tr, min_n=4, quiet=True)
        s = mahal(m, te)
        if len(s):
            res.append(s.iloc[0])
    return pd.DataFrame(res)


# ══════════════════════════════════════════════════════════════════
def cmd_fit(a):
    df, fs = load(a.csv)
    F = features(df)
    print('파일 %d개, 특징 벡터 %d개 (사이클 %d, 페이즈 %d)'
          % (len(fs), len(F), F.cycle.nunique(), F.phase.nunique()))
    print()
    print('페이즈별 학습 표본 수')
    for p in PHASES:
        print('  %-16s %d' % (p, (F.phase == p).sum()))
    print()

    print('LOO 점수 (자기 자신 제외하고 채점 — 낙관 편향 없음)')
    L = loo_scores(F)
    print('%-16s %5s %8s %8s %8s' % ('phase', 'n', '중앙값', '95%', '최대'))
    print('-' * 50)
    thr = {}
    for p in PHASES:
        s = L[L.phase == p].score
        if len(s) < 3:
            continue
        thr[p] = float(np.percentile(s, 95))
        print('%-16s %5d %8.2f %8.2f %8.2f'
              % (p, len(s), s.median(), np.percentile(s, 95), s.max()))

    model = fit(F)
    np.savez(a.out, model=json.dumps(
        {p: dict(mu=m['mu'].tolist(), P=m['P'].tolist(),
                 keep=m['keep'].tolist(), n=m['n'], alpha=m['alpha'],
                 thr=thr.get(p)) for p, m in model.items()}),
        featcols=json.dumps(FEATCOLS))
    print('\n저장: %s  (페이즈 %d개)' % (a.out, len(model)))

    print()
    print('사이클 단위 종합 점수 (페이즈 점수의 최대값)')
    cyc = L.groupby(['key']).score.max().reset_index()
    for _, r in cyc.iterrows():
        bar = '#' * int(r.score * 3)
        print('  %-34s %6.2f %s' % (r.key.split('-')[-1][:34], r.score, bar))
    print()
    print('  정상 사이클 최대 점수 = %.2f  -> 임계치 후보 %.2f (x1.3)'
          % (cyc.score.max(), cyc.score.max() * 1.3))


def cmd_score(a):
    z = np.load(a.model, allow_pickle=True)
    M = json.loads(str(z['model']))
    model = {p: dict(mu=np.array(v['mu']), P=np.array(v['P']),
                     keep=np.array(v['keep'], dtype=bool),
                     n=v['n'], alpha=v['alpha'], thr=v['thr'])
             for p, v in M.items()}
    df, _ = load(a.csv)
    F = features(df)
    S = mahal(model, F)
    S['thr'] = S.phase.map({p: m['thr'] for p, m in model.items()})
    S['이상'] = np.where(S.score > S.thr, 'YES', '')
    print(S.to_string(index=False))
    print()
    cyc = S.groupby('cycle').score.max()
    print('사이클별 최대 점수')
    for c, v in cyc.items():
        print('  cycle %-4s %6.2f %s' % (c, v, '#' * int(v * 3)))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fit')
    f.add_argument('csv', nargs='+')
    f.add_argument('--out', default='model.npz')
    f.set_defaults(func=cmd_fit)
    s = sub.add_parser('score')
    s.add_argument('model')
    s.add_argument('csv', nargs='+')
    s.set_defaults(func=cmd_score)
    a = p.parse_args()
    a.func(a)


if __name__ == '__main__':
    main()