# sim_logic.py 결과로 발표용 그래프 2장 만들기
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sim_logic import run_batch, run_once, DT
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK-Regular' in f or 'NanumGothic' in f or 'malgun' in f.lower():
        font_manager.fontManager.addfont(f)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams['axes.unicode_minus'] = False

modes = ['none', 'track', 'warn', 'all']; names = ['기능 없음', '추적만', '경고·감속만', '기능 전부']
cols = ['#9aa0a6', '#5b8def', '#f2a33a', '#2e9d5b']
# 1) 비 오는 날 두 장면: 충돌 횟수, 최소 간격
for sc, title, fname in [('brake', '앞차 급정거', 'graph_rain_brake.png'),
                         ('slow', '앞차 감속 후 재출발', 'graph_rain_slow.png')]:
    rs = [run_batch(sc, 'rain', m) for m in modes]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    b = ax[0].bar(names, [r['충돌(20회 중)'] for r in rs], color=cols); ax[0].bar_label(b)
    ax[0].set_title('충돌 횟수 (20회 중)'); ax[0].set_ylim(0, 22)
    b = ax[1].bar(names, [r['평균 최소 간격(m)'] for r in rs], color=cols); ax[1].bar_label(b, fmt='%.1f m')
    ax[1].set_title('앞차와 가장 가까웠던 간격 (평균)')
    fig.suptitle(f'비 오는 날 {title} · 인식 확률 41% (분석 결과를 가정값으로 사용)')
    fig.tight_layout(); fig.savefig(fname, dpi=150)

# 2) 같은 1회(seed 0): 시간에 따른 속도와 간격
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for m, n, c in [('none', '기능 없음', '#9aa0a6'), ('all', '기능 전부', '#2e9d5b')]:
    L = run_once('brake', 'rain', m, seed=0)['log']
    t = [x['t'] for x in L]
    ax[0].plot(t, [x['v'] * 3.6 for x in L], color=c, label=n)
    ax[1].plot(t, [x['gap'] for x in L], color=c, label=n)
for a in ax: a.axvline(4, ls='--', color='k', lw=0.8); a.legend()
ax[0].set_title('내 차 속도 (km/h)'); ax[1].set_title('앞차와의 간격 (m)'); ax[1].axhline(0, color='r', lw=0.8)
ax[0].set_xlabel('시간 (초) · 점선 = 앞차 급브레이크'); ax[1].set_xlabel('시간 (초)')
fig.suptitle('같은 상황 1회 비교 (AI가 놓치는 순간은 두 차가 똑같음)')
fig.tight_layout(); fig.savefig('graph_one_run.png', dpi=150)

# 3) 인식률을 바꿔 가며 실험 (각 인식률마다 100회)
from sim_logic import sweep
ps = [x / 100 for x in range(20, 95, 5)]
xs = [p * 100 for p in ps]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for a, (sc, title) in zip(ax, [('slow', '앞차 감속 후 재출발'), ('brake', '앞차 급정거')]):
    a.plot(xs, sweep(sc, 'none', ps), 'o-', color='#9aa0a6', label='기능 없음')
    a.plot(xs, sweep(sc, 'all', ps), 'o-', color='#2e9d5b', label='기능 있음')
    for v, name in [(41, '비 41%'), (69, '맑음 69%')]:
        a.axvline(v, ls='--', color='k', lw=0.8)
        a.text(v + 1, 92, name, fontsize=9)
    a.set_title(title); a.set_xlabel('AI 인식률 (%)'); a.set_ylim(-3, 103); a.grid(alpha=0.3)
ax[0].set_ylabel('충돌 확률 (%, 각 100회)'); ax[0].legend(loc='center right')
fig.suptitle('AI 인식률에 따른 충돌 확률')
fig.tight_layout(); fig.savefig('graph_sweep.png', dpi=150)
