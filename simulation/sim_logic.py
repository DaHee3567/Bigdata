"""
RainGuard 시뮬레이션 판단 로직 (화면 없이 숫자만 계산)
- 분석 결과의 재현율(맑음 69%, 비 41%)을 'AI가 앞차를 알아챌 확률'로 사용
- 기능 없음(baseline) vs 기능 있음(improved)을 같은 상황에서 비교
"""
import random
from collections import deque

# ===== 1. 분석에서 가져온 값 (가정값) =====
P_DETECT = {'clear': 0.69, 'rain': 0.41}

# ===== 2. 시뮬레이션 설정 (팀에서 바꿔 볼 값) =====
DT = 0.1              # 0.1초마다 인식 판단 (초당 10번)
V_SET = 20.0          # 설정 속도 m/s (72km/h)
GAP0 = 40.0           # 처음 앞차와의 간격 m
D0 = 5.0              # 멈췄을 때 최소 간격 m
LEAD_BRAKE = 6.0      # 앞차 급브레이크 감속도 m/s^2
T_BRAKE = 4.0         # 앞차가 브레이크를 밟는 시각 s
T_LANE = 4.0          # 앞차가 차선을 바꿔 빠지는 시각 s
V_SLOW = 8.0          # (감속 장면) 앞차가 줄이는 속도 m/s (약 29km/h)
T_RESUME = 9.0        # (감속 장면) 앞차가 다시 가속하는 시각 s
T_END = 14.0          # 시뮬레이션 길이 s

# ===== 3. 개선 기능 설정 =====
HOLD_TIME = 0.5       # 추적 기억 시간 s
WARN_WINDOW = 10      # 경고 판단: 최근 10번(1초)
WARN_ON, WARN_OFF = 0.5, 0.7   # 인식 성공 비율이 0.5 미만이면 경고 켬, 0.7 이상이면 끔
TIME_GAP_NORMAL = 2.0 # 평소 목표 시간 간격 s
TIME_GAP_WARN = 3.0   # 경고 중 목표 시간 간격 s
V_SET_WARN = 0.85     # 경고 중 설정 속도 비율
COMFORT_DECEL = 3.0   # 서서히 감속할 때 최대 감속도 m/s^2
MAX_DECEL = 8.0       # 비상 제동 최대 감속도 m/s^2
MAX_ACCEL = 1.5       # 최대 가속도 m/s^2


def acc_accel(gap, v, v_lead, time_gap, comfort):
    """앞차를 따라가는 가속도 계산 (간격과 속도 차이로 결정)"""
    desired = D0 + time_gap * v
    a = 0.15 * (gap - desired) + 0.9 * (v_lead - v)
    # 곧 부딪힐 것 같으면 비상 제동
    closing = v - v_lead
    if closing > 0:
        a_req = closing ** 2 / (2 * max(gap - D0, 0.5))
        if a_req > COMFORT_DECEL:
            return -min(a_req * 1.2, MAX_DECEL)
    low = -COMFORT_DECEL if comfort else -MAX_DECEL
    return max(low, min(MAX_ACCEL, a))


MODES = {'none': (False, False), 'track': (True, False), 'warn': (False, True), 'all': (True, True)}
SCENE_NAME = {'slow': '앞차 감속 후 재출발', 'brake': '앞차 급정거', 'lane': '앞차 차선 변경'}
MODE_NAME = {'none': '기능 없음', 'track': '추적만', 'warn': '경고·감속만', 'all': '기능 전부'}


def run_once(scenario, weather, mode, seed=None, p=None):
    """한 번 실행. scenario: 'slow'(앞차 감속 후 재출발), 'brake'(앞차 급정거), 'lane'(앞차 차선 변경)
    mode: 'none' / 'track' / 'warn' / 'all'  (같은 seed면 AI가 놓치는 순간이 똑같음)"""
    use_track, use_warn = MODES[mode]
    improved = use_track or use_warn
    rng = random.Random(seed)
    if p is None:
        p = P_DETECT[weather]   # 따로 안 주면 분석 결과(맑음 69%, 비 41%) 사용
    v, v_lead, gap = V_SET, V_SET, GAP0
    lead_present = True
    t, collided = 0.0, False
    min_gap, speeds = gap, []
    x_me = 0.0                     # 내 차 위치 m (화면용)
    decels, ghost, track_steps = [], 0.0, 0
    # 기능 있음 상태
    hist = deque(maxlen=WARN_WINDOW)
    warning = False
    est_gap = est_v = None
    last_seen = None
    hold = False      # 정지 유지: 멈춘 앞차 뒤에서 한 번 서면 계속 서 있음 (두 차 공통 기본 기능)
    state = '정상'
    log = []

    while t < T_END:
        # --- 앞차 움직임 ---
        if scenario == 'brake' and t >= T_BRAKE:
            v_lead = max(0.0, v_lead - LEAD_BRAKE * DT)
        if scenario == 'slow':   # 앞차가 급감속했다가 다시 달림
            if T_BRAKE <= t < T_RESUME:
                v_lead = max(V_SLOW, v_lead - LEAD_BRAKE * DT)
            elif t >= T_RESUME:
                v_lead = min(V_SET, v_lead + MAX_ACCEL * DT)
        if scenario == 'lane' and t >= T_LANE:
            lead_present = False

        # --- AI 인식: 앞차가 있을 때만 확률 p로 알아챔 ---
        detected = lead_present and (rng.random() < p)

        if not improved:
            # 기능 없음: 지금 알아챈 앞차에만 반응
            if detected:
                a = acc_accel(gap, v, v_lead, TIME_GAP_NORMAL, comfort=False)
            else:
                a = MAX_ACCEL if v < V_SET else 0.0
            state = '인식 중' if detected else '놓침'
        else:
            # 기능 있음 (1) 추적
            if detected:
                est_gap, est_v, last_seen = gap, v_lead, t
                hist.append(1)
                state = '인식 중'
            else:
                if lead_present:
                    hist.append(0)
                if use_track and last_seen is not None and (t - last_seen) <= HOLD_TIME:
                    est_gap = est_gap + (est_v - v) * DT   # 마지막 속도로 위치 추정
                    state = '추적 중'
                else:
                    est_gap = est_v = last_seen = None
                    state = '놓침'
                    if not lead_present:
                        hist.clear()
            # (2) 경고
            if use_warn and len(hist) >= WARN_WINDOW // 2:
                ratio = sum(hist) / len(hist)
                if ratio < WARN_ON:
                    warning = True
                elif ratio >= WARN_OFF:
                    warning = False
            if not lead_present and last_seen is None:
                warning = False
            # (3)(4) 서서히 감속 + 간격 확대
            tg = TIME_GAP_WARN if warning else TIME_GAP_NORMAL
            vs = V_SET * (V_SET_WARN if warning else 1.0)
            if est_gap is not None:
                # 위험할 때 필요한 제동은 그대로(기능 없음과 같은 세기까지) 쓰고,
                # 경고 때문에 '추가로' 줄이는 속도·간격은 약하게(최대 3 m/s²)만 줄임
                a_need = acc_accel(est_gap, v, est_v, TIME_GAP_NORMAL, comfort=False)
                a_warn = max(-COMFORT_DECEL, acc_accel(est_gap, v, est_v, tg, comfort=True))
                a = min(a_need, a_warn)
                if v > vs:
                    a = min(a, -0.5)
            elif warning:
                # 경고 중 앞차가 안 보이면: 다시 가속하지 않고 천천히 줄임
                a = -0.8 if v > vs else 0.0
            else:
                a = (MAX_ACCEL if v < vs else (-0.8 if v > vs else 0.0))
            if warning and state != '추적 중':
                state = '인식 불안정' if state == '놓침' else state

        # --- 정지 유지 (두 차 공통) ---
        # AI가 알아챈 앞차가 멈춰 있고 내 차도 거의 섰으면 그 자리에 정지
        if detected and v_lead < 0.5 and v < 2.0:     # 2 m/s(약 7 km/h) 이하
            hold = True
        if hold:
            a = min(a, -COMFORT_DECEL)   # 부드럽게 마저 세우고 그대로 정지

        # --- 내 차 이동 ---
        v_before = v
        v = max(0.0, v + a * DT)
        decels.append((v_before - v) / DT)
        if scenario == 'lane' and not lead_present and state == '추적 중':
            ghost += DT
        gap += (v_lead - v) * DT   # 앞차가 빠져도 위치는 계속 계산(화면용)
        if lead_present:
            min_gap = min(min_gap, gap)
            if gap <= 0:
                collided = True
                break
        if state == '추적 중':
            track_steps += 1
        speeds.append(v)
        x_me += v * DT
        log.append({
            't': round(t, 1),                     # 시간 s
            'v': round(v, 2),                     # 내 차 속도 m/s
            'gap': round(gap, 1) if lead_present else None,   # 앞차 간격 m (빠지면 None)
            'x_me': round(x_me, 2),               # 내 차 위치 m
            'x_lead': round(x_me + gap, 2),       # 앞차 위치 m
            'v_lead': round(v_lead, 2),           # 앞차 속도 m/s
            'lead_in_lane': lead_present,         # 앞차가 내 차선에 있는지
            'state': state,                       # 인식 중 / 추적 중 / 놓침 / 인식 불안정
            'warning': warning,                   # 경고 켜짐 여부
            'detected': detected,                 # 이번 0.1초에 AI가 알아챘는지
            'accel': round(a, 2),                 # 가속도 m/s² (음수 = 브레이크)
        })
        t += DT

    after = [s for i, s in enumerate(speeds) if i * DT >= 5.0]
    return {'collided': collided, 'min_gap': max(min_gap, 0.0) if scenario != 'lane' else None,
            'avg_speed_after': sum(after) / len(after) if after else 0.0,
            'impact_speed': v if collided else 0.0,
            'max_decel': max(decels) if decels else 0.0,              # 가장 세게 밟은 브레이크
            'hard_brake_time': sum(DT for d in decels if d > COMFORT_DECEL + 0.01),  # 급제동한 시간(초)
            'track_time': track_steps * DT,                           # 추적으로 버틴 시간(초)
            'ghost_time': ghost,                                      # 앞차가 빠졌는데 추적한 시간(초)
            'log': log}


def run_batch(scenario, weather, mode, n=20, seed0=0):
    """같은 seed 0~19로 20번 반복 → 기능 유무와 상관없이 놓치는 순간이 똑같은 공정 비교"""
    rs = [run_once(scenario, weather, mode, seed=seed0 + i) for i in range(n)]
    c = sum(r['collided'] for r in rs)
    avg = lambda k: round(sum(r[k] for r in rs) / n, 2)
    return {
        '상황': SCENE_NAME[scenario],
        '날씨': '맑음' if weather == 'clear' else '비',
        '기능': MODE_NAME[mode],
        '충돌(20회 중)': c,
        '평균 최소 간격(m)': avg('min_gap') if scenario != 'lane' else None,
        '충돌 시 속도(m/s)': round(sum(r['impact_speed'] for r in rs if r['collided']) / max(1, c), 1),
        '최대 감속(m/s²)': avg('max_decel'),
        '급제동 시간(s)': avg('hard_brake_time'),
        '추적으로 버틴 시간(s)': avg('track_time'),
        '빠진 앞차 추적(s)': avg('ghost_time') if scenario == 'lane' else None,
        '5초 이후 평균 속도(m/s)': avg('avg_speed_after'),
    }


def sweep(scenario, mode, ps, n=100):
    """인식률 p를 바꿔 가며 n번씩 돌려 충돌 확률(%)을 계산"""
    return [100 * sum(run_once(scenario, 'rain', mode, seed=i, p=p)['collided'] for i in range(n)) / n
            for p in ps]


if __name__ == '__main__':
    import pandas as pd
    rows = [run_batch(sc, w, m) for sc in ['slow', 'brake', 'lane'] for w in ['clear', 'rain']
            for m in ['none', 'track', 'warn', 'all']]
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    print(df.to_string(index=False))
    df.to_csv('sim_results.csv', index=False, encoding='utf-8-sig')
