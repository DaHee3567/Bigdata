"""
RainGuard 시뮬레이션 화면 (A: 화면 / B: 로직 연결)
- 화면 모양: 팀원 코드 기반
- 차 위치·속도·인식 상태·경고: sim_logic.py가 계산한 값을 그대로 사용
조작: SPACE 일시정지 / ENTER 결과 화면 / 1 감속 후 재출발 / 2 급정거 / 3 맑음 급정거 / R 다시 시작 / ESC 종료
"""
import pygame
import random
import sys
from sim_logic import run_once, run_batch, P_DETECT, DT, SCENE_NAME

pygame.init()

W, H = 1280, 760
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("RainGuard Simulator")
clock = pygame.time.Clock()

FONT_NAMES = "malgungothic,applegothic,nanumgothic,notosanscjkkr"
font = pygame.font.SysFont(FONT_NAMES, 20)
small = pygame.font.SysFont(FONT_NAMES, 15)
big = pygame.font.SysFont(FONT_NAMES, 30)
huge = pygame.font.SysFont(FONT_NAMES, 44)

BG = (22, 27, 34)
WHITE = (240, 243, 247)
GRAY = (150, 158, 168)
GREEN = (55, 220, 125)
ORANGE = (255, 165, 55)
RED = (255, 75, 75)

SEED = 0          # 왼쪽·오른쪽 모두 같은 seed → AI가 놓치는 순간이 똑같음
SCALE = 5         # 1m = 5픽셀
CAR_H = 72

rain = [[random.randint(0, W), random.randint(100, H), random.randint(5, 12)]
        for _ in range(150)]


def text(msg, x, y, color=WHITE, f=font):
    screen.blit(f.render(msg, True, color), (x, y))


def text_center(msg, cx, y, color=WHITE, f=font):
    img = f.render(msg, True, color)
    screen.blit(img, (cx - img.get_width() // 2, y))


def draw_car(x, y, color, width=44, height=CAR_H, brake=False):
    pygame.draw.rect(screen, color,
                     (int(x - width // 2), int(y - height // 2), width, height),
                     border_radius=9)
    pygame.draw.rect(screen, (205, 215, 225),
                     (int(x - width // 2 + 6), int(y - height // 2 + 10), width - 12, 17),
                     border_radius=4)
    light = RED if brake else (130, 45, 45)
    pygame.draw.rect(screen, light, (int(x - width // 2 + 5), int(y + height // 2 - 10), 8, 5))
    pygame.draw.rect(screen, light, (int(x + width // 2 - 13), int(y + height // 2 - 10), 8, 5))


def draw_dashed_rect(color, rect, dash=8, width=3):
    x, y, w, h = rect
    for sx in range(x, x + w, dash * 2):
        ex = min(sx + dash, x + w)
        pygame.draw.line(screen, color, (sx, y), (ex, y), width)
        pygame.draw.line(screen, color, (sx, y + h), (ex, y + h), width)
    for sy in range(y, y + h, dash * 2):
        ey = min(sy + dash, y + h)
        pygame.draw.line(screen, color, (x, sy), (x, ey), width)
        pygame.draw.line(screen, color, (x + w, sy), (x + w, ey), width)


# ===== 로직 결과 불러오기 =====
# 시연 장면: 키 1, 2, 3
SCENES = {1: ('slow', 'rain'), 2: ('brake', 'rain'), 3: ('brake', 'clear')}


def load_scene(scene, weather):
    left = run_once(scene, weather, 'none', seed=SEED)
    right = run_once(scene, weather, 'all', seed=SEED)
    return left, right


def load_results():
    return {k: (run_batch(sc, w, 'none'), run_batch(sc, w, 'all')) for k, (sc, w) in SCENES.items()}


def draw_panel(x, title, enabled, run, frame, weather):
    panel_w = 620
    road_x, road_y = x + 45, 145
    road_w, road_h = panel_w - 90, 490

    pygame.draw.rect(screen, (35, 41, 49), (x, 85, panel_w, 645), border_radius=12)
    text(title, x + 20, 100, WHITE, big)

    log = run['log']
    crashed = run['collided'] and frame >= len(log) - 1
    s = log[min(frame, len(log) - 1)]       # 지금 0.1초의 기록

    # 도로 (내 차가 달린 거리만큼 차선이 흘러감 → 멈추면 차선도 멈춤)
    pygame.draw.rect(screen, (65, 70, 76), (road_x, road_y, road_w, road_h))
    clip = screen.get_clip()
    screen.set_clip((road_x, road_y, road_w, road_h))
    lane_w = road_w // 3
    offset = int(s['x_me'] * SCALE) % 45
    for i in (1, 2):
        lx = road_x + i * lane_w
        for yy in range(road_y - 45 + offset, road_y + road_h, 45):
            pygame.draw.rect(screen, (220, 220, 210), (lx - 2, yy, 4, 23))

    center_x = road_x + road_w // 2
    own_y = road_y + road_h - 65
    gap = 0.0 if crashed else s['gap']
    front_y = own_y - (gap * SCALE + CAR_H)

    # 빗방울 (비 장면만)
    if weather == 'rain':
        for drop in rain:
            if road_x < drop[0] < road_x + road_w:
                pygame.draw.line(screen, (135, 165, 190),
                                 (int(drop[0]), int(drop[1])), (int(drop[0] - 3), int(drop[1] + 10)), 1)

    # 앞차 브레이크등: 앞차가 속도를 줄이는 중이거나 멈춰 있을 때
    i = min(frame, len(log) - 1)
    prev = log[i - 1]['v_lead'] if i > 0 else s['v_lead']
    lead_brake = s['v_lead'] < prev - 1e-6 or (s['v_lead'] < 0.1 and s['t'] > 4.0)
    draw_car(center_x, front_y, (180, 185, 195), brake=lead_brake)
    # 내 차
    draw_car(center_x, own_y, (55, 145, 245), brake=s['accel'] < -0.3)
    screen.set_clip(clip)

    # AI 인식 박스: 초록 = 인식 중 / 주황 점선 = 추적 중 / 없음 = 놓침
    box = (center_x - 34, int(front_y - 48), 68, 96)
    if not crashed:
        if s['state'] == '인식 중':
            pygame.draw.rect(screen, GREEN, box, 3)
            text("인식 중", center_x - 30, int(front_y - 70), GREEN, small)
        elif s['state'] == '추적 중':
            draw_dashed_rect(ORANGE, box)
            text("추적 중", center_x - 30, int(front_y - 70), ORANGE, small)

    # 상단 상태 표시
    if enabled:
        if s['warning']:
            pygame.draw.rect(screen, ORANGE, (road_x, road_y, road_w, 34))
            text("! 인식 불안정 → 서서히 감속 · 간격 확대", road_x + 12, road_y + 6, BG)
        else:
            text("인식 정상", road_x + 12, road_y + 8, GREEN)
    else:
        text("보이는 순간에만 반응", road_x + 12, road_y + 8, GRAY)

    # 충돌 / 정지
    if crashed:
        text_center("COLLISION!", center_x, own_y - CAR_H - 100, RED, big)
        pygame.draw.rect(screen, RED, (center_x - 50, own_y - 45 - CAR_H, 100, 90 + CAR_H), 3)
    elif s['v'] < 0.3 and s['t'] > 4.0:
        text_center("정지 완료", center_x, own_y - 120, GREEN, font)
    elif enabled and s['t'] > 9.5 and s['v_lead'] > 0.5:
        text_center("안전 거리 유지하며 주행", center_x, own_y - 120, GREEN, font)

    # 아래 정보
    info_y = 650
    wname = '비' if weather == 'rain' else '맑음'
    text(f"날씨: {wname}", x + 20, info_y, WHITE, small)
    text(f"AI 인식 확률: {int(P_DETECT[weather] * 100)}% (분석 결과)", x + 150, info_y, WHITE, small)
    text(f"속도: {s['v'] * 3.6:.0f} km/h", x + 20, info_y + 25, WHITE, small)
    text(f"앞차 간격: {gap:.1f} m", x + 200, info_y + 25, WHITE, small)
    text(f"시간: {s['t']:.1f} s", x + 400, info_y + 25, WHITE, small)


def draw_result(results, key):
    screen.fill(BG)
    a, b = results[key]
    sc, w = SCENES[key]
    wname = '비' if w == 'rain' else '맑음'
    text_center(f"20회 반복 결과 · {wname} · {SCENE_NAME[sc]}", W // 2, 90, WHITE, big)

    for cx, name, r, col in [(W // 3, "기능 없음", a, ORANGE), (W * 2 // 3, "기능 있음", b, GREEN)]:
        text_center(name, cx, 190, col, big)
        text_center(f"충돌 {r['충돌(20회 중)']} / 20회", cx, 260, RED if r['충돌(20회 중)'] else GREEN, huge)
        text_center(f"앞차와 가장 가까웠던 간격 평균 {r['평균 최소 간격(m)']:.1f} m", cx, 340, WHITE)
        text_center(f"가장 세게 밟은 브레이크 평균 {r['최대 감속(m/s²)']:.1f} m/s²", cx, 380, WHITE)

    text_center("※ AI 인식 확률은 데이터 분석 결과(맑음 69%, 비 41%)를 가정값으로 사용했습니다.",
                W // 2, 520, ORANGE)
    text_center("※ 20회 모두 같은 조건, 같은 seed로 기능 유무만 바꿔 비교했습니다.", W // 2, 555, GRAY)
    text_center("ENTER: 시뮬레이션으로   R: 다시 시작   ESC: 종료", W // 2, 640, WHITE, small)


# ===== 실행 =====
key = 1
scene, weather = SCENES[key]
left, right = load_scene(scene, weather)
results = load_results()
sim_time, paused, show_result = 0.0, False, False
end_frame = max(len(left['log']), len(right['log'])) - 1

running = True
while running:
    dt = clock.tick(30) / 1000          # 실제 흐른 시간 → 실제 속도로 재생

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_RETURN:
                show_result = not show_result
            elif event.key in (pygame.K_r, pygame.K_1, pygame.K_2, pygame.K_3):
                if event.key == pygame.K_1:
                    key = 1
                elif event.key == pygame.K_2:
                    key = 2
                elif event.key == pygame.K_3:
                    key = 3
                scene, weather = SCENES[key]
                left, right = load_scene(scene, weather)
                end_frame = max(len(left['log']), len(right['log'])) - 1
                sim_time, paused, show_result = 0.0, False, False

    if not paused and not show_result:
        sim_time += dt
        for drop in rain:
            drop[1] += drop[2]
            if drop[1] > 635:
                drop[1] = 145
                drop[0] = random.randint(0, W)

    frame = min(int(sim_time / DT), end_frame)

    if show_result:
        draw_result(results, key)
    else:
        screen.fill(BG)
        text_center(f"RainGuard · {SCENE_NAME[scene]}", W // 2, 20, WHITE, big)
        draw_panel(15, "기능 없음", False, left, frame, weather)
        draw_panel(645, "기능 있음", True, right, frame, weather)
        status = "일시정지" if paused else "실제 속도"
        text(status, W - 130, 30, ORANGE if paused else GRAY, small)
        if frame >= end_frame:
            text_center("ENTER: 20회 결과 보기", W // 2, 60, ORANGE, small)
        text_center("SPACE 일시정지 · ENTER 결과 · 1 감속 후 재출발 · 2 급정거 · 3 맑음 급정거 · R 다시 · ESC 종료", W // 2, 735, WHITE, small)

    pygame.display.flip()

pygame.quit()
sys.exit()
