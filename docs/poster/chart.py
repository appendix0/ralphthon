"""headline.json에서 포스터용 막대 그림(chart.svg)을 만든다. 색은 dataviz 기본 팔레트 1~3번."""
import json

D = json.load(open("headline.json"))
TASKS = ("R2", "L1", "M5")
NAMES = {"R2": "R2 냉장고 캔", "L1": "L1 컨베이어 봉투", "M5": "M5 볼트 키트"}
SERIES = (("official", "#257de0", "주최 측 기준선 (60회, 시작 조건 다름)"),
          ("base", "#f47230", "기본 래퍼 (우리 측정, 공개 시작)"),
          ("ours", "#00b894", "통합 래퍼 (제출 후보, 공개 시작)"))
INK, SUB, GRID, FONT = "#191919", "#666666", "#e6e6e6", "Apple SD Gothic Neo, AppleGothic, Malgun Gothic, sans-serif"
W, H, BAR, GAP = 1200, 620, 24, 2
TOP, BASE = 170, 470  # 그림 영역의 위·아래 y

def value(task, key, metric):
    a = D[task][key]
    if a is None:
        return None
    if metric == "mean":
        return a["mean"] * 100
    return a["rate"] * 100 if "rate" in a else a["k"] / a["n"] * 100

def bar(x, v, color):
    h = (BASE - TOP) * v / 100
    if h < 4:
        return f'<rect x="{x}" y="{BASE - max(h, 1):.1f}" width="{BAR}" height="{max(h, 1):.1f}" fill="{color}"/>'
    y = BASE - h
    return (f'<path d="M{x},{BASE} V{y + 4:.1f} Q{x},{y:.1f} {x + 4},{y:.1f} H{x + BAR - 4} '
            f'Q{x + BAR},{y:.1f} {x + BAR},{y + 4:.1f} V{BASE} Z" fill="{color}"/>')

def panel(x0, width, metric, title):
    o = [f'<text x="{x0}" y="{TOP - 28}" font-size="15" font-weight="600" fill="{INK}">{title}</text>']
    for t in (0, 25, 50, 75, 100):
        y = BASE - (BASE - TOP) * t / 100
        o.append(f'<line x1="{x0}" x2="{x0 + width}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{SUB}">{t}</text>')
    slot = width / len(TASKS)
    group = 3 * BAR + 2 * GAP
    for i, task in enumerate(TASKS):
        gx = x0 + slot * i + (slot - group) / 2
        for j, (key, color, _) in enumerate(SERIES):
            x = gx + j * (BAR + GAP)
            v = value(task, key, metric)
            a = D[task][key]
            if v is None or a["n"] < 3:  # 회차가 3 미만이면 막대를 그리지 않는다
                note = "측정 전" if v is None else f'{a["n"]}회만 측정'
                o.append(f'<text x="{x + 4:.1f}" y="{BASE - 8}" font-size="10" text-anchor="start" fill="{SUB}">{note}</text>')
                continue
            o.append(bar(round(x, 1), v, color))
            label = f"{v:.1f}" if metric == "mean" else f"{v:.0f}"
            o.append(f'<text x="{x + BAR / 2:.1f}" y="{BASE - (BASE - TOP) * v / 100 - 6:.1f}" font-size="11" text-anchor="middle" fill="{INK}">{label}</text>')
        cx = gx + group / 2
        o.append(f'<text x="{cx:.1f}" y="{BASE + 22}" font-size="13" font-weight="600" text-anchor="middle" fill="{INK}">{NAMES[task]}</text>')
        ns = " · ".join("-" if D[task][k] is None else str(D[task][k]["n"]) for k, _, _ in SERIES)
        o.append(f'<text x="{cx:.1f}" y="{BASE + 40}" font-size="11" text-anchor="middle" fill="{SUB}">회차 {ns}</text>')
    o.append(f'<line x1="{x0}" x2="{x0 + width}" y1="{BASE}" y2="{BASE}" stroke="{SUB}" stroke-width="1"/>')
    return o

s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
     f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
     f'<text x="60" y="48" font-size="24" font-weight="700" fill="{INK}">과제별 평균 진행도와 성공률: 기준선과 통합 래퍼</text>',
     f'<text x="60" y="74" font-size="13" fill="{SUB}">DexBench 랄프톤 트랙 2 · team06 · 2026-12-15 · 막대 위 숫자는 %</text>']
lx = 60
for _, color, name in SERIES:
    s.append(f'<rect x="{lx}" y="94" width="14" height="14" rx="3" fill="{color}"/>')
    s.append(f'<text x="{lx + 22}" y="106" font-size="13" fill="{INK}">{name}</text>')
    lx += 44 + 13.2 * len(name) * 0.72
s += panel(90, 480, "mean", "평균 진행도 (%)")
s += panel(680, 480, "rate", "성공률 (%)")
s.append(f'<text x="60" y="{H - 58}" font-size="12" fill="{SUB}">주최 측 기준선은 12-15 트랙 2 소개 슬라이드의 값이다. 시작 조건이 달라 오른쪽 두 막대와 나란히 비교할 수 없다.</text>')
s.append(f'<text x="60" y="{H - 38}" font-size="12" fill="{SUB}">기본 래퍼와 통합 래퍼는 같은 공개 시작 0~4를 반복해 쟀다. 통합 래퍼는 옵션과 OpenAI 키 없이 돌렸다. M5는 제출 커밋 fd2c791(손목 정렬·빈손 재시도 기본 켬)의 3회다.</text>')
s.append(f'<text x="60" y="{H - 18}" font-size="12" fill="{SUB}">회차는 왼쪽부터 주최 측 · 기본 래퍼 · 통합 래퍼 순서다. 회차가 적어 차이의 확실성은 낮다 (RESULTS.md의 구간 참고).</text>')
s.append("</svg>")
open("chart.svg", "w").write("\n".join(s) + "\n")
print("chart.svg", len(s), "요소")
