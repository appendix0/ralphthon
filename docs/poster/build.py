"""raw_runs.jsonl(서버 episode_results 원자료의 회차별 발췌)에서 포스터용 표를 만든다."""
import csv, json, re, sys, time
import numpy as np

rows = [json.loads(l) for l in open("raw_runs.jsonl")]
TASK = {"tc1_mf3": "R2", "train_a": "L1", "bolt_m24": "M5"}
OFFICIAL = {"R2": (90.4, 77), "L1": (67.2, 48), "M5": (36.1, 28)}  # 주최 측 소개 슬라이드, 60회: 진행도 %, 성공률 %

def group(run):
    if re.search(r"/output/(l1base|l1control)\.", run): return "dup", "같은 실행의 사본(집계 제외)"
    if run.endswith("/full_83af723/3_m5"): return "other", "통합 래퍼 83af723의 M5(기본 동작), 전환 확인 1회(집계 제외)"
    if re.search(r"/output/(merge_r2_l1|merge_all|full_83af723|merge_m5v2)/", run):
        return "ours", "통합 래퍼 " + ("b3cab52" if "merge_r2_l1" in run else "fd2c791(M5 개선본)" if "merge_m5v2" in run else "83af723")
    if re.search(r"/output/output_R2/r2base\.|/output/l1/0[01]_|/output/m5-baseline\.|/r1_baseline$", run): return "base", "기본 래퍼(OpenWAM 그대로)"
    if re.search(r"/output/m5-2\.[^/]+/(r2|l1)$", run): return "other", "M5 실험 래퍼로 다른 과제 1회(집계 제외)"
    return "module", "과제 담당의 단독 개발·예행 실행"

def beta95(k, n):
    x = np.linspace(0, 1, 200001); pdf = x ** k * (1 - x) ** (n - k); cdf = np.cumsum(pdf); cdf /= cdf[-1]
    return float(x[np.searchsorted(cdf, 0.025)]), float(x[np.searchsorted(cdf, 0.975)])

runs = []
for d in rows:
    sc = [e["score"] for e in d["episodes"] if isinstance(e["score"], (int, float))]
    if not sc: continue
    g, label = group(d["run"])
    runs.append(dict(task=TASK.get(d["cell"], d["cell"]), group=g, label=label, run=d["run"].replace("/output/", ""), end=d["end_kst"][:5],
                     n=len(sc), scores=sc, ok=sum(e["success"] for e in d["episodes"]), R=d["R"]))

def agg(task, g, pick=lambda r: True):
    sel = [r for r in runs if r["task"] == task and r["group"] == g and pick(r)]
    sc = [s for r in sel for s in r["scores"]]; n = len(sc)
    if not n: return None
    k = sum(r["ok"] for r in sel); lo, hi = beta95(k, n)
    return dict(n=n, mean=float(np.mean(sc)), se=float(np.std(sc, ddof=1) / np.sqrt(n)) if n > 1 else float("nan"), k=k, lo=lo, hi=hi,
                first=sum(s >= 0.5 - 1e-9 for s in sc), R=[r["R"] for r in sel if r["R"]], runs=len(sel), scores=sc)

def cell(a, first=False):
    if a is None: return "측정 전"
    t = f"{a['mean'] * 100:.1f}% · {a['k']}/{a['n']} ({a['k'] / a['n'] * 100:.0f}%)"
    return t + (f" · 첫 봉투 {a['first']}/{a['n']}" if first else "")

out = []; w = out.append
w("# 포스터용 수치: 공개 기준선과 우리 래퍼 (team06)\n")
w(f"생성 {time.strftime('%Y-%m-%d %H:%M')} KST. 서버 `/output`의 `episode_results_rebuild0.jsonl` {len(rows)}건에서 `build.py`로 계산했다. 회차별 값은 `runs.csv`, 조건별 집계는 `summary.csv`에 있다. 결과 원본 파일은 저장소에 넣지 않았다.\n")
w("![과제별 평균 진행도와 성공률](chart.png)\n")
w("그림 원본은 `chart.svg`(인쇄용 벡터)와 `chart.png`다. `chart.py`가 `headline.json`에서 그린다.\n")
w("## 1. 한눈에 보기\n")
w("칸의 형식은 `평균 진행도 · 성공 수/회차 (성공률)`이다.\n")
w("| 과제 | 주최 측 기준선 (OpenWAM, 60회) | 우리가 잰 기준선 (공개 시작) | 통합 래퍼 (제출 후보) |")
w("|---|---|---|---|")
res = {}
for t in ("R2", "L1", "M5"):
    b, o = agg(t, "base"), agg(t, "ours"); res[t] = (b, o)
    w(f"| {t} | {OFFICIAL[t][0]}% · 성공률 {OFFICIAL[t][1]}% | {cell(b, t == 'L1')} | {cell(o, t == 'L1')} |")
w("")
w("- **주최 측 기준선**은 12-15 트랙 2 소개 슬라이드의 값이다. 60회 측정이고 시작 조건이 우리 공개 시작과 다르므로 우리 수치와 나란히 비교할 수 없다. 배경 값으로만 쓴다.")
w("- **우리가 잰 기준선**과 **통합 래퍼**는 같은 공개 시작 0~4(행 `tc1_mf3`, `train_a`, `bolt_m24`)에서 쟀다. 이 둘의 차이가 우리 변경의 효과다.")
w("- 통합 래퍼는 옵션 없이, OpenAI 키 없이 돌렸다. M5는 통합본에서 옵션이 꺼져 있어 OpenWAM 원본과 같은 동작이다.")
w("- 제출 커밋은 `fd2c791`이다. R2·L1 코드는 `b3cab52`·`83af723`·`fd2c791`에서 같아 합쳐 집계했다.")
w("- M5는 `fd2c791`에서 `m5-2` `e08959a`(손목 정렬·빈손 재시도 기본 켬)로 바뀌었고, 표의 M5 통합 래퍼 값은 그 3회다. `83af723`의 M5(OpenWAM 원본과 같은 동작)는 전환 확인용 1회 성공이었다.")
w("- 회차 수가 5~20회라 차이의 통계적 확실성은 낮다. 아래 구간을 함께 쓴다.\n")
w("## 2. 과제별 상세\n")
w("| 과제 | 조건 | 회차 | 평균 진행도 | 표준오차 | 성공 | 성공률 95% 구간 | R (실행별) |")
w("|---|---|---:|---:|---:|---:|---|---|")
detail = []
for t in ("R2", "L1", "M5"):
    for g, name in (("base", "기본 래퍼"), ("module", "과제 담당 단독 실행 전체"), ("ours", "통합 래퍼")):
        a = agg(t, g)
        if a is None: w(f"| {t} | {name} | 0 | 측정 전 | | | | |"); continue
        rs = ", ".join(f"{x:.2f}" for x in a["R"]) or "기록 없음"
        w(f"| {t} | {name} | {a['n']} | {a['mean'] * 100:.1f}% | {a['se'] * 100:.1f}%p | {a['k']}/{a['n']} | {a['lo'] * 100:.0f}~{a['hi'] * 100:.0f}% | {rs} |")
        detail.append([t, name, a["n"], round(a["mean"], 4), round(a["se"], 4), a["k"], round(a["lo"], 3), round(a["hi"], 3), " ".join(f"{x:.2f}" for x in a["R"])])
w("")
w("- 성공률 구간은 평가 규약(`docs/Eval_Protocol.md`)과 같은 Beta(k+1, n−k+1)의 2.5%~97.5% 분위다.")
w("- R은 한 실행의 전체 예측 시간을 모의 시간으로 나눈 값이다. 2.0 이하면 감점이 없다.")
w("- `과제 담당 단독 실행 전체`는 개발 도중의 여러 설정이 섞여 있다. 설정별 값은 4절의 실행 목록에서 고른다.\n")
w("## 3. L1의 단계별 수치\n")
w("L1 진행도는 첫 봉투 들기 16.7% → 토트 위 33.3% → 인정 50% → 둘째 봉투 들기 66.7% → 토트 위 83.3% → 성공 100%다.\n")
w("| 조건 | 회차 | 첫 봉투 인정(50% 이상) | 둘째 봉투까지 성공(100%) | 평균 진행도 |")
w("|---|---:|---:|---:|---:|")
for g, name in (("base", "기본 래퍼"), ("module", "방출 보정 단독(02, 03, 04a)"), ("ours", "통합 래퍼(방출 보정 포함)")):
    a = agg("L1", g)
    if a: w(f"| {name} | {a['n']} | {a['first']}/{a['n']} ({a['first'] / a['n'] * 100:.0f}%) | {a['k']}/{a['n']} ({a['k'] / a['n'] * 100:.0f}%) | {a['mean'] * 100:.1f}% |")
m, o = agg("L1", "module"), agg("L1", "ours")
if m and o:
    n = m["n"] + o["n"]; f = m["first"] + o["first"]; k = m["k"] + o["k"]; mean = (sum(m["scores"]) + sum(o["scores"])) / n
    w(f"| 방출 보정 합계 | {n} | {f}/{n} ({f / n * 100:.0f}%) | {k}/{n} ({k / n * 100:.0f}%) | {mean * 100:.1f}% |")
w("")
w("## 4. 실행 목록\n")
w("| 끝난 시각 | 과제 | 분류 | 실행 폴더 | 회차별 진행도 | 성공 | R |")
w("|---|---|---|---|---|---:|---:|")
for r in runs:
    w(f"| {r['end']} | {r['task']} | {r['label']} | `{r['run']}` | {', '.join(f'{s:.3g}' for s in r['scores'])} | {r['ok']}/{r['n']} | {r['R'] if r['R'] else ''} |")
w("")
w("분류는 실행 폴더 이름으로 붙였다. R2·M5 담당의 단독 실행은 폴더 이름 외의 설정(옵션, LLM 사용 여부)을 이 표에서 확인하지 않았다.")
open("RESULTS.md", "w").write("\n".join(out) + "\n")
with open("summary.csv", "w", newline="") as f:
    c = csv.writer(f); c.writerow(["task", "condition", "episodes", "mean_progress", "se_progress", "successes", "success_lo95", "success_hi95", "R_per_run"])
    for t in ("R2", "L1", "M5"): c.writerow([t, "organizer_baseline_60ep_slide", 60, OFFICIAL[t][0] / 100, "", "", "", "", "1.15~1.4"]); 
    c.writerows(detail)
with open("runs.csv", "w", newline="") as f:
    c = csv.writer(f); c.writerow(["end_kst", "task", "group", "run", "episodes", "successes", "R", "progress_per_episode"])
    for r in runs: c.writerow([r["end"], r["task"], r["group"], r["run"], r["n"], r["ok"], r["R"] or "", " ".join(f"{s:.4g}" for s in r["scores"])])
pick = lambda a: a and {k: a[k] for k in ("n", "mean", "k")}
json.dump({t: {"official": {"n": 60, "mean": OFFICIAL[t][0] / 100, "rate": OFFICIAL[t][1] / 100}, "base": pick(res[t][0]), "ours": pick(res[t][1])}
           for t in ("R2", "L1", "M5")}, open("headline.json", "w"), ensure_ascii=False, indent=1)
print("\n".join(out[5:12])); print("\n".join(out[out.index("## 2. 과제별 상세\n") + 1: out.index("## 4. 실행 목록\n")]))
