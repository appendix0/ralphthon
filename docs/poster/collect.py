"""서버에서 실행한다: /output 아래 모든 episode_results 파일을 회차별 한 줄 요약(JSON)으로 낸다.
사용: ssh <서버> '/usr/bin/python3 -' < collect.py > raw_runs.jsonl
"""
import glob, json, os, re, time

PAT = re.compile("Real-time ratio R=([0-9.]+)")


def ratio(path):
    try:
        found = PAT.findall(open(path, errors="ignore").read())
    except Exception:
        return None
    return float(found[-1]) if found else None


def find_r(run):
    for cand in [run + ".log"] + sorted(glob.glob(run + "/*.log")):
        r = ratio(cand)
        if r is not None:
            return r
    sib = [r for r in (ratio(c) for c in sorted(glob.glob(os.path.dirname(run) + "/*.log"))) if r is not None]
    return sib[0] if len(sib) == 1 else None


for f in sorted(glob.glob("/output/**/episode_results*.jsonl", recursive=True), key=os.path.getmtime):
    eps = []
    for line in open(f, errors="ignore"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        p = d.get("progress")
        e = {"success": bool(d.get("success")), "score": p.get("overall_score") if isinstance(p, dict) else p}
        for k in ("episode_length", "terminated_by"):
            if isinstance(d.get(k), (int, float, str, bool)):
                e[k] = d[k]
        eps.append(e)
    run, rest = f.split("/arena/", 1)
    print(json.dumps({"run": run, "cell": rest.split("/")[0],
                      "end_kst": time.strftime("%H:%M:%S", time.gmtime(os.path.getmtime(f) + 9 * 3600)),
                      "R": find_r(run), "episodes": eps}, ensure_ascii=False))
