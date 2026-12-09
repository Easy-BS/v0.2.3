# -*- coding: utf-8 -*-
"""
Baseline conditions for the revision.

  C1  raw single shot     : the LLM writes the complete IDF from the description.
  C2  structured + repair : the LLM writes only Building/Zone/surface objects into a
                            fixed template; EnergyPlus errors are fed back for up to
                            --max-rounds repair rounds.

Neither condition uses the framework's extraction, solver or geometry tools.

Usage (from LLM_EP_demo, with OPENAI_API_KEY set):
    python harness\\baselines.py run   --root . --cond c1 --models gpt-4o-mini-2024-07-18 --reps 10
    python harness\\baselines.py run   --root . --cond c1 --models o3 gpt-5.2 gpt-5.5-2026-04-23 --reps 3
    python harness\\baselines.py run   --root . --cond c2 --models gpt-4o-mini-2024-07-18 --reps 10
    python harness\\baselines.py score --root .

Runs are resumable. Output: <root>/harness_runs/baselines/<cond>/<model>/<case>/repNN/
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "prompts")
CASES_DEFAULT = ["case1", "case3", "A0", "A3"]
EP_EXE = "C:/EnergyPlusV8-9-0/energyplus.exe"
EPW_MULTI = "C:/EnergyPlusV8-9-0/WeatherData/KOR_INCH'ON_IWEC.epw"
REASONING = re.compile(r"^(o\d|gpt-5)")


def read(p):
    return open(p, encoding="utf-8").read()


def load_cases():
    return {c["id"]: c for c in json.load(open(os.path.join(HERE, "cases.json"), encoding="utf-8"))["cases"]}


def find_epw_single(root):
    hits = [p for p in glob.glob(os.path.join(root, "weather", "**", "*.epw"), recursive=True) if "Seoul" in p]
    return hits[0] if hits else EPW_MULTI


# ------------------------------------------------------------------ LLM

def call_llm(model, prompt, max_tokens=16000):
    from openai import OpenAI
    client = OpenAI(timeout=900)
    kw = {"model": model, "messages": [{"role": "user", "content": prompt}],
          "max_completion_tokens": max_tokens}
    if REASONING.match(model):
        kw["reasoning_effort"] = "medium"
        kw["max_completion_tokens"] = max(max_tokens, 64000)
    else:
        kw["temperature"] = 0.0
    last = None
    for attempt in range(3):                      # infrastructure retries only
        try:
            t0 = time.time()
            r = client.chat.completions.create(**kw)
            u = r.usage
            return {"text": r.choices[0].message.content or "",
                    "finish_reason": r.choices[0].finish_reason,
                    "model_resolved": r.model,
                    "system_fingerprint": getattr(r, "system_fingerprint", None),
                    "tokens_in": getattr(u, "prompt_tokens", None),
                    "tokens_out": getattr(u, "completion_tokens", None),
                    "latency_s": round(time.time() - t0, 2),
                    "settings": {k: v for k, v in kw.items() if k != "messages"}}
        except Exception as e:
            last = e
            time.sleep(10 * (attempt + 1))
    raise last


def clean_idf(text):
    t = text or ""
    blocks = re.findall(r"```[a-zA-Z]*\n(.*?)```", t, flags=re.S)
    if blocks:                                   # keep the longest fenced block only
        t = max(blocks, key=len)
    t = re.sub(r"```[a-zA-Z]*", "", t)
    m = re.search(r"(?im)^\s*(Version|Building|Zone)\s*,", t)
    return t[m.start():] if m else t.strip()


# ------------------------------------------------------------------ EnergyPlus

def run_eplus(idf, epw, outdir):
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    try:
        subprocess.run([EP_EXE, "-w", epw, "-d", outdir, "-r", idf],
                       capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        pass
    err = os.path.join(outdir, "eplusout.err")
    t = read(err) if os.path.isfile(err) else ""
    res = {"ep_seconds": round(time.time() - t0, 1), "ep_completed": "Completed Successfully" in t,
           "ep_fatal": ("Fatal" in t) or not t, "ep_severe": t.count("** Severe  **"),
           "ep_warning": t.count("** Warning **")}
    m = re.search(r"Completed Successfully--\s*(\d+)\s*Warning;\s*(\d+)\s*Severe", t)
    if m:
        res["ep_warning"], res["ep_severe"] = int(m.group(1)), int(m.group(2))
    return res, t


def err_excerpt(t, n=60):
    keep = [l for l in t.splitlines() if ("Severe" in l or "Fatal" in l or "**   ~~~   **" in l)]
    return "\n".join(keep[:n]) or "(no error file produced)"


# ------------------------------------------------------------------ conditions

def do_c1(case, model, run_dir, epw):
    prompt = read(os.path.join(PROMPTS, "c1_raw.txt")).replace("{description}", case["prompt"])
    r = call_llm(model, prompt)
    idf = clean_idf(r.pop("text"))
    open(os.path.join(run_dir, "model.idf"), "w", encoding="utf-8").write(idf)
    log = {"calls": [r], "rounds": 0}
    ep, _ = run_eplus(os.path.join(run_dir, "model.idf"), epw, os.path.join(run_dir, "eplusout"))
    log.update(ep)
    return log


def do_c2(case, model, run_dir, epw, max_rounds):
    template = read(os.path.join(PROMPTS, "c2_template.idf"))
    prompt = read(os.path.join(PROMPTS, "c2_structured.txt")).replace("{description}", case["prompt"])
    log = {"calls": [], "rounds": 0, "round_results": []}
    objects = None
    for rnd in range(max_rounds + 1):
        r = call_llm(model, prompt)
        objects = clean_idf(r.pop("text"))
        log["calls"].append(r)
        idf_path = os.path.join(run_dir, "model.idf")
        open(idf_path, "w", encoding="utf-8").write(template + "\n\n" + objects + "\n")
        open(os.path.join(run_dir, "objects_round%d.idf" % rnd), "w", encoding="utf-8").write(objects)
        ep, errtext = run_eplus(idf_path, epw, os.path.join(run_dir, "eplusout"))
        log["round_results"].append(ep)
        log["rounds"] = rnd
        if ep["ep_completed"] and not ep["ep_fatal"] and ep["ep_severe"] == 0:
            break
        if rnd == max_rounds:
            break
        prompt = read(os.path.join(PROMPTS, "c2_repair.txt")) \
            .replace("{errors}", err_excerpt(errtext)) \
            .replace("{objects}", objects[:60000]) \
            .replace("{description}", case["prompt"])
    log.update(log["round_results"][-1])
    return log


# ------------------------------------------------------------------ IDF geometry parsing

def parse_idf(path):
    txt = read(path) if os.path.isfile(path) else ""
    txt = "\n".join(l.split("!", 1)[0] for l in txt.splitlines())
    objs = []
    for chunk in txt.split(";"):
        f = [x.strip() for x in chunk.replace("\n", " ").split(",")]
        if f and f[0]:
            objs.append((f[0].upper(), f[1:]))
    return objs


def fnum(x):
    try:
        return float(x)
    except Exception:
        return None


def verts(fields, start=10):
    vals = [fnum(v) for v in fields[start:] if v != ""]
    if None in vals:
        return None
    return [tuple(vals[i:i + 3]) for i in range(0, len(vals) - 2, 3)]


def area_xy(vs):
    a = 0.0
    for i in range(len(vs)):
        x1, y1 = vs[i][0], vs[i][1]
        x2, y2 = vs[(i + 1) % len(vs)][0], vs[(i + 1) % len(vs)][1]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2


def poly_area_3d(vs):
    nx = ny = nz = 0.0
    for i in range(len(vs)):
        x1, y1, z1 = vs[i]
        x2, y2, z2 = vs[(i + 1) % len(vs)]
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    return 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)


def geometry(path):
    objs = parse_idf(path)
    relative = any(c == "GLOBALGEOMETRYRULES" and len(f) > 2 and f[2].lower().startswith("rel") for c, f in objs)
    origin = {}
    for c, f in objs:
        if c == "ZONE" and f:
            o = [fnum(x) or 0.0 for x in (f[2:5] + ["0", "0", "0"])[:3]]
            origin[f[0].lower()] = o if relative else [0.0, 0.0, 0.0]
    floors, zmax, surf_zone, fen = {}, 0.0, {}, []
    for c, f in objs:
        if c == "BUILDINGSURFACE:DETAILED" and len(f) > 10:
            z = f[3].lower()
            vs = verts(f)
            if not vs:
                continue
            ox, oy, oz = origin.get(z, [0.0, 0.0, 0.0])
            vs = [(x + ox, y + oy, zz + oz) for x, y, zz in vs]
            surf_zone[f[0].lower()] = z
            zmax = max(zmax, max(v[2] for v in vs))
            if f[1].lower() == "floor":
                floors.setdefault(z, []).append(vs)
        if c == "FENESTRATIONSURFACE:DETAILED" and len(f) > 10:
            vs = verts(f)
            if vs:
                fen.append(poly_area_3d(vs))
    return {"zones": len(origin), "zone_names": list(origin), "floors": floors,
            "height": zmax, "fen_count": len(fen), "fen_area": sum(fen)}


def check_single(g, ref):
    exp_floor = ref["length"] * ref["width"] * ref["floors"]
    got_floor = sum(area_xy(v) for fl in g["floors"].values() for v in fl)
    nwin = sum(w["count"] for w in ref["windows"].values()) * ref["floors"]
    exp_win = sum(w["count"] * w["width"] * w["height"] for w in ref["windows"].values()) * ref["floors"]
    checks = {
        "zones_ok": g["zones"] == ref["floors"],
        "fen_count_ok": g["fen_count"] == nwin,
        "floor_area_ok": abs(got_floor - exp_floor) <= 0.01 * exp_floor,
        "window_area_ok": abs(g["fen_area"] - exp_win) <= 0.01 * exp_win,
        "height_ok": abs(g["height"] - ref["floors"] * ref["floor_height"]) <= 0.01,
    }
    return checks, {"floor_area": round(got_floor, 2), "floor_area_ref": round(exp_floor, 2),
                    "window_area": round(g["fen_area"], 2), "window_area_ref": round(exp_win, 2)}


def check_multi(g, ref, expected):
    boxes = {}
    for z, fl in g["floors"].items():
        xs = [p[0] for v in fl for p in v]
        ys = [p[1] for v in fl for p in v]
        boxes[z] = (min(xs), min(ys), max(xs), max(ys))
    if boxes:
        mx = min(b[0] for b in boxes.values())
        my = min(b[1] for b in boxes.values())
        boxes = {k: (b[0] - mx, b[1] - my, b[2] - mx, b[3] - my) for k, b in boxes.items()}
    ok_rooms, missing = 0, []
    for room, poly in ref["reference_coords_m"].items():
        rx = [p[0] for p in poly]
        ry = [p[1] for p in poly]
        rb = (min(rx), min(ry), max(rx), max(ry))
        cand = [z for z in boxes if re.sub(r"[^a-z0-9]", "", room.lower()) ==
                re.sub(r"[^a-z0-9]", "", re.sub(r"(block|storey ?\d+|_?f\d+)", "", z))]
        if cand and all(abs(a - b) <= 0.01 for a, b in zip(boxes[cand[0]], rb)):
            ok_rooms += 1
        else:
            missing.append(room)
    checks = {"zones_ok": g["zones"] == expected["zones"],
              "fen_count_ok": g["fen_count"] == expected["fenestration"],
              "rooms_exact": ok_rooms == len(ref["reference_coords_m"])}
    return checks, {"rooms_matched": ok_rooms, "rooms_wrong": ";".join(missing)}


# ------------------------------------------------------------------ commands

def cmd_run(a):
    root = os.path.abspath(a.root)
    cases = load_cases()
    epw_single = a.epw_single or find_epw_single(root)
    print("EPW single:", epw_single, "\nEPW multi :", EPW_MULTI)
    jobs = [(m, c, r) for m in a.models for c in a.cases for r in range(1, a.reps + 1)]
    random.Random(a.seed).shuffle(jobs)
    out = os.path.join(root, "harness_runs", "baselines", a.cond)
    def done(j):
        rj = os.path.join(out, j[0], j[1], "rep%02d" % j[2], "run.json")
        try:
            return "exception" not in json.load(open(rj, encoding="utf-8"))
        except Exception:
            return False                       # missing, or an infrastructure failure: run again
    todo = [j for j in jobs if not done(j)]
    print("%d jobs, %d to run" % (len(jobs), len(todo)))
    for i, (m, cid, rep) in enumerate(todo, 1):
        case = cases[cid]
        d = os.path.join(out, m, cid, "rep%02d" % rep)
        os.makedirs(d, exist_ok=True)
        epw = epw_single if case["flow"] == "single" else EPW_MULTI
        t0 = time.time()
        try:
            log = do_c1(case, m, d, epw) if a.cond == "c1" else do_c2(case, m, d, epw, a.max_rounds)
        except Exception as e:
            log = {"exception": "%s: %s" % (e.__class__.__name__, e)}
        log.update({"cond": a.cond, "model": m, "case": cid, "rep": rep, "epw": os.path.basename(epw),
                    "wall_time_s": round(time.time() - t0, 1)})
        json.dump(log, open(os.path.join(d, "run.json"), "w", encoding="utf-8"), indent=1)
        print("[%d/%d] %s %-22s %-5s rep%02d  completed=%s severe=%s rounds=%s  %.0fs %s" % (
            i, len(todo), a.cond, m, cid, rep, log.get("ep_completed"), log.get("ep_severe"),
            log.get("rounds"), time.time() - t0, ("ERROR " + log["exception"][:200]) if "exception" in log else ""),
            flush=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def cmd_score(a):
    root = os.path.abspath(a.root)
    cases = load_cases()
    refs = json.load(open(os.path.join(HERE, "reference_multizone.json"), encoding="utf-8"))
    base = os.path.join(root, "harness_runs", "baselines")
    rows = []
    for rj in sorted(glob.glob(os.path.join(base, "*", "*", "*", "rep*", "run.json"))):
        d = os.path.dirname(rj)
        log = json.load(open(rj, encoding="utf-8"))
        if "exception" in log:                  # API/infrastructure failure, not a model outcome
            continue
        case = cases[log["case"]]
        calls = log.get("calls") or []
        row = {"cond": log.get("cond"), "model": log.get("model"), "case": log["case"], "rep": log.get("rep"),
               "exception": log.get("exception", ""),
               "finish_reason": calls[-1].get("finish_reason") if calls else None,
               "model_resolved": calls[-1].get("model_resolved") if calls else None,
               "llm_calls": len(calls), "repair_rounds": log.get("rounds"),
               "tokens_in": sum(c.get("tokens_in") or 0 for c in calls),
               "tokens_out": sum(c.get("tokens_out") or 0 for c in calls),
               "llm_time_s": round(sum(c.get("latency_s") or 0 for c in calls), 1),
               "wall_time_s": log.get("wall_time_s"),
               "ep_completed": log.get("ep_completed"), "ep_fatal": log.get("ep_fatal"),
               "ep_severe": log.get("ep_severe"), "ep_warning": log.get("ep_warning")}
        idf = os.path.join(d, "model.idf")
        if not os.path.isfile(idf) or os.path.getsize(idf) < 50:
            stage = "1_no_output"
        elif row["finish_reason"] == "length":
            stage = "1_truncated"
        elif not row["ep_completed"] or row["ep_fatal"]:
            stage = "3_eplus_fatal"
        elif (row["ep_severe"] or 0) > 0:
            stage = "3_eplus_severe"
        else:
            g = geometry(idf)
            if case["flow"] == "single":
                checks, extra = check_single(g, case["reference"])
            else:
                checks, extra = check_multi(g, refs[case["id"]], case["expected"])
            row.update(checks)
            row.update(extra)
            row["zones_idf"], row["fen_idf"] = g["zones"], g["fen_count"]
            counts = all(checks.get(k, True) for k in ("zones_ok", "fen_count_ok"))
            stage = "6_pass" if all(checks.values()) else ("4_geometry_count" if not counts else "5_reference_mismatch")
        row["failure_stage"] = stage
        row["pass"] = stage == "6_pass"
        rows.append(row)
    if not rows:
        print("no baseline runs found")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(base, "baseline_runs.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    groups = {}
    for r in rows:
        groups.setdefault((r["cond"], r["model"], r["case"]), []).append(r)
    summ = []
    for (cond, m, cid), rs in sorted(groups.items()):
        n = len(rs)
        k = sum(r["pass"] for r in rs)
        lo, hi = wilson(k, n)
        st = {}
        for r in rs:
            st[r["failure_stage"]] = st.get(r["failure_stage"], 0) + 1
        summ.append({"cond": cond, "model": m, "case": cid, "n": n, "pass_k": k,
                     "wilson_lo": round(lo, 3), "wilson_hi": round(hi, 3),
                     "eplus_completed_k": sum(1 for r in rs if r["ep_completed"] and not r["ep_fatal"]),
                     "mean_rounds": round(sum(r["repair_rounds"] or 0 for r in rs) / n, 2),
                     "mean_tokens_out": round(sum(r["tokens_out"] for r in rs) / n),
                     "mean_wall_s": round(sum(float(r["wall_time_s"] or 0) for r in rs) / n, 1),
                     "failure_stages": "; ".join("%s=%d" % kv for kv in sorted(st.items()))})
    with open(os.path.join(base, "baseline_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    for s in summ:
        print("%-3s %-22s %-5s pass %2d/%-2d [%.2f-%.2f] E+ok %2d rounds %.1f  %s" % (
            s["cond"], s["model"], s["case"], s["pass_k"], s["n"], s["wilson_lo"], s["wilson_hi"],
            s["eplus_completed_k"], s["mean_rounds"], s["failure_stages"]))
    print("written:", os.path.join(base, "baseline_summary.csv"))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--cond", choices=["c1", "c2"], required=True)
    r.add_argument("--models", nargs="+", required=True)
    r.add_argument("--cases", nargs="+", default=CASES_DEFAULT)
    r.add_argument("--reps", type=int, default=10)
    r.add_argument("--max-rounds", type=int, default=3)
    r.add_argument("--seed", type=int, default=20261201)
    r.add_argument("--epw-single", default=None)
    s = sp.add_parser("score")
    s.add_argument("--root", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set in this terminal.")
        cmd_run(a)
    else:
        cmd_score(a)


if __name__ == "__main__":
    main()
