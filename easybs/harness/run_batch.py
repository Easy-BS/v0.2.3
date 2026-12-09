# -*- coding: utf-8 -*-
"""
Batch runner for the C4 (full framework) experiment and its Stage B replay.

    python run_batch.py --root D:\\xiguan_liang\\RFH_E+\\LLM_EP_demo --phase c4
    python run_batch.py --root ... --phase replay

Resumable: a run whose worker.json exists is skipped, so the batch can be
stopped and restarted. Output goes to <root>/harness_runs/.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def load_cases():
    return json.load(open(os.path.join(HERE, "cases.json"), encoding="utf-8"))["cases"]


def run_worker(py, root, case, run_dir, replay_spec=None, timeout=1800):
    os.makedirs(run_dir, exist_ok=True)
    pf = os.path.join(run_dir, "prompt.txt")
    with open(pf, "w", encoding="utf-8") as f:
        f.write(case["prompt"])
    cmd = [py, os.path.join(HERE, "worker.py"), "--flow", case["flow"], "--root", root,
           "--prompt-file", pf, "--run-dir", run_dir]
    if replay_spec:
        cmd += ["--replay-spec", replay_spec]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        rc, err = p.returncode, p.stderr[-4000:]
    except subprocess.TimeoutExpired:
        rc, err = -9, "TIMEOUT"
    with open(os.path.join(run_dir, "worker_rc.txt"), "w", encoding="utf-8") as f:
        f.write("returncode=%s\nseconds=%.1f\n%s" % (rc, time.time() - t0, err))
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="LLM_EP_demo folder")
    ap.add_argument("--phase", choices=["c4", "replay"], required=True)
    ap.add_argument("--reps-config", type=int, default=10)
    ap.add_argument("--reps-perturb", type=int, default=5)
    ap.add_argument("--only", nargs="*", default=None, help="case ids, e.g. case1 A3")
    ap.add_argument("--reps", type=int, default=None, help="override repeats (dry run: 1)")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--tag", default="c4", help="output subfolder, e.g. c4 or c4_norepair")
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    out = os.path.join(root, "harness_runs", a.tag)
    cases = [c for c in load_cases() if not a.only or c["id"] in a.only]

    if not os.environ.get("OPENAI_API_KEY") and a.phase == "c4":
        sys.exit("OPENAI_API_KEY is not set in this terminal.")
    print("EASYBS_MODEL =", os.environ.get("EASYBS_MODEL", "(default gpt-4o-mini)"))
    print("EASYBS_REPAIR_ATTEMPTS =", os.environ.get("EASYBS_REPAIR_ATTEMPTS", "(default 2)"))

    jobs = []
    for c in cases:
        n = a.reps or (a.reps_config if c["group"] == "config" else a.reps_perturb)
        for r in range(1, n + 1):
            jobs.append((c, os.path.join(out, c["id"], "rep%02d" % r)))

    if a.phase == "c4":
        random.Random(a.seed).shuffle(jobs)
        todo = [j for j in jobs if not os.path.isfile(os.path.join(j[1], "worker.json"))]
        print("%d jobs, %d already done, %d to run" % (len(jobs), len(jobs) - len(todo), len(todo)))
        for i, (c, d) in enumerate(todo, 1):
            t = time.time()
            rc = run_worker(a.python, root, c, d)
            print("[%d/%d] %-6s %s rc=%s %.0fs" % (i, len(todo), c["id"], os.path.basename(d), rc, time.time() - t),
                  flush=True)
    else:
        n = 0
        for c, d in sorted(jobs, key=lambda j: j[1]):
            spec = os.path.join(d, "spec.json")
            rd = os.path.join(d, "replay")
            if not os.path.isfile(spec) or os.path.isfile(os.path.join(rd, "worker.json")):
                continue
            rc = run_worker(a.python, root, c, rd, replay_spec=spec)
            n += 1
            print("replay %-6s %s rc=%s" % (c["id"], os.path.basename(d), rc), flush=True)
        print("%d replays run" % n)


if __name__ == "__main__":
    main()
