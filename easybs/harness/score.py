# -*- coding: utf-8 -*-
"""
Score every run under <root>/harness_runs/<tag>/ and write:
    runs.csv      one row per run
    summary.csv   one row per case (k/n with Wilson 95% CI)

    python score.py --root D:\\xiguan_liang\\RFH_E+\\LLM_EP_demo [--tag c4]

Extraction is scored on the RAW model output (before normalisation and
defaults), and geometry on the final model, so errors that the deterministic
layer absorbed remain visible.
"""
import argparse
import csv
import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 1e-6

CARD = {"N": "N", "NORTH": "N", "E": "E", "EAST": "E", "S": "S", "SOUTH": "S", "W": "W", "WEST": "W"}
CORN = {"SW": "SW", "SOUTHWEST": "SW", "SE": "SE", "SOUTHEAST": "SE",
        "NW": "NW", "NORTHWEST": "NW", "NE": "NE", "NORTHEAST": "NE"}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default


def num_eq(a, b):
    try:
        return abs(float(a) - float(b)) < EPS
    except Exception:
        return False


# ---------------- EnergyPlus / IDF checks ----------------

def eplus_result(run_dir):
    err = os.path.join(run_dir, "eplusout", "eplusout.err")
    r = {"ep_completed": False, "ep_fatal": None, "ep_severe": None, "ep_warning": None, "csv_rows": None}
    if os.path.isfile(err):
        t = open(err, encoding="utf-8", errors="ignore").read()
        r["ep_completed"] = "EnergyPlus Completed Successfully" in t
        r["ep_fatal"] = "Terminated--Fatal Error" in t or "**  Fatal  **" in t
        m = re.search(r"Completed Successfully--\s*(\d+)\s*Warning;\s*(\d+)\s*Severe", t)
        if m:
            r["ep_warning"], r["ep_severe"] = int(m.group(1)), int(m.group(2))
        else:
            r["ep_warning"] = t.count("** Warning **")
            r["ep_severe"] = t.count("** Severe  **")
    csvp = os.path.join(run_dir, "eplusout", "eplusout.csv")
    if os.path.isfile(csvp):
        with open(csvp, encoding="utf-8", errors="ignore") as f:
            r["csv_rows"] = max(0, sum(1 for _ in f) - 1)
    return r


def idf_counts(path):
    if not os.path.isfile(path):
        return None, None
    t = open(path, encoding="utf-8", errors="ignore").read().upper()
    zones = len(re.findall(r"^\s*ZONE\s*,", t, flags=re.M))
    fen = len(re.findall(r"^\s*FENESTRATIONSURFACE:DETAILED\s*,", t, flags=re.M))
    return zones, fen


# ---------------- extraction scoring ----------------

def score_single(raw, ref):
    """Field-level accuracy of the raw single-zone extraction."""
    out, errs = {}, []
    for k in ("length", "width", "floor_height", "floors", "orientation"):
        ok = num_eq((raw or {}).get(k), ref[k])
        out[k] = ok
        if not ok:
            errs.append("%s:%s" % (k, (raw or {}).get(k)))
    loc = str((raw or {}).get("location") or "").lower()
    out["location"] = "seoul" in loc
    if not out["location"]:
        errs.append("location:%s" % (raw or {}).get("location"))
    wins = (raw or {}).get("windows") or {}
    for side, v in ref["windows"].items():
        w = wins.get(side) or {}
        for f in ("count", "width", "height"):
            ok = num_eq(w.get(f), v[f])
            out["win_%s_%s" % (side, f)] = ok
            if not ok:
                errs.append("%s.%s:%s" % (side, f, w.get(f)))
    n_ok = sum(1 for v in out.values() if v)
    return {"fields_total": len(out), "fields_correct": n_ok,
            "extraction_all_correct": n_ok == len(out), "extraction_errors": ";".join(errs)}


def rel_key(r):
    t = str(r.get("type") or "").strip().lower()
    if t == "corner":
        return ("corner", str(r.get("zone")), CORN.get(str(r.get("corner") or "").upper().replace("-", "").replace(" ", "")))
    a, b = str(r.get("a") or ""), str(r.get("b") or "")
    if t in ("adjacent", "adjacency", "next_to"):
        d = CARD.get(str(r.get("direction") or "").upper())
        if a > b:
            a, b, d = b, a, OPP.get(d)
        return ("adjacent", a, b, d)
    if t in ("align", "aligned", "flush", "alignment"):
        return ("align",) + tuple(sorted((a, b))) + (CARD.get(str(r.get("edge") or "").upper()),)
    if t in ("offset", "inset", "setback"):
        return ("offset", a, b, CARD.get(str(r.get("edge") or "").upper()),
                round(float(r.get("distance") or r.get("d") or -1), 3))
    if t in ("center", "centre", "centered", "centred"):
        return ("center", a, b)
    return (t, a, b)


def box_mm(poly):
    xs = [round(float(p[0]) * 1000) for p in poly]
    ys = [round(float(p[1]) * 1000) for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def score_multi(raw, final_rooms, ref):
    lay = (raw or {}).get("layout") or {}
    rz = lay.get("zones") or {}
    zones_ref = ref["layout"]["zones"]
    missing_z = [z for z in zones_ref if z not in rz]
    extra_z = [z for z in rz if z not in zones_ref]
    wrong_dim = [z for z in zones_ref if z in rz and not (
        num_eq((rz[z] or {}).get("width"), zones_ref[z]["width"]) and
        num_eq((rz[z] or {}).get("depth"), zones_ref[z]["depth"]))]
    ref_rel = {rel_key(r) for r in ref["layout"]["relations"]}
    raw_rel = {rel_key(r) for r in (lay.get("relations") or []) if isinstance(r, dict)}
    omitted = sorted(map(str, ref_rel - raw_rel))
    spurious = sorted(map(str, raw_rel - ref_rel))

    ref_boxes = {k: box_mm(v) for k, v in ref["reference_coords_m"].items()}
    got = {k: box_mm(v) for k, v in (final_rooms or {}).items()}
    geo_ok = got == ref_boxes
    return {"zones_missing": ";".join(missing_z), "zones_extra": ";".join(extra_z),
            "zones_wrong_dims": ";".join(wrong_dim),
            "relations_ref": len(ref_rel), "relations_raw": len(raw_rel),
            "relations_omitted": len(omitted), "relations_spurious": len(spurious),
            "omitted_list": " | ".join(omitted), "spurious_list": " | ".join(spurious),
            "extraction_all_correct": not (missing_z or extra_z or wrong_dim or omitted or spurious),
            "geometry_exact_match": geo_ok,
            "rooms_mismatch": ";".join(sorted(k for k in set(ref_boxes) | set(got)
                                              if ref_boxes.get(k) != got.get(k)))}


# ---------------- per run ----------------

def score_run(case, run_dir, refs_multi):
    fs = load(os.path.join(run_dir, "final_state.json"), {}) or {}
    wk = load(os.path.join(run_dir, "worker.json"), {}) or {}
    rp = load(os.path.join(run_dir, "replay", "worker.json"), None)
    meta = fs.get("extraction_meta") or {}
    row = {"case": case["id"], "group": case["group"], "flow": case["flow"],
           "rep": os.path.basename(run_dir),
           "extraction_source": meta.get("source"),
           "model_resolved": meta.get("model_resolved"),
           "system_fingerprint": meta.get("system_fingerprint"),
           "tokens_in": ((meta.get("usage") or {}).get("prompt_tokens")),
           "tokens_out": ((meta.get("usage") or {}).get("completion_tokens")),
           "repair_attempts": fs.get("layout_repair_attempts"),
           "diagnostics": ";".join(d.get("code", "") for d in fs.get("layout_diagnostics") or []),
           "errors": " | ".join(map(str, fs.get("errors") or []))[:300],
           "wall_time_s": wk.get("wall_time_s"), "llm_time_s": wk.get("llm_time_s"),
           "tool_time_s": wk.get("tool_time_s"),
           "geom_hash": wk.get("geom_hash"),
           "replay_identical": (None if rp is None else
                                (rp.get("geom_hash") is not None and rp.get("geom_hash") == wk.get("geom_hash"))),
           "epw": os.path.basename(str(fs.get("epw_path") or ""))}
    raw = meta.get("raw_parsed")
    if case["flow"] == "single":
        row.update(score_single(raw, case["reference"]))
        # the specification the geometry was actually built from (after defaults)
        fin = score_single(fs.get("parsed_building_data"), case["reference"])
        row["geometry_exact_match"] = fin["extraction_all_correct"]
        row["final_spec_errors"] = fin["extraction_errors"]
    else:
        row.update(score_multi(raw, (fs.get("parsed_building_data") or {}).get("rooms"),
                               refs_multi[case["id"]]))
    row.update(eplus_result(run_dir))
    z, f = idf_counts(os.path.join(run_dir, "geom_modified.idf"))
    row["zones_idf"], row["fen_idf"] = z, f
    row["zones_expected"] = case["expected"].get("zones")
    row["fen_expected"] = case["expected"].get("fenestration")

    # first failing stage
    if not os.path.isfile(os.path.join(run_dir, "geom_modified.idf")):
        stage = "1_no_idf"
    elif not row["ep_completed"] or row["ep_fatal"]:
        stage = "3_eplus_fatal"
    elif row["csv_rows"] is not None and row["csv_rows"] < 8760:
        stage = "3_incomplete_run"
    elif z != row["zones_expected"] or f != row["fen_expected"]:
        stage = "4_geometry_count"
    elif not row["geometry_exact_match"]:
        stage = "5_reference_mismatch"
    elif case["flow"] == "multi" and any(d for d in row["diagnostics"].split(";") if d and d != "D6_OPENING"):
        stage = "5_blocking_diagnostic"
    else:
        stage = "6_pass"
    row["failure_stage"] = stage
    row["pass"] = stage == "6_pass"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tag", default="c4")
    a = ap.parse_args()
    base = os.path.join(os.path.abspath(a.root), "harness_runs", a.tag)
    cases = {c["id"]: c for c in load(os.path.join(HERE, "cases.json"))["cases"]}
    refs = load(os.path.join(HERE, "reference_multizone.json"))

    rows = []
    for cid, case in cases.items():
        for d in sorted(glob.glob(os.path.join(base, cid, "rep*"))):
            if os.path.isfile(os.path.join(d, "worker.json")):
                rows.append(score_run(case, d, refs))
    if not rows:
        print("no runs found under", base)
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(base, "runs.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    summ = []
    for cid in cases:
        rs = [r for r in rows if r["case"] == cid]
        if not rs:
            continue
        n = len(rs)
        k = sum(1 for r in rs if r["pass"])
        ke = sum(1 for r in rs if r["extraction_all_correct"])
        lo, hi = wilson(k, n)
        rep = [r for r in rs if r["replay_identical"] is not None]
        stages = {}
        for r in rs:
            stages[r["failure_stage"]] = stages.get(r["failure_stage"], 0) + 1
        summ.append({
            "case": cid, "n": n, "pass_k": k, "pass_rate": round(k / n, 3),
            "wilson_lo": round(lo, 3), "wilson_hi": round(hi, 3),
            "extraction_all_correct_k": ke,
            "distinct_geometries": len({r["geom_hash"] for r in rs if r["geom_hash"]}),
            "replay_identical_k": sum(1 for r in rep if r["replay_identical"]), "replay_n": len(rep),
            "repair_triggered_k": sum(1 for r in rs if (r.get("repair_attempts") or 0) > 0),
            "fallback_k": sum(1 for r in rs if r["extraction_source"] == "fallback"),
            "mean_wall_s": round(sum(float(r["wall_time_s"] or 0) for r in rs) / n, 1),
            "mean_llm_s": round(sum(float(r["llm_time_s"] or 0) for r in rs) / n, 2),
            "failure_stages": "; ".join("%s=%d" % kv for kv in sorted(stages.items())),
        })
    with open(os.path.join(base, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    for s in summ:
        print("%-6s pass %2d/%-2d [%.2f-%.2f]  extract_ok %2d  geoms %d  replay %d/%d  repair %d  %s" % (
            s["case"], s["pass_k"], s["n"], s["wilson_lo"], s["wilson_hi"], s["extraction_all_correct_k"],
            s["distinct_geometries"], s["replay_identical_k"], s["replay_n"], s["repair_triggered_k"],
            s["failure_stages"]))
    print("written:", os.path.join(base, "runs.csv"), "and summary.csv")


if __name__ == "__main__":
    main()
