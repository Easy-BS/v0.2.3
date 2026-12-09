# -*- coding: utf-8 -*-
"""
Run ONE pipeline execution (C4, full framework) in an isolated process.

Called by run_batch.py; not normally run by hand.

    python worker.py --flow single|multi --root <LLM_EP_demo> --prompt-file p.txt --run-dir <dir>
                     [--replay-spec spec.json]

Normal mode : user text -> full graph (LLM extraction + deterministic tools).
Replay mode : saved specification -> same graph with the LLM bypassed
              (override path), to test that Stage B is deterministic.

Writes into --run-dir:
    final_state.json   full LangGraph state (JSON-safe)
    spec.json          Stage A output used for replay
    geom.idf           geometry IDF before output definitions (hashed)
    geom_modified.idf  IDF actually simulated
    eplusout/          EnergyPlus outputs (.err, .csv, ...)
    worker.json        timing, hashes, exit status
    worker.log         everything the nodes printed
"""
import argparse
import contextlib
import glob
import hashlib
import json
import os
import shutil
import sys
import time
import traceback

DEFAULT_EPW_MULTI = "C:/EnergyPlusV8-9-0/WeatherData/KOR_INCH'ON_IWEC.epw"


def idf_hash(path):
    """SHA-256 of an IDF with comments and blank lines removed."""
    if not path or not os.path.isfile(path):
        return None
    lines = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.split("!", 1)[0].strip()
            if line:
                lines.append(line)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _safe(obj):
    return json.loads(json.dumps(obj, default=str))


def _patch_geocoder(cache_path):
    """Cache geocoding per location string, so 100+ runs do not hit Nominatim."""
    import nodes.weather_generator as wg
    try:
        cache = json.load(open(cache_path, encoding="utf-8"))
    except Exception:
        cache = {}
    original = wg.geocode_city

    def cached(city):
        if city in cache:
            lat, lon = cache[city]
            return lat, lon, {"cached": True}
        lat, lon, raw = original(city)
        cache[city] = [lat, lon]
        json.dump(cache, open(cache_path, "w", encoding="utf-8"))
        return lat, lon, raw

    wg.geocode_city = cached


def run_single(root, prompt, run_dir, spec):
    os.chdir(root)
    sys.path.insert(0, root)
    _patch_geocoder(os.path.join(root, ".geocode_cache.json"))
    from graph_config import define_graph

    fixed = [os.path.join(root, "generated_idfs", n) for n in
             ("geom_bui_E+.idf", "geom_bui_E+_modified.idf", "geom_bui_SketchUp.idf")]
    for f in fixed:                       # never score a stale file
        if os.path.isfile(f):
            os.remove(f)

    state = {"user_input": prompt, "output_dir": os.path.join(run_dir, "eplusout")}
    if spec is not None:
        state["parsed_building_data"] = spec
    final = define_graph().invoke(state)

    if os.path.isfile(fixed[0]):
        shutil.copy(fixed[0], os.path.join(run_dir, "geom.idf"))
    if os.path.isfile(fixed[1]):
        shutil.copy(fixed[1], os.path.join(run_dir, "geom_modified.idf"))
    spec_out = final.get("parsed_building_data")
    return final, spec_out


def run_multi(root, prompt, run_dir, spec, epw):
    mroot = os.path.join(root, "Multi_flow")
    os.chdir(mroot)
    sys.path.insert(0, mroot)
    from graph_config import define_graph

    idf_path = os.path.join(run_dir, "geom.idf")
    state = {"user_input": prompt, "epw_path": epw,
             "output_dir": os.path.join(run_dir, "eplusout"), "idf_path": idf_path}
    if spec is not None:
        state["parsed_building_data"] = spec
    final = define_graph().invoke(state)

    # The multi-zone output node already writes geom_modified.idf next to
    # geom.idf in the run folder; copy only if it used another name.
    target = os.path.join(run_dir, "geom_modified.idf")
    mods = [m for m in glob.glob(os.path.join(run_dir, "*_modified.idf"))
            if os.path.abspath(m) != os.path.abspath(target)]
    if mods and not os.path.isfile(target):
        shutil.copy(mods[0], target)
    p = dict(final.get("parsed_building_data") or {})
    # Replay from the RELATIONAL spec, so the solver is part of Stage B.
    if p.get("geometry_source") == "relations":
        p.pop("rooms", None)
    p.pop("solved_from_relations", None)
    p.pop("out_idf", None)
    return final, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", choices=["single", "multi"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--replay-spec", default=None)
    ap.add_argument("--epw", default=DEFAULT_EPW_MULTI)
    a = ap.parse_args()

    run_dir = os.path.abspath(a.run_dir)
    os.makedirs(run_dir, exist_ok=True)
    prompt = open(a.prompt_file, encoding="utf-8").read()
    spec = json.load(open(a.replay_spec, encoding="utf-8")) if a.replay_spec else None
    if spec is not None:
        os.environ["EASYBS_REPAIR_ATTEMPTS"] = "0"   # replay must never call the LLM

    info = {"flow": a.flow, "replay": spec is not None,
            "model_env": os.environ.get("EASYBS_MODEL"),
            "repair_attempts_env": os.environ.get("EASYBS_REPAIR_ATTEMPTS")}
    t0 = time.time()
    log = open(os.path.join(run_dir, "worker.log"), "w", encoding="utf-8")
    final, spec_out, ok = {}, None, False
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            if a.flow == "single":
                final, spec_out = run_single(os.path.abspath(a.root), prompt, run_dir, spec)
            else:
                final, spec_out = run_multi(os.path.abspath(a.root), prompt, run_dir, spec, a.epw)
        ok = True
    except Exception:
        info["exception"] = traceback.format_exc()
        log.write(info["exception"])
    finally:
        log.close()

    info["wall_time_s"] = round(time.time() - t0, 3)
    meta = (final or {}).get("extraction_meta") or {}
    llm_s = float(meta.get("latency_s") or 0.0)
    llm_s += sum(float(m.get("latency_s") or 0.0) for m in (final or {}).get("repair_meta") or [])
    info["llm_time_s"] = round(llm_s, 3)
    info["tool_time_s"] = round(info["wall_time_s"] - llm_s, 3)
    info["geom_hash"] = idf_hash(os.path.join(run_dir, "geom.idf"))
    info["modified_hash"] = idf_hash(os.path.join(run_dir, "geom_modified.idf"))
    info["graph_completed"] = ok

    json.dump(_safe(final), open(os.path.join(run_dir, "final_state.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    if spec_out is not None:
        json.dump(_safe(spec_out), open(os.path.join(run_dir, "spec.json"), "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)
    json.dump(info, open(os.path.join(run_dir, "worker.json"), "w", encoding="utf-8"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
