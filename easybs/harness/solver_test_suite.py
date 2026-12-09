# -*- coding: utf-8 -*-
r"""
Solver diagnostic test suite (revision group G2).

Runs the topology-to-geometry solver (Multi_flow/nodes/layout_solver.py) on
hand-written relational specifications with known expected outcomes.

  - Valid controls: must resolve with NO diagnostics (any diagnostic counts as
    a false alarm).
  - Faulty inputs, one fault each, covering every diagnostic class D1 to D6:
    the expected class must be reported (otherwise it is a miss).
  - Behaviour characterisation: documents the equal-extent default rule
    (R9.1) and centring with an odd millimetre difference (R9.2).
  - Regression check (optional): re-solves every final specification from
    the C4 runs, to confirm that the solver used here reports nothing new.

No LLM, no EnergyPlus. Pure Python. Run from the LLM_EP_demo folder:

    python harness\solver_test_suite.py --root . --solver harness\g2\layout_solver_new.py --compare Multi_flow\nodes\layout_solver.py

--solver  : solver file to test (default: the installed Multi_flow\nodes\layout_solver.py)
--compare : optional second solver file, e.g. the installed one used for the C4 runs
The installed solver is only read, never modified.

Expected outcomes were written from the relational semantics, before running.
"""
import argparse
import csv
import glob
import importlib.util
import json
import os
import sys

# Paths are set in main() from the command line.
C4_RUNS = OUT_DIR = None


def load_solver(path, name, multi_flow_dir):
    """Import a layout_solver.py from any file path. state_schema.py is taken from Multi_flow."""
    if multi_flow_dir not in sys.path:
        sys.path.insert(0, multi_flow_dir)
    spec = importlib.util.spec_from_file_location(name, os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ helpers to write specs

def Z(w, d):
    return {"width": w, "depth": d}


def adj(a, b, d):
    return {"type": "adjacent", "a": a, "b": b, "direction": d}


def al(a, b, e):
    return {"type": "align", "a": a, "b": b, "edge": e}


def corner(z, c):
    return {"type": "corner", "zone": z, "corner": c}


def offset(a, b, e, dist):
    return {"type": "offset", "a": a, "b": b, "edge": e, "distance": dist}


def center(a, b):
    return {"type": "center", "a": a, "b": b}


def layout(zones, relations, footprint=None):
    L = {"zones": zones, "relations": relations}
    if footprint:
        L["footprint"] = {"width": footprint[0], "depth": footprint[1]}
    return L


# 2 x 2 grid used by many tests: A SW, B east of A, C north of A, D north of B (each 4 x 3 m)
GRID_Z = {"A": Z(4, 3), "B": Z(4, 3), "C": Z(4, 3), "D": Z(4, 3)}
GRID_R = [corner("A", "SW"), adj("A", "B", "E"), adj("A", "C", "N"), adj("B", "D", "N")]


def tests(refs):
    T = []

    def add(tid, cls, text, lay, expect=None, wext=None, wint=None, check=None):
        T.append({"id": tid, "class": cls, "description": text, "layout": lay,
                  "expect": expect, "windows_ext": wext or {}, "windows_int": wint or [], "check": check})

    # ---------------- valid controls (expect: no diagnostics)
    add("V01", "control", "2 x 2 grid, equal extents", layout(GRID_Z, GRID_R, (8, 6)))
    add("V02", "control", "Partial adjacency fixed by a flush wall",
        layout({"A": Z(4, 3), "B": Z(3, 2)}, [corner("A", "SW"), adj("A", "B", "E"), al("B", "A", "S")], (7, 3)))
    add("V03", "control", "Partial adjacency fixed by an offset",
        layout({"A": Z(4, 3), "B": Z(2, 1.5)}, [corner("A", "SW"), adj("A", "B", "N"), offset("A", "B", "W", 1.0)], (4, 4.5)))
    add("V04", "control", "Partial adjacency fixed by centring",
        layout({"A": Z(4, 3), "B": Z(2, 1.5)}, [corner("A", "SW"), adj("A", "B", "N"), center("A", "B")], (4, 4.5)))
    add("V05", "control", "No corner and no footprint (default anchor)",
        layout({"A": Z(4, 3), "B": Z(4, 3)}, [adj("A", "B", "E")]))
    add("V06", "control", "Redundant but consistent cycle (all 4 grid adjacencies)",
        layout(GRID_Z, GRID_R + [adj("C", "D", "E")], (8, 6)))
    for cid in ("A0", "A1", "A2", "A3"):
        add("V-" + cid, "control", "Reference specification of plan %s" % cid, refs[cid]["layout"])

    # ---------------- D1 under-specified
    add("D1a", "D1_UNDERSPECIFIED", "A room has no stated depth",
        layout({"A": Z(4, 3), "B": {"width": 4}}, [corner("A", "SW"), adj("A", "B", "E")], (8, 3)), "D1_UNDERSPECIFIED")
    add("D1b", "D1_UNDERSPECIFIED", "Unequal extents along the shared wall, no alignment stated",
        layout({"A": Z(4, 3), "B": Z(3, 2)}, [corner("A", "SW"), adj("A", "B", "E")], (7, 3)), "D1_UNDERSPECIFIED")
    add("D1c", "D1_UNDERSPECIFIED", "A relation names a room with no stated size",
        layout({"A": Z(4, 3)}, [corner("A", "SW"), adj("A", "X", "E")], (8, 3)), "D1_UNDERSPECIFIED")
    add("D1d", "D1_UNDERSPECIFIED", "Corner position given but no overall footprint",
        layout({"A": Z(4, 3), "B": Z(4, 3)}, [corner("A", "NE"), adj("A", "B", "W")]), "D1_UNDERSPECIFIED")
    add("D1e", "D1_UNDERSPECIFIED", "A room with a size but no relation to any other room",
        layout({"A": Z(4, 3), "B": Z(4, 3), "C": Z(2, 2)}, [corner("A", "SW"), adj("A", "B", "E")], (8, 5)), "D1_UNDERSPECIFIED")
    add("D1f", "D1_UNDERSPECIFIED", "No room sizes at all",
        layout({}, [adj("A", "B", "E")]), "D1_UNDERSPECIFIED")

    # ---------------- D2 contradictory
    add("D2a", "D2_CONFLICT", "Both west and east walls stated flush for rooms of different width",
        layout({"A": Z(4, 3), "B": Z(2, 2)}, [corner("A", "SW"), adj("A", "B", "N"), al("B", "A", "W"), al("B", "A", "E")], (4, 5)),
        "D2_CONFLICT")
    add("D2b", "D2_CONFLICT", "Inconsistent cycle: one room placed differently by two chains",
        layout({"A": Z(4, 3), "B": Z(4, 3), "C": Z(3, 3), "D": Z(4, 3)},
               [corner("A", "SW"), adj("A", "B", "E"), adj("A", "C", "N"), al("C", "A", "W"),
                adj("B", "D", "N"), adj("C", "D", "E")], (8, 6)), "D2_CONFLICT")
    add("D2c", "D2_CONFLICT", "Corner position contradicts an adjacency",
        layout({"A": Z(4, 3), "B": Z(3, 3)}, [corner("A", "SW"), corner("B", "SE"), adj("A", "B", "E")], (8, 3)),
        "D2_CONFLICT")
    add("D2d", "D2_CONFLICT", "Offset contradicts a flush-wall statement",
        layout({"A": Z(4, 3), "B": Z(2, 1.5)}, [corner("A", "SW"), adj("A", "B", "N"), al("B", "A", "W"),
                                               offset("A", "B", "W", 1.0)], (4, 4.5)), "D2_CONFLICT")
    add("D2e", "D2_CONFLICT", "An adjacency contradicted by a second chain (room placed elsewhere first)",
        layout(GRID_Z, [corner("A", "SW"), adj("A", "C", "N"), adj("C", "B", "E"), adj("A", "B", "E")], (8, 6)),
        "D2_CONFLICT")
    add("D2f", "D2_CONFLICT", "Centring contradicts a flush-wall statement",
        layout({"A": Z(4, 3), "B": Z(2, 1.5)}, [corner("A", "SW"), adj("A", "B", "N"), al("B", "A", "W"),
                                               center("A", "B")], (4, 4.5)), "D2_CONFLICT")

    # ---------------- D3 footprint
    add("D3a", "D3_FOOTPRINT", "A room extends beyond the stated footprint",
        layout({"A": Z(4, 3), "B": Z(4, 3)}, [corner("A", "SW"), adj("A", "B", "E")], (6, 6)), "D3_FOOTPRINT")
    add("D3b", "D3_FOOTPRINT", "Total room area exceeds the footprint area",
        layout(GRID_Z, GRID_R, (7, 6)), "D3_FOOTPRINT")

    # ---------------- D4 disconnected
    add("D4a", "D4_DISCONNECTED", "Two rooms in opposite corners with no shared wall",
        layout({"A": Z(3, 3), "B": Z(3, 3)}, [corner("A", "SW"), corner("B", "NE")], (10, 6)), "D4_DISCONNECTED")

    # ---------------- D5 overlap
    add("D5a", "D5_OVERLAP", "Two rooms both directly north of the same room, same alignment",
        layout({"A": Z(4, 3), "B": Z(4, 3), "C": Z(4, 3)}, [corner("A", "SW"), adj("A", "B", "N"), adj("A", "C", "N")], (4, 6)),
        "D5_OVERLAP")
    add("D5b", "D5_OVERLAP", "A narrower room flush east overlapping a full-width room",
        layout({"A": Z(4, 3), "B": Z(4, 3), "C": Z(2, 3)},
               [corner("A", "SW"), adj("A", "B", "N"), adj("A", "C", "N"), al("C", "A", "E")], (4, 6)), "D5_OVERLAP")

    # ---------------- D6 openings (non-blocking)
    add("D6a", "D6_OPENING", "Window wider than its wall",
        layout(GRID_Z, GRID_R, (8, 6)), "D6_OPENING", wext={"A": [{"ori": "S", "w": 5.0, "h": 1.2}]})
    add("D6b", "D6_OPENING", "Window specified for a room that does not exist",
        layout(GRID_Z, GRID_R, (8, 6)), "D6_OPENING", wext={"Q": [{"ori": "S", "w": 1.0, "h": 1.2}]})
    add("D6c", "D6_OPENING", "Interior glass door referencing a room that does not exist",
        layout(GRID_Z, GRID_R, (8, 6)), "D6_OPENING",
        wint=[{"room_a": "A", "room_b": "Q", "w": 1.0, "h": 2.0, "subtype": "Door"}])

    # ---------------- behaviour characterisation (R9.1, R9.2)
    add("C-R91", "characterisation", "Equal extents, no alignment stated: edges placed coincident (default rule)",
        layout({"A": Z(4, 3), "B": Z(4, 3)}, [corner("A", "SW"), adj("A", "B", "E")], (8, 3)),
        check=lambda rooms: "B south edge y = %.4f m (A: %.4f m)" % (rooms["B"][0][1], rooms["A"][0][1]))
    add("C-R92", "characterisation", "Centring with an odd millimetre difference (2.501 m vs 1.200 m)",
        layout({"A": Z(2.501, 3), "B": Z(1.2, 1.5)}, [corner("A", "SW"), adj("A", "B", "N"), center("A", "B")], (2.501, 4.5)),
        check=lambda rooms: "B west edge x = %.4f m (exact centre 0.6505 m)" % rooms["B"][0][0])
    return T


def run_suite(mod, refs):
    rows = []
    for t in tests(refs):
        state = {"user_input": t["id"], "parsed_building_data": {
            "layout": json.loads(json.dumps(t["layout"])),
            "windows_ext": t["windows_ext"], "windows_int": t["windows_int"],
            "geometry_source": "relations"}}
        out = mod.solve_layout(state)
        codes = sorted({d["code"] for d in out.get("layout_diagnostics") or []})
        blocking = [c for c in codes if c != "D6_OPENING"]
        rooms = (out.get("parsed_building_data") or {}).get("rooms") or {}
        if t["class"] == "control":
            outcome = "correct (no diagnostic)" if not codes else "FALSE ALARM"
        elif t["class"] == "characterisation":
            outcome = t["check"](rooms) if rooms else "not resolved"
        else:
            outcome = "detected" if t["expect"] in codes else "MISSED"
        rows.append({"id": t["id"], "class": t["class"], "description": t["description"],
                     "expected": t["expect"] or ("none" if t["class"] == "control" else "-"),
                     "observed": ";".join(codes) or "none",
                     "blocking": bool(blocking), "rooms_placed": len(rooms), "outcome": outcome,
                     "first_message": ((out.get("layout_diagnostics") or [{}])[0].get("message", ""))[:160]})
    return rows


def summarise(rows, label):
    print("\n=== %s ===" % label)
    print("%-6s %-18s %-26s %-40s %s" % ("id", "class", "expected", "observed", "outcome"))
    for r in rows:
        print("%-6s %-18s %-26s %-40s %s" % (r["id"], r["class"], r["expected"], r["observed"][:40], r["outcome"]))
    ctrl = [r for r in rows if r["class"] == "control"]
    faults = [r for r in rows if r["class"] not in ("control", "characterisation")]
    print("\nControls: %d/%d without diagnostics (false alarms: %d)" % (
        sum(r["outcome"].startswith("correct") for r in ctrl), len(ctrl),
        sum(r["outcome"] == "FALSE ALARM" for r in ctrl)))
    by = {}
    for r in faults:
        by.setdefault(r["class"], []).append(r)
    for c, rs in sorted(by.items()):
        print("%-18s detected %d/%d" % (c, sum(r["outcome"] == "detected" for r in rs), len(rs)))
    print("All fault classes: detected %d/%d" % (sum(r["outcome"] == "detected" for r in faults), len(faults)))


def regression(mod):
    specs = sorted(glob.glob(os.path.join(C4_RUNS, "A*", "rep*", "spec.json")))
    if not specs:
        print("\n(regression check skipped: no C4 spec.json files found)")
        return []
    rows = []
    for p in specs:
        spec = json.load(open(p, encoding="utf-8"))
        fs = json.load(open(os.path.join(os.path.dirname(p), "final_state.json"), encoding="utf-8"))
        before = sorted({d["code"] for d in fs.get("layout_diagnostics") or [] if d["code"] != "D6_OPENING"})
        spec = dict(spec)
        spec.pop("rooms", None)
        out = mod.solve_layout({"user_input": "regression", "parsed_building_data": spec})
        diags = [d for d in out.get("layout_diagnostics") or [] if d["code"] != "D6_OPENING"]
        after = sorted({d["code"] for d in diags})
        rows.append({"run": os.path.relpath(os.path.dirname(p), C4_RUNS), "blocking_in_C4": ";".join(before) or "none",
                     "blocking_now": ";".join(after) or "none", "changed": before != after,
                     "messages_now": " | ".join(d.get("message", "") for d in diags)})
    ch = [r for r in rows if r["changed"]]
    print("\nRegression on %d C4 final specifications: %d changed" % (len(rows), len(ch)))
    for r in ch:
        print("  %s: %s" % (r["run"], r["messages_now"]))
    return rows


def write_csv(rows, name):
    if not rows:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, name), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    global C4_RUNS, OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="LLM_EP_demo folder")
    ap.add_argument("--solver", default=None, help="solver file to test")
    ap.add_argument("--compare", default=None, help="optional second solver file")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    mf = os.path.join(root, "Multi_flow")
    solver = a.solver or os.path.join(mf, "nodes", "layout_solver.py")
    C4_RUNS = os.path.join(root, "harness_runs", "c4")
    OUT_DIR = os.path.join(root, "harness_runs", "g2_solver_suite")
    refs = json.load(open(os.path.join(root, "harness", "reference_multizone.json"), encoding="utf-8"))

    current = load_solver(solver, "solver_tested", mf)
    rows = run_suite(current, refs)
    summarise(rows, "Tested solver: " + os.path.abspath(solver))
    write_csv(rows, "suite_tested.csv")
    if a.compare:
        other = load_solver(a.compare, "solver_compare", mf)
        rows_o = run_suite(other, refs)
        summarise(rows_o, "Comparison solver: " + os.path.abspath(a.compare))
        write_csv(rows_o, "suite_compare.csv")
    write_csv(regression(current), "regression_c4.csv")
    print("\nCSV files written to", OUT_DIR)


if __name__ == "__main__":
    main()
