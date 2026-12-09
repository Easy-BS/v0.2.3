# Appendix draft: Baseline conditions C1 and C2

## A.x.1 Purpose

Two baseline conditions isolate the contribution of the deterministic execution layer. Both receive the same natural-language descriptions as the proposed framework (C4). Neither uses the framework's extraction schema, layout solver or geometry tools.

| Condition | What the LLM produces | Feedback | Models | Repetitions |
|---|---|---|---|---|
| C1 Raw single shot | Complete IDF file | None | gpt-4o-mini-2024-07-18; o3; GPT-5.2; gpt-5.5-2026-04-23 | 10 (gpt-4o-mini), 3 (others) |
| C2 Structured prompt with iterative repair | Building, Zone, BuildingSurface:Detailed and FenestrationSurface:Detailed objects only, inserted into a fixed template | EnergyPlus severe and fatal messages, up to 3 repair rounds | gpt-4o-mini-2024-07-18 | 10 |
| C4 Proposed framework | Structured specification (Stage A) | Solver diagnostics, up to 2 repair rounds | gpt-4o-mini-2024-07-18 | 10 |

**Cases:** case 1 (three-storey childcare centre), case 3 (10 m × 10 m, three storeys), A0 (8-room residence), A3 (12-room held-out plan). The descriptions are identical to those used for C4 (Appendix A9).

## A.x.2 Model settings

- gpt-4o-mini: temperature 0, `max_completion_tokens` 16,000.
- o3, GPT-5.2 and GPT-5.5: `reasoning_effort` medium, `max_completion_tokens` 64,000, temperature not supported.
- All calls use the OpenAI Chat Completions API with a single user message. Up to 3 retries are made on infrastructure errors only (timeouts and HTTP errors). These are not counted as repair rounds.
- Weather: Seoul TMYx 2004–2018 for the single-zone cases and Incheon IWEC for the multi-zone cases, matching C4.
- EnergyPlus 8.9.0.

## A.x.3 C1 prompt (verbatim)

```
You are an expert EnergyPlus modeller. Write a complete, simulation-ready EnergyPlus input file (IDF) for EnergyPlus version 8.9 for the building described below.

Requirements:
- Model the building geometry with simple opaque and glazing constructions. Do not add any HVAC system (zones are free-floating).
- Thermal zoning: for a regular building described by overall dimensions, use one thermal zone per storey. For a building described room by room, use one thermal zone per named room and use the room names given in the description as zone names.
- Use Zone, BuildingSurface:Detailed and FenestrationSurface:Detailed objects with explicit vertex coordinates in metres.
- Model every wall shared by two zones as a matched pair of surfaces (Outside Boundary Condition = Surface, each surface naming the other). Model every floor/ceiling shared by two storeys the same way.
- Create exactly the windows and glass doors specified (count, size and facade). A glass door between two rooms is a matched pair of window subsurfaces on the shared wall.
- Set the Building North Axis to the stated orientation.
- Include Version, SimulationControl, Building, Timestep, RunPeriod (1 January to 31 December), GlobalGeometryRules, Material, Construction, WindowMaterial:SimpleGlazingSystem, the zones and surfaces, and Output:Variable for Zone Mean Air Temperature at hourly frequency.
- Return only the IDF text. Do not add explanations or Markdown formatting.

Building description:
"""{description}"""
```

## A.x.4 C2 prompts (verbatim)

The initial prompt is in `prompts/c2_structured.txt` and the repair prompt in `prompts/c2_repair.txt`. The fixed template (`prompts/c2_template.idf`) contains:
- SimulationControl, Timestep (4 per hour), an annual RunPeriod, and GlobalGeometryRules (UpperLeftCorner, CounterClockWise, World);
- a constant ground temperature of 18 °C;
- 7 named constructions: EXT_WALL, INT_WALL, ROOF, GROUND_FLOOR, INT_FLOOR, WINDOW, INT_GLASS;
- an hourly Zone Mean Air Temperature output.

The repair prompt returns up to 60 severe or fatal lines from `eplusout.err`, together with the model's previous objects. Repair stops at the first file that completes without severe or fatal errors, or after 3 rounds.

**Note:** C2 feeds back EnergyPlus errors only. It never feeds back the reference geometry, so a file can run without errors and still describe the wrong building.

## A.x.5 Scoring (applied identically to C1, C2 and C4)

A run's outcome is its first failing stage:

| Stage | Criterion |
|---|---|
| 1 No output or truncated | No IDF returned, or the output was cut off at the token limit |
| 3 EnergyPlus failure | Fatal error, or any severe error |
| 4 Geometry count | Number of zones or fenestration objects differs from the description |
| 5 Reference mismatch | Single-zone: total floor area (±1%), total window area (±1%) or building height (±0.01 m) differs from the description. Multi-zone: any room's plan rectangle differs from the reference layout by more than 0.01 m (after translation to a common origin) |
| 6 Pass | All checks satisfied |

Results are reported as k/n with Wilson 95% confidence intervals. The checks do not depend on orientation, so a model that rotates the coordinates instead of setting the North Axis is not penalised.
