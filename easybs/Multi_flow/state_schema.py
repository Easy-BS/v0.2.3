# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 12:28:38 2025

@author: user
"""

# langgraph_flow/state_schema.py (Multi_Zone)

from typing import TypedDict, Optional, Dict, List


class SimulationState(TypedDict, total=False):
    user_input: str                          # Original user question
    parsed_building_data: Dict               # Geometry and features parsed from user input
    relational_spec: Dict                    # Relative layout description before solving
    layout_diagnostics: List[Dict]           # Typed solver diagnostics (D1..D6)
    simulation_params: Dict                  # Derived values: schedules, HVAC, weather
    idf_path: str                            # Path to generated IDF file
    epw_path: str                            # Path to weather file
    simulation_output: Dict                  # EnergyPlus output results
    summary: str                             # Natural language summary of results
    errors: Optional[List[str]]              # Any error messages to surface
    extraction_meta: Dict                    # Stage A log: raw output, model, usage, latency
    repair_meta: List[Dict]                  # One entry per layout_repair LLM attempt
    layout_repair_attempts: int              # Number of repair attempts actually made
    model: str                               # Optional model override
    output_dir: str                          # EnergyPlus output folder
    message: str                             # Status message set by some nodes