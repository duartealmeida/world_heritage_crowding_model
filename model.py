import os
import time
import pyflamegpu
import pyflamegpu.codegen
import random
import math
import json
import numpy as np

from datetime import datetime

LOCATION = "regaleira"
SCENARIO = "scenario" # change for the scenario name you want to run, e.g., "baseline", "scenario1", etc.

# Folders
MODEL_DATA_DIR = f"model_data/{LOCATION}"
RESULTS_DIR = f"results/{LOCATION}/{SCENARIO}"
print(f"Saving results to {RESULTS_DIR}")

# Visualization (set to True to visualize the simulation, False to run without visualization)
VISUALIZATION = True

# Simulation parameters
MODEL_NAME = "RegaleiraTwin"
TEST_MODE = True # If True, each simulated minute displays group/pedestrian counts and step time. 

rng = np.random
SET_SEED = False
RANDOM_SEED = 67
if SET_SEED:
    rng = np.random.default_rng(RANDOM_SEED)

STEP_TIME = 0.5 # seconds
SIMULATED_TIME = 9.5 * 3600 # seconds
NUM_STEPS = int(SIMULATED_TIME / STEP_TIME)  # Simulate 8.5 hours at 0.5s per step


# Group parameters
GROUP_STATES = {"MOVING": 0, "WAITING": 1, "DWELLING": 2, "EXITING": 3}
GROUP_SIZE_DIST = [0, 0.613899614, 0.214859647, 0.113534384, 0.057706355]
GROUP_SPEED_VALUES = [1.3, 1.08, 0.99, 0.9775, 0.935] 
EXPECTED_GROUP_SIZE = sum([(i+1) * GROUP_SIZE_DIST[i] for i in range(len(GROUP_SIZE_DIST))])
TIME_PER_PERSON = 2 # time in seconds it takes for one person to enter
PERCENTAGE_CROWD_AWARE_USERS = 0.0

# POI choice parameters
WEIGHT_POPULARITY = 1.0
WEIGHT_DISTANCE = 1.0
WEIGHT_CROWDING = 1.0
WEIGHT_QUEUE = 1.0

MAX_INTER_POI_DISTANCE = 485 # meters
MAX_WAIT_TIME = 68 * 60 # seconds

# POI parameters
POI_CLOSING_BUFFER_MINUTES = 10
DWELL_MAX_DISTANCE = 5
ISOLATION_RANGE = 40
CROWDING_RANGE = 10

# Entrance slots for the simulation, with the number of pedestrians allowed to enter at each time slot
ENTRANCE_SLOTS = {
  "10:00": 250,
  "10:30": 250,
  "11:00": 250,
  "11:30": 250,
  "12:00": 250,
  "12:30": 250,
  "13:00": 250,
  "13:30": 250,
  "14:00": 250,
  "14:30": 250,
  "15:00": 250,
  "15:30": 250,
  "16:00": 250,
  "16:30": 250,
  "17:30": 0,
}

# SFM Parameters 
TR = 0.5
A = 2.1 
B = 0.3 
A_OBS = 10
B_OBS = 0.2
SHOULDER_WIDTH = 0.45
B_GROUP_COHESION = 3
B_GROUP_REPULSION = 1
MAX_SPEED = 1.3 
INTERACTION_RADIUS = 1.0

# Enviroment data
BOUNDS = []
MODEL_BOUNDS = []
WALKABLE_GRID = {}
UNDERGROUND_WALKABLE_GRID = {}
UNDERGROUND_POI_FEATURES = []
POI_TYPES = []
POI_FEATURES = []
ZONE_NAMES = []
NUM_POIS = -1
NUM_GROUPS = -1

ENTRANCE = {}
EXIT = {}
FLOW_FIELDS = []
UNDERGROUND_FLOW_FIELDS = []
OBSTACLE_FIELD = []
GRID_COLS = -1
GRID_ROWS = -1
UNDERGROUND_GRID_COLS = -1
UNDERGROUND_GRID_ROWS = -1
CELL_SIZE = -1


NUM_PEDESTRIANS = sum(ENTRANCE_SLOTS.values())


def build_entrance_schedule(group_sizes):
    """Return equally distributed group entrance times for each pedestrian slot."""
    if not ENTRANCE_SLOTS or sum(ENTRANCE_SLOTS.values()) <= 0:
        raise ValueError("ENTRANCE_SLOTS must contain a positive number of pedestrians")
    if not group_sizes:
        return []

    slot_items = list(ENTRANCE_SLOTS.items())
    slot_starts = []
    for slot, _ in slot_items:
        hour, minute = (int(value) for value in slot.split(":"))
        slot_starts.append(hour * 3600 + minute * 60)

    slot_duration = (
        slot_starts[1] - slot_starts[0]
        if len(slot_starts) > 1
        else 30 * 60
    )
    if slot_duration <= 0:
        raise ValueError("ENTRANCE_SLOTS must be in chronological order")

    schedule = [0] * len(group_sizes)
    group_index = 0
    slot_index = 0

    while group_index < len(group_sizes) and slot_index < len(slot_items):
        slot_pedestrians = slot_items[slot_index][1]
        if slot_pedestrians <= 0:
            slot_index += 1
            continue
        slot_groups = []
        pedestrians_in_slot = 0
        first_group_index = group_index

        while group_index < len(group_sizes) and (
            pedestrians_in_slot < slot_pedestrians or not slot_groups
        ):
            group_size = group_sizes[group_index]
            slot_groups.append(group_size)
            pedestrians_in_slot += group_size
            group_index += 1

        group_durations = [TIME_PER_PERSON * size for size in slot_groups]
        total_group_duration = sum(group_durations)
        if len(slot_groups) > 1:
            inter_group_gap = max(
                0,
                (slot_duration - total_group_duration) / (len(slot_groups) - 1),
            )
        else:
            inter_group_gap = 0

        entrance_time = slot_starts[slot_index] - slot_starts[0]
        for offset, group_duration in enumerate(group_durations):
            schedule[first_group_index + offset] = round(entrance_time)
            entrance_time += group_duration + inter_group_gap

        slot_index += 1

    if group_index < len(group_sizes):
        raise ValueError("ENTRANCE_SLOTS do not contain enough pedestrians")

    return schedule


CROWDING_DATA = {
    "num_pedestrians":[],
    "num_groups":[],
    "num_isolated_groups":[],
    "mean_pedestrian_density":[],

    "num_groups_LOS_A":[],
    "num_groups_LOS_B":[],
    "num_groups_LOS_C":[],
    "num_groups_LOS_D":[],
    "num_groups_LOS_E":[],
    "num_groups_LOS_F":[],

    "num_groups_LOS_C_or_worse":[],
    "num_groups_LOS_D_or_worse":[],
    "num_groups_LOS_E_or_worse":[],

    "num_pedestrians_LOS_A":[],
    "num_pedestrians_LOS_B":[],
    "num_pedestrians_LOS_C":[],
    "num_pedestrians_LOS_D":[],
    "num_pedestrians_LOS_E":[],
    "num_pedestrians_LOS_F":[],

    "num_pedestrians_LOS_C_or_worse":[],
    "num_pedestrians_LOS_D_or_worse":[],
    "num_pedestrians_LOS_E_or_worse":[],

    "percentage_groups_LOS_A":[],
    "percentage_groups_LOS_B":[],
    "percentage_groups_LOS_C":[],
    "percentage_groups_LOS_D":[],
    "percentage_groups_LOS_E":[],
    "percentage_groups_LOS_F":[],

    "percentage_groups_LOS_C_or_worse":[],
    "percentage_groups_LOS_D_or_worse":[],
    "percentage_groups_LOS_E_or_worse":[],
    
    "percentage_pedestrians_LOS_A":[],
    "percentage_pedestrians_LOS_B":[],
    "percentage_pedestrians_LOS_C":[],
    "percentage_pedestrians_LOS_D":[],
    "percentage_pedestrians_LOS_E":[],
    "percentage_pedestrians_LOS_F":[],

    "percentage_pedestrians_LOS_C_or_worse":[],
    "percentage_pedestrians_LOS_D_or_worse":[],
    "percentage_pedestrians_LOS_E_or_worse":[],

    "percentage_isolated_groups":[],
}

GROUP_DATA = {
    "average_visited_pois": None,
    "std_visited_pois": None,
    "min_visited_pois": None,
    "max_visited_pois": None,
    "median_visited_pois": None,
    "average_visit_time_minutes": None,
    "max_visit_time_minutes": None,
    "min_visit_time_minutes": None,
}
POI_VISITATION_DATA = {}
POI_WAITING_DATA = {}
POI_BALKING_DATA = {}
ZONE_TOTAL_VISITATION = {}
ZONE_VISIT_PERCENTAGES = {}

# --------------- Conditions ----------------

@pyflamegpu.agent_function_condition
def is_inside() -> bool:
    return pyflamegpu.getVariableChar("is_inside") == 1

@pyflamegpu.agent_function_condition
def can_enter() -> bool:
    sim_time = int(pyflamegpu.getStepCounter() * pyflamegpu.environment.getPropertyFloat("dt"))
    return pyflamegpu.getVariableChar("is_inside") == 0 and sim_time >= pyflamegpu.getVariableInt("entrance_time")

@pyflamegpu.agent_function_condition
def will_choose_next_poi() -> bool:
    sim_time = int(pyflamegpu.getStepCounter() * pyflamegpu.environment.getPropertyFloat("dt"))
    return (
        pyflamegpu.getVariableChar("is_inside") == 1
        and pyflamegpu.getVariableChar("needs_poi_choice") == 1
        and sim_time >= pyflamegpu.getVariableInt("entrance_time")
    )

@pyflamegpu.agent_function_condition
def has_exited_venue() -> bool:
    return pyflamegpu.getVariableChar("exited") == 1

@pyflamegpu.agent_function_condition
def cell_info_output_not_done() -> bool:
    return pyflamegpu.getVariableChar("outputs_done") != 2 

@pyflamegpu.agent_function_condition
def is_leaving_poi() -> bool:
    return pyflamegpu.getVariableChar("is_leaving_poi") == 1

@pyflamegpu.agent_function_condition
def has_arrived_at_poi() -> bool:
    return pyflamegpu.getVariableChar("has_arrived_at_poi") == 1

@pyflamegpu.agent_function_condition
def waiting_for_poi_response() -> bool:
    return pyflamegpu.getVariableChar("has_arrived_at_poi") == 1 or pyflamegpu.getVariableChar("is_waiting") == 1

@pyflamegpu.agent_function_condition
def simulated_minute_passed()-> bool:
    return int(pyflamegpu.getStepCounter() * pyflamegpu.environment.getPropertyFloat("dt")) % 60 == 0

# Functions

# ------------  Device functions ------------------

@pyflamegpu.device_function
def distance(x1: float, y1: float, x2: float, y2: float) -> float:
    dx = x1 - x2
    dy = y1 - y2
    dist_sq = dx*dx + dy*dy + 1e-6
    dist = dist_sq * math.rsqrtf(dist_sq)
    return dist

@pyflamegpu.device_function
def dot_product(x1: float, y1: float, x2: float, y2: float) -> float:
    return x1 * x2 + y1 * y2

@pyflamegpu.device_function
def crowding_utility(x: float) -> float:
    if x < 0.179:
        return 0.0  # LOS A
    elif x < 0.270:
        return 0.2  # LOS B
    elif x < 0.455:
        return 0.4  # LOS C
    elif x < 0.714:
        return 0.6  # LOS D
    elif x < 1.333:
        return 0.8  # LOS E
    else:
        return 1.0  # LOS F



# ------------ Group functions ------------------

# Calculate centroid, check if reaches/leaves POI or if it is dwelling, and update members
@pyflamegpu.agent_function
def update_group_state(message_in: pyflamegpu.MessageBucket, message_out: pyflamegpu.MessageBucket):
    x_sum = 0.0
    y_sum = 0.0
    count = 0

    x = 0.0
    y = 0.0

    for msg in message_in(pyflamegpu.getVariableInt("group_id")):
        if msg.getVariableInt("layer") != pyflamegpu.getVariableInt("layer"):
            continue
        element_x = msg.getVariableFloat("x")
        element_y = msg.getVariableFloat("y")
        x_sum += element_x
        y_sum += element_y
        count += 1

    if count > 0:
        x = x_sum / count
        y = y_sum / count

    layer = pyflamegpu.getVariableInt("layer")
    target_poi = pyflamegpu.getVariableInt("target_poi")
    teleport = 0
    if layer == -1:
        pyflamegpu.setVariableChar("is_moving", 1)
        underground_poi_count = pyflamegpu.environment.getPropertyInt("num_underground_pois")
        if target_poi >= 1 and target_poi <= underground_poi_count:
            target_poi_x = pyflamegpu.environment.getPropertyFloat("underground_poi_x", target_poi - 1)
            target_poi_y = pyflamegpu.environment.getPropertyFloat("underground_poi_y", target_poi - 1)
            dist = distance(x, y, target_poi_x, target_poi_y)
            if dist < 2.0:
                underground_poi_type = pyflamegpu.environment.getPropertyInt("underground_poi_type", target_poi - 1)
                next_poi = pyflamegpu.environment.getPropertyInt("underground_poi_goto", target_poi - 1)
                if underground_poi_type == 2:
                    surface_poi = next_poi
                    pyflamegpu.setVariableInt("layer", 0)
                    pyflamegpu.setVariableInt("target_poi", surface_poi)
                    pyflamegpu.setVariableChar("needs_poi_choice", 1)
                    pyflamegpu.setVariableChar("is_moving", 1)
                    pyflamegpu.setVariableChar("has_arrived_at_poi", 0)
                    surface_x = pyflamegpu.environment.getPropertyFloat("poi_x", surface_poi)
                    surface_y = pyflamegpu.environment.getPropertyFloat("poi_y", surface_poi)
                    pyflamegpu.setVariableFloat("x", surface_x)
                    pyflamegpu.setVariableFloat("y", surface_y)
                    pyflamegpu.setVariableFloat("y_vis", -surface_y)
                    x = surface_x
                    y = surface_y
                    target_poi = surface_poi
                    layer = 0
                    teleport = 1
                else:
                    pyflamegpu.setVariableInt("target_poi", next_poi)
                    pyflamegpu.setVariableChar("is_moving", 1)
                    pyflamegpu.setVariableChar("has_arrived_at_poi", 0)
                    target_poi = next_poi
                    teleport = 0
        else:
            teleport = 0

        message_out.setKey(pyflamegpu.getVariableInt("group_id"))
        message_out.setVariableFloat("x", x)
        message_out.setVariableFloat("y", y)
        message_out.setVariableInt("target_poi", target_poi)
        message_out.setVariableChar("is_moving", pyflamegpu.getVariableChar("is_moving"))
        message_out.setVariableChar("exited", 0)
        message_out.setVariableInt("layer", layer)
        message_out.setVariableChar("teleport", teleport)
        pyflamegpu.setVariableFloat("x", x)
        pyflamegpu.setVariableFloat("y", y)
        pyflamegpu.setVariableFloat("y_vis", -y)
        return pyflamegpu.ALIVE
    exit_poi = pyflamegpu.environment.getPropertyInt("num_pois") - 1
    if target_poi == exit_poi:
        pyflamegpu.setVariableChar("is_exiting", 1)
    else:
        pyflamegpu.setVariableChar("is_exiting", 0)

    dwelling_start_time = pyflamegpu.getVariableInt("dwell_start_time")

    is_dwelling = pyflamegpu.getVariableChar("is_dwelling")
    is_waiting = pyflamegpu.getVariableChar("is_waiting")
    is_moving = 1
    sim_time = int(pyflamegpu.getStepCounter() * pyflamegpu.environment.getPropertyFloat("dt"))
    poi_closing_time = pyflamegpu.environment.getPropertyInt(
        "expositive_poi_closing_time"
    )
    poi_is_closed = 0
    if target_poi >= 0 and target_poi < exit_poi:
        poi_is_closed = sim_time >= poi_closing_time

    if poi_is_closed:
        if is_dwelling == 1:
            pyflamegpu.setVariableChar("is_leaving_poi", 1)
            pyflamegpu.setVariableInt("departing_poi", target_poi)
            # Closing cut the visit short, but it still counts as a visit
            pyflamegpu.setVariableInt("num_visited_pois", pyflamegpu.getVariableInt("num_visited_pois") + 1)
        pyflamegpu.setVariableChar("is_dwelling", 0)
        pyflamegpu.setVariableChar("is_waiting", 0)
        pyflamegpu.setVariableChar("has_arrived_at_poi", 0)
        pyflamegpu.setVariableInt("dwell_start_time", 0)
        if pyflamegpu.getVariableInt("resume_target_poi") >= 0:
            target_poi = pyflamegpu.getVariableInt("resume_target_poi")
            pyflamegpu.setVariableInt("target_poi", target_poi)
            pyflamegpu.setVariableInt("resume_target_poi", -1)
            pyflamegpu.setVariableChar("needs_poi_choice", 0)
        else:
            pyflamegpu.setVariableChar("needs_poi_choice", 1)
        is_moving = 1
    elif is_dwelling == 1:
        dwell_time = pyflamegpu.environment.getPropertyFloat("poi_dwell_time", target_poi)
        if (sim_time - dwelling_start_time) >= dwell_time:
            pyflamegpu.setVariableChar("is_leaving_poi", 1)
            pyflamegpu.setVariableInt("departing_poi", target_poi)
            pyflamegpu.setVariableChar("is_dwelling", 0)
            pyflamegpu.setVariableInt("dwell_start_time", 0)

            if target_poi < pyflamegpu.environment.getPropertyInt("num_pois") - 1:
                pyflamegpu.setVariableIntArray30("visited_pois", target_poi, 1)
                pyflamegpu.setVariableInt("num_visited_pois", pyflamegpu.getVariableInt("num_visited_pois") + 1)
                underground_poi = pyflamegpu.environment.getPropertyInt("underground_entrance_to", target_poi)
                if underground_poi > 0:
                    underground_x = pyflamegpu.environment.getPropertyFloat("underground_poi_x", underground_poi - 1)
                    underground_y = pyflamegpu.environment.getPropertyFloat("underground_poi_y", underground_poi - 1)
                    pyflamegpu.setVariableInt("layer", -1)
                    pyflamegpu.setVariableInt("target_poi", underground_poi)
                    pyflamegpu.setVariableFloat("x", underground_x)
                    pyflamegpu.setVariableFloat("y", underground_y)
                    pyflamegpu.setVariableFloat("y_vis", -underground_y)
                    pyflamegpu.setVariableChar("has_arrived_at_poi", 0)
                    pyflamegpu.setVariableChar("is_waiting", 0)
                    pyflamegpu.setVariableChar("is_moving", 1)
                    pyflamegpu.setVariableChar("needs_poi_choice", 0)
                    x = underground_x
                    y = underground_y
                    target_poi = underground_poi
                    layer = -1
                else:
                    resume_target_poi = pyflamegpu.getVariableInt("resume_target_poi")
                    if resume_target_poi >= 0:
                        target_poi = resume_target_poi
                        pyflamegpu.setVariableInt("target_poi", target_poi)
                        pyflamegpu.setVariableInt("resume_target_poi", -1)
                    else:
                        pyflamegpu.setVariableChar("needs_poi_choice", 1)
        else:
            is_moving = 0
    elif is_waiting == 1:
        is_moving = 0
    else:
        target_poi_x = pyflamegpu.environment.getPropertyFloat("poi_x", target_poi)
        target_poi_y = pyflamegpu.environment.getPropertyFloat("poi_y", target_poi)

        dist = distance(x, y, target_poi_x, target_poi_y)

        if target_poi == exit_poi:
            if dist < 1.0:
                pyflamegpu.setVariableChar("exited", 1)
                pyflamegpu.setVariableFloat("x", x)
                pyflamegpu.setVariableFloat("y", y)
                pyflamegpu.setVariableFloat("y_vis", -y)
                message_out.setKey(pyflamegpu.getVariableInt("group_id"))
                message_out.setVariableChar("exited", 1)
                message_out.setVariableChar("teleport", 0)
                message_out.setVariableInt("layer", layer)
                return pyflamegpu.ALIVE
        elif dist < pyflamegpu.random.uniformInt(2, 5):
            pyflamegpu.setVariableChar("has_arrived_at_poi", 1)
            is_moving = 0
        elif target_poi >= 0 and target_poi < exit_poi:
            nearest_poi = -1
            nearest_distance = pyflamegpu.environment.getPropertyFloat(
                "dwell_max_distance"
            )
            poi_index = 0
            while poi_index < exit_poi:
                poi_is_closed = sim_time >= poi_closing_time
                if (
                    poi_index != target_poi
                    and pyflamegpu.getVariableIntArray30(
                        "visited_pois", poi_index
                    ) == 0
                    and pyflamegpu.getVariableIntArray30(
                        "balked_pois", poi_index
                    ) == 0
                    and pyflamegpu.environment.getPropertyInt(
                        "poi_not_selectable", poi_index
                    ) == 0
                    and not poi_is_closed
                ):
                    poi_x = pyflamegpu.environment.getPropertyFloat(
                        "poi_x", poi_index
                    )
                    poi_y = pyflamegpu.environment.getPropertyFloat(
                        "poi_y", poi_index
                    )
                    poi_distance = distance(x, y, poi_x, poi_y)
                    if poi_distance < nearest_distance:
                        nearest_poi = poi_index
                        nearest_distance = poi_distance
                poi_index += 1

            if nearest_poi >= 0:
                pyflamegpu.setVariableInt("resume_target_poi", target_poi)
                target_poi = nearest_poi
                pyflamegpu.setVariableInt("target_poi", target_poi)
                pyflamegpu.setVariableChar("has_arrived_at_poi", 1)
                is_moving = 0

    
    message_out.setKey(pyflamegpu.getVariableInt("group_id"))
    message_out.setVariableFloat("x", x)
    message_out.setVariableFloat("y", y)
    message_out.setVariableInt("target_poi", target_poi)
    message_out.setVariableChar("is_moving", is_moving)
    message_out.setVariableChar("exited", 0)
    message_out.setVariableInt("layer", layer)
    if layer == -1:
        message_out.setVariableChar("teleport", 1)
    else:
        message_out.setVariableChar("teleport", 0)

    pyflamegpu.setVariableFloat("x", x)
    pyflamegpu.setVariableFloat("y", y)
    pyflamegpu.setVariableFloat("y_vis", -y)
        
    return pyflamegpu.ALIVE


# Happens when groups leave a POI.
@pyflamegpu.agent_function
def signal_poi_departure(message_in: pyflamegpu.MessageNone, message_out: pyflamegpu.MessageBucket):
    pyflamegpu.setVariableChar("is_leaving_poi", 0)
    departing_poi = pyflamegpu.getVariableInt("departing_poi")

    message_out.setKey(departing_poi)
    message_out.setVariableInt("group_id", pyflamegpu.getVariableInt("group_id"))
    message_out.setVariableInt("group_size", pyflamegpu.getVariableInt("size"))
    pyflamegpu.setVariableInt("departing_poi", -1)
    return pyflamegpu.ALIVE

# Happens when groups arrive at a POI.
@pyflamegpu.agent_function
def signal_poi_arrival(message_in: pyflamegpu.MessageNone, message_out: pyflamegpu.MessageBucket):
    target_poi = pyflamegpu.getVariableInt("target_poi")
    message_out.setKey(target_poi)
    message_out.setVariableInt("group_id", pyflamegpu.getVariableInt("group_id"))
    message_out.setVariableInt("group_size", pyflamegpu.getVariableInt("size"))
    return pyflamegpu.ALIVE


# Happens when groups wait for POI
@pyflamegpu.agent_function
def listen_to_poi(message_in: pyflamegpu.MessageBucket, message_out: pyflamegpu.MessageNone):
    
    pyflamegpu.setVariableChar("has_arrived_at_poi", 0)
    target_poi = pyflamegpu.getVariableInt("target_poi")
    group_id = pyflamegpu.getVariableInt("group_id")
    is_balked = False

    for msg in message_in(target_poi):

        enter_list_size = msg.getVariableInt("enter_list_size")
        balked_list_size = msg.getVariableInt("balked_list_size")
        queue_closed = msg.getVariableChar("queue_closed") == 1

        can_enter = False

        # Check whether this group was admitted by the POI
        for i in range(enter_list_size):
            if msg.getVariableIntArray2000("enter_list", i) == group_id:
                can_enter = True
                break

        for i in range(balked_list_size):
            if msg.getVariableIntArray2000("balked_list", i) == group_id:
                is_balked = True
                break
        if queue_closed:
            is_balked = True

        if is_balked:
            if 0 <= target_poi < pyflamegpu.environment.getPropertyInt("num_pois") - 1:
                pyflamegpu.setVariableIntArray30("balked_pois", target_poi, 1)
            pyflamegpu.setVariableChar("is_waiting", 0)
            pyflamegpu.setVariableChar("is_moving", 1)
            # Balked during a pass-by visit: carry on to the original target
            resume_target_poi = pyflamegpu.getVariableInt("resume_target_poi")
            if resume_target_poi >= 0:
                pyflamegpu.setVariableInt("target_poi", resume_target_poi)
                pyflamegpu.setVariableInt("resume_target_poi", -1)
                pyflamegpu.setVariableChar("needs_poi_choice", 0)
            else:
                pyflamegpu.setVariableChar("needs_poi_choice", 1)
        elif can_enter:
            pyflamegpu.setVariableChar("is_waiting", 0)
            pyflamegpu.setVariableChar("is_dwelling", 1)
            pyflamegpu.setVariableInt("dwell_start_time", int(pyflamegpu.getStepCounter() * pyflamegpu.environment.getPropertyFloat("dt")))
            if target_poi >= 0 and target_poi < pyflamegpu.environment.getPropertyInt("num_pois") - 1:
                pyflamegpu.setVariableIntArray30("visited_pois", target_poi, 1)
                zone_index = pyflamegpu.environment.getPropertyInt(
                    "poi_zone_index", target_poi
                )
                if (
                    zone_index >= 0
                    and pyflamegpu.getVariableIntArray30(
                        "visited_zones", zone_index
                    ) == 0
                ):
                    pyflamegpu.setVariableIntArray30(
                        "visited_zones", zone_index, 1
                    )
        else:
            pyflamegpu.setVariableChar("is_waiting", 1)


    return pyflamegpu.ALIVE


@pyflamegpu.agent_function
def calculate_next_poi(message_in: pyflamegpu.MessageBucket, message_out: pyflamegpu.MessageNone):
    num_pois = pyflamegpu.environment.getPropertyInt("num_pois")
    distance_stride = pyflamegpu.environment.getPropertyInt("distance_stride")
    visit_time = pyflamegpu.getVariableFloat("visit_time")
    entrance_time = pyflamegpu.getVariableInt("entrance_time")
    crowd_aware = pyflamegpu.getVariableChar("crowd_aware") == 1
    candidate_limit = num_pois - 1
    exit_poi = candidate_limit
    current_sim_time = (
        pyflamegpu.getStepCounter()
        * pyflamegpu.environment.getPropertyFloat("dt")
    )
    poi_closing_time = pyflamegpu.environment.getPropertyInt(
        "expositive_poi_closing_time"
    )
    # A new choice replaces any interrupted target (e.g. after an underground route)
    pyflamegpu.setVariableInt("resume_target_poi", -1)
    current_poi = pyflamegpu.getVariableInt("target_poi")
    current_location = 0
    if current_poi >= 0 and current_poi < exit_poi:
        current_location = current_poi + 1

    # If the estimated time to reach the exit is already longer than the remaining visit
    # budget, bypass all intermediate POIs and head straight for the exit.
    speed = 1.0
    distance_to_exit = pyflamegpu.environment.getPropertyFloat(
        "distance_matrix", current_location * distance_stride + exit_poi + 1
    )
    travel_time_to_exit = distance_to_exit / speed
    remaining_visit_time = visit_time - (current_sim_time - entrance_time)
    if travel_time_to_exit > remaining_visit_time:
        pyflamegpu.setVariableInt("target_poi", exit_poi)
        pyflamegpu.setVariableChar("needs_poi_choice", 0)
        return pyflamegpu.ALIVE

    component_count = 0
    i = 0
    while i < candidate_limit:
        poi_is_closed = current_sim_time >= poi_closing_time
        if (
            pyflamegpu.getVariableIntArray30("visited_pois", i) == 0
            and pyflamegpu.getVariableIntArray30("balked_pois", i) == 0
            and pyflamegpu.environment.getPropertyInt("poi_not_selectable", i) == 0
            and not poi_is_closed
        ):
            poi_location = i + 1
            distance = pyflamegpu.environment.getPropertyFloat(
                "distance_matrix", current_location * distance_stride + poi_location
            )
            popularity = pyflamegpu.environment.getPropertyFloat("poi_popularity", i)
            pyflamegpu.setVariableIntArray22("aux_idx", component_count, i)
            pyflamegpu.setVariableFloatArray22("aux_distance", component_count, distance)
            pyflamegpu.setVariableFloatArray22("aux_popularity", component_count, popularity)
            pyflamegpu.setVariableFloatArray22("aux_estimated_waiting_time", component_count, 0.0)
            pyflamegpu.setVariableFloatArray22("aux_pedestrian_density", component_count, 0.0)
            component_count += 1
        i += 1

    if component_count == 0:
        pyflamegpu.setVariableInt("target_poi", exit_poi)
        pyflamegpu.setVariableChar("needs_poi_choice", 0)
        return pyflamegpu.ALIVE

    if crowd_aware:
        i = 0
        while i < component_count:
            poi_id = pyflamegpu.getVariableIntArray22("aux_idx", i)
            for msg in message_in(poi_id):
                estimated_waiting_time = msg.getVariableFloat(
                    "estimated_waiting_time"
                )
                pyflamegpu.setVariableFloatArray22(
                    "aux_estimated_waiting_time", i, estimated_waiting_time
                )
                pedestrian_density = msg.getVariableFloat("pedestrian_density")
                pyflamegpu.setVariableFloatArray22(
                    "aux_pedestrian_density", i, pedestrian_density
                )
            i += 1

    max_inter_poi_distance = pyflamegpu.environment.getPropertyFloat(
        "max_inter_poi_distance"
    )
    max_wait_time = pyflamegpu.environment.getPropertyFloat("max_wait_time")
    weight_popularity = pyflamegpu.environment.getPropertyFloat(
        "weight_popularity"
    )
    weight_distance = pyflamegpu.environment.getPropertyFloat("weight_distance")
    weight_crowding = pyflamegpu.environment.getPropertyFloat("weight_crowding")
    weight_queue = pyflamegpu.environment.getPropertyFloat("weight_queue")
    sum_weights = 0.0
    i = 0
    while i < component_count:
        distance = pyflamegpu.getVariableFloatArray22("aux_distance", i)
        popularity = pyflamegpu.getVariableFloatArray22("aux_popularity", i)
        norm_distance = distance / max_inter_poi_distance
        utility = -weight_distance * norm_distance
        utility += weight_popularity * popularity
        if crowd_aware:
            estimated_waiting_time = pyflamegpu.getVariableFloatArray22(
                "aux_estimated_waiting_time", i
            )
            norm_waiting_time = estimated_waiting_time / max_wait_time
            if norm_waiting_time > 1.0:
                norm_waiting_time = 1.0
            utility -= weight_queue * norm_waiting_time
            pedestrian_density = pyflamegpu.getVariableFloatArray22(
                "aux_pedestrian_density", i
            )
            utility -= weight_crowding * crowding_utility(pedestrian_density)

        weight = math.__expf(utility)
        pyflamegpu.setVariableFloatArray22("aux_weight", i, weight)
        sum_weights += weight
        i += 1

    r = pyflamegpu.random.uniformFloat()
    cumulative_probability = 0.0
    chosen_component = component_count - 1
    i = 0
    while i < component_count:
        cumulative_probability += pyflamegpu.getVariableFloatArray22("aux_weight", i) / sum_weights
        if r <= cumulative_probability and chosen_component == component_count - 1:
            chosen_component = i
        i += 1

    chosen = pyflamegpu.getVariableIntArray22("aux_idx", chosen_component)
    pyflamegpu.setVariableInt("target_poi", chosen)
    pyflamegpu.setVariableChar("needs_poi_choice", 0)
    return pyflamegpu.ALIVE


@pyflamegpu.agent_function
def output_group_location(message_in: pyflamegpu.MessageNone, message_out: pyflamegpu.MessageSpatial2D):
    message_out.setLocation(pyflamegpu.getVariableFloat("x"), pyflamegpu.getVariableFloat("y"))
    message_out.setVariableInt("group_id", pyflamegpu.getVariableInt("group_id"))
    message_out.setVariableInt("size", pyflamegpu.getVariableInt("size"))
    message_out.setVariableInt("layer", pyflamegpu.getVariableInt("layer"))
    return pyflamegpu.ALIVE
    
@pyflamegpu.agent_function
def sense_nearby_groups(message_in: pyflamegpu.MessageSpatial2D, message_out: pyflamegpu.MessageNone):
    x = pyflamegpu.getVariableFloat("x")
    y = pyflamegpu.getVariableFloat("y")
    group_id = pyflamegpu.getVariableInt("group_id")
    crowding_range = pyflamegpu.environment.getPropertyInt("crowding_range")
    isolation_range = pyflamegpu.environment.getPropertyInt("isolation_range")
    is_isolated = 1
    num_surrounding_pedestrians = 0
    for msg in message_in(x,y):
        if msg.getVariableInt("layer") != pyflamegpu.getVariableInt("layer"):
            continue
        if msg.getVariableInt("group_id") == group_id:
            continue

        dist = distance(x,y,msg.getVariableFloat("x"), msg.getVariableFloat("y"))

        # Spatial messages also return groups beyond the radius, so check the distance
        if dist <= isolation_range:
            is_isolated = 0

        if dist < crowding_range:
            num_surrounding_pedestrians += msg.getVariableInt("size")

    pyflamegpu.setVariableInt("num_surrounding_pedestrians", num_surrounding_pedestrians)
    pyflamegpu.setVariableChar("isolated", is_isolated)
    return pyflamegpu.ALIVE

@pyflamegpu.agent_function
def calculate_pedestrian_density(message_in: pyflamegpu.MessageSpatial2D, message_out: pyflamegpu.MessageNone):
    x = pyflamegpu.getVariableFloat("x")
    y = pyflamegpu.getVariableFloat("y")
    layer = pyflamegpu.getVariableInt("layer")
    crowding_range = pyflamegpu.environment.getPropertyInt("crowding_range")

    num_cells = 0
    for msg in message_in(x,y):
        
        if msg.getVariableInt("layer") != layer:
            continue
        dist = distance(x,y,msg.getVariableFloat("x"), msg.getVariableFloat("y"))
        if dist <= crowding_range:
            num_cells += 1

    nearby_walkable_area = num_cells * pyflamegpu.environment.getPropertyFloat("cell_size")**2
    num_surrounding_pedestrians = pyflamegpu.getVariableInt("num_surrounding_pedestrians")

    area_per_person = nearby_walkable_area / (num_surrounding_pedestrians + 1e-6)
    pedestrian_density = 1/area_per_person if area_per_person > 0.0 else 0.0

   
    pyflamegpu.setVariableFloat("pedestrian_density", pedestrian_density)
        
    pyflamegpu.setVariableChar("los_A", 0)
    pyflamegpu.setVariableChar("los_B", 0)
    pyflamegpu.setVariableChar("los_C", 0)
    pyflamegpu.setVariableChar("los_D", 0)
    pyflamegpu.setVariableChar("los_E", 0)
    pyflamegpu.setVariableChar("los_F", 0)
    
    if area_per_person > 5.6:
        pyflamegpu.setVariableChar("los_A", 1)
    elif area_per_person > 3.7:
        pyflamegpu.setVariableChar("los_B", 1)
    elif area_per_person > 2.2:
        pyflamegpu.setVariableChar("los_C", 1)
    elif area_per_person > 1.4:
        pyflamegpu.setVariableChar("los_D", 1)
    elif area_per_person > 0.75:
        pyflamegpu.setVariableChar("los_E", 1)
    else:
        pyflamegpu.setVariableChar("los_F", 1)
        
    return pyflamegpu.ALIVE

@pyflamegpu.agent_function
def exit_venue(message_in: pyflamegpu.MessageNone, message_out: pyflamegpu.MessageNone):
    return pyflamegpu.ALIVE

# ------------ POI functions ----------------------------

@pyflamegpu.agent_function
def process_departures(message_in: pyflamegpu.MessageBucket, message_out: pyflamegpu.MessageNone):
    occupancy = pyflamegpu.getVariableInt("occupancy")

    for msg in message_in(pyflamegpu.getVariableInt("id")):
        group_size = msg.getVariableInt("group_size")
        if occupancy > 0:
            occupancy -= group_size

    pyflamegpu.setVariableInt("occupancy", occupancy)

    return pyflamegpu.ALIVE


@pyflamegpu.agent_function
def process_entrances(message_in: pyflamegpu.MessageBucket, message_out: pyflamegpu.MessageBucket):
    capacity = pyflamegpu.getVariableInt("capacity")
    walkable_area = pyflamegpu.getVariableFloat("walkable_area")

    queue_size = pyflamegpu.getVariableInt("queue_size")
    queue_capacity = pyflamegpu.getVariableInt("queue_capacity")
    queue_head = pyflamegpu.getVariableInt("queue_head")
    queue_tail = pyflamegpu.getVariableInt("queue_tail")
    occupancy = pyflamegpu.getVariableInt("occupancy")
    total_visitors = pyflamegpu.getVariableInt("total_visitors")

    new_entrances = 0

    enter_list_idx = 0
    current_time = int(
        pyflamegpu.getStepCounter()
        * pyflamegpu.environment.getPropertyFloat("dt")
    )
    closing_time = pyflamegpu.environment.getPropertyInt(
        "expositive_poi_closing_time"
    )
    message_out.setKey(pyflamegpu.getVariableInt("id"))
    message_out.setVariableChar("queue_closed", 0)
    if current_time >= closing_time:
        message_out.setVariableChar("queue_closed", 1)
        pyflamegpu.setVariableInt("queue_size", 0)
        pyflamegpu.setVariableInt("queue_head", 0)
        pyflamegpu.setVariableInt("queue_tail", 0)
        pyflamegpu.setVariableFloat("estimated_waiting_time", 0.0)
        message_out.setVariableInt("enter_list_size", 0)
        message_out.setVariableInt("balked_list_size", 0)
        message_out.setVariableInt("waiting_pedestrians", 0)
        message_out.setVariableFloat("estimated_waiting_time", 0.0)
        pedestrian_density = occupancy / walkable_area if walkable_area > 0.0 else 0.0
        message_out.setVariableFloat("pedestrian_density", pedestrian_density)
        return pyflamegpu.ALIVE

    # =========================================================
    # First process groups already waiting in the queue
    # =========================================================

    while (capacity <= 0 or occupancy < capacity) and queue_size > 0:
        next_group_id = pyflamegpu.getVariableIntArray2000("waiting_queue", queue_head)
        next_group_size = pyflamegpu.getVariableIntArray2000("waiting_queue_sizes", queue_head)
        wait_start_time = pyflamegpu.getVariableIntArray2000("waiting_queue_times", queue_head)

        # Check if the group at the head can enter
        if capacity > 0 and (occupancy + next_group_size) > capacity:
            break

        occupancy += next_group_size
        new_entrances += next_group_size
        current_time = pyflamegpu.getStepCounter() * pyflamegpu.environment.getPropertyFloat("dt")
        wait_time = current_time - wait_start_time
        pyflamegpu.setVariableFloat(
            "total_wait_time",
            pyflamegpu.getVariableFloat("total_wait_time") + wait_time,
        )
        pyflamegpu.setVariableInt("completed_waiting_groups", pyflamegpu.getVariableInt("completed_waiting_groups") + 1)
        pyflamegpu.setVariableInt(
            "total_groups_entered",
            pyflamegpu.getVariableInt("total_groups_entered") + 1,
        )
        if wait_time > pyflamegpu.getVariableFloat("max_wait_time"):
            pyflamegpu.setVariableFloat("max_wait_time", wait_time)

        message_out.setVariableIntArray2000("enter_list", enter_list_idx, next_group_id)
        
        enter_list_idx += 1

        queue_head = (queue_head + 1) % queue_capacity
        queue_size -= 1

    # =========================================================
    # Then process new arrivals
    # =========================================================

    waiting_pedestrians = 0
    i = 0
    while i < queue_size:
        queue_index = (queue_head + i) % queue_capacity
        waiting_pedestrians += pyflamegpu.getVariableIntArray2000(
            "waiting_queue_sizes", queue_index
        )
        i += 1

    balked_list_idx = 0
    dwell_time = pyflamegpu.getVariableInt("dwell_time")
    max_wait_time = pyflamegpu.environment.getPropertyFloat("max_wait_time")
    for msg in message_in(pyflamegpu.getVariableInt("id")):

        group_id = msg.getVariableInt("group_id")
        group_size = msg.getVariableInt("group_size")
        estimated_waiting_time = (
            float(waiting_pedestrians) * float(dwell_time) / float(capacity)
            if waiting_pedestrians > 0 and capacity > 0 and dwell_time >= 0
            else 0.0
        )
        if (
            estimated_waiting_time > max_wait_time
            or queue_size >= queue_capacity
        ):
            message_out.setVariableIntArray2000(
                "balked_list", balked_list_idx, group_id
            )
            balked_list_idx += 1
            continue

        # Group can enter immediately
        if queue_size == 0 and (
            capacity <= 0 or (occupancy + group_size) <= capacity
        ):
            occupancy += group_size
            new_entrances += group_size
            pyflamegpu.setVariableInt(
                "total_groups_entered",
                pyflamegpu.getVariableInt("total_groups_entered") + 1,
            )
            pyflamegpu.setVariableInt(
                "groups_did_not_wait",
                pyflamegpu.getVariableInt("groups_did_not_wait") + 1,
            )
            pyflamegpu.setVariableInt(
                "visitors_did_not_wait",
                pyflamegpu.getVariableInt("visitors_did_not_wait") + group_size,
            )
            message_out.setVariableIntArray2000("enter_list", enter_list_idx, group_id)
            enter_list_idx += 1

        # Otherwise add it to the waiting queue
        elif queue_size < queue_capacity:
            pyflamegpu.setVariableIntArray2000("waiting_queue", queue_tail, group_id)
            pyflamegpu.setVariableIntArray2000("waiting_queue_sizes", queue_tail, group_size)
            pyflamegpu.setVariableIntArray2000("waiting_queue_times", queue_tail, int(pyflamegpu.getStepCounter() * pyflamegpu.environment.getPropertyFloat("dt")))
            queue_tail = (queue_tail + 1) % queue_capacity
            queue_size += 1
            waiting_pedestrians += group_size

    message_out.setVariableInt("enter_list_size", enter_list_idx)
    message_out.setVariableInt("balked_list_size", balked_list_idx)
    pyflamegpu.setVariableInt("occupancy", occupancy)
    pyflamegpu.setVariableInt("total_visitors", total_visitors + new_entrances)
    pyflamegpu.setVariableInt("queue_size", queue_size)
    pyflamegpu.setVariableInt("queue_head", queue_head)
    pyflamegpu.setVariableInt("queue_tail", queue_tail)
    message_out.setVariableInt("waiting_pedestrians", waiting_pedestrians)
    estimated_waiting_time = (
        float(waiting_pedestrians) * float(dwell_time) / float(capacity)
        if waiting_pedestrians > 0 and capacity > 0 and dwell_time >= 0
        else 0.0
    )
    pyflamegpu.setVariableFloat(
        "estimated_waiting_time", estimated_waiting_time
    )
    message_out.setVariableFloat(
        "estimated_waiting_time", estimated_waiting_time
    )
    pedestrian_density = occupancy / walkable_area if walkable_area > 0.0 else 0.0
    message_out.setVariableFloat("pedestrian_density", pedestrian_density)

    return pyflamegpu.ALIVE

# ------------ Pedestrian functions ---------------------

@pyflamegpu.agent_function
def spawn( message_in: pyflamegpu.MessageNone, message_out: pyflamegpu.MessageNone):
    pyflamegpu.setVariableChar("is_inside", 1)
    return pyflamegpu.ALIVE


@pyflamegpu.agent_function
def get_group_info(message_in: pyflamegpu.MessageBucket, message_out: pyflamegpu.MessageNone):
    # Use bucket messaging
    exited = 0
    for msg in message_in(pyflamegpu.getVariableInt("group_id")):
        exited = msg.getVariableChar("exited")

        pyflamegpu.setVariableInt("target_poi", msg.getVariableInt("target_poi"))
        pyflamegpu.setVariableChar("is_moving", msg.getVariableChar("is_moving"))
        pyflamegpu.setVariableInt("layer", msg.getVariableInt("layer"))
        pyflamegpu.setVariableFloat("group_centroid_x", msg.getVariableFloat("x"))
        pyflamegpu.setVariableFloat("group_centroid_y", msg.getVariableFloat("y"))
        if msg.getVariableChar("teleport") == 1:
            # Spread members around the tunnel point: on the exact same spot, repulsion is zero
            new_x = msg.getVariableFloat("x") + (2.0 * pyflamegpu.random.uniformFloat() - 1.0) * 0.1
            new_y = msg.getVariableFloat("y") + (2.0 * pyflamegpu.random.uniformFloat() - 1.0) * 0.1
            pyflamegpu.setVariableFloat("x", new_x)
            pyflamegpu.setVariableFloat("y", new_y)
            pyflamegpu.setVariableFloat("y_vis", -new_y)
        break

    pyflamegpu.setVariableChar("exited", exited)
    return pyflamegpu.ALIVE

# --- Cell functions ------------------
@pyflamegpu.agent_function
def output_cell_info(message_in: pyflamegpu.MessageNone, message_out: pyflamegpu.MessageSpatial2D):
    num_pois = pyflamegpu.environment.getPropertyInt("num_pois")
    message_out.setLocation(pyflamegpu.getVariableFloat("x"), pyflamegpu.getVariableFloat("y"))
    message_out.setVariableInt("layer", pyflamegpu.getVariableInt("layer"))
    for i in range(num_pois):
        flow_angle = pyflamegpu.getVariableIntArray22("flow_angle_list", i)
        message_out.setVariableIntArray22("flow_angle_list", i, flow_angle)
    for i in range(3):
        underground_flow_angle = pyflamegpu.getVariableIntArray3("underground_flow_angle_list", i)
        message_out.setVariableIntArray3("underground_flow_angle_list", i, underground_flow_angle)

    message_out.setVariableInt("nearby_obstacle_angle", pyflamegpu.getVariableInt("nearby_obstacle_angle"))
    message_out.setVariableInt("is_obstacle", pyflamegpu.getVariableInt("is_obstacle"))
    return pyflamegpu.ALIVE

@pyflamegpu.agent_function
def output_cell_location(message_in: pyflamegpu.MessageNone, message_out: pyflamegpu.MessageSpatial2D):
    if pyflamegpu.getVariableInt("is_obstacle") == 0:
        message_out.setLocation(pyflamegpu.getVariableFloat("x"), pyflamegpu.getVariableFloat("y")) 
        message_out.setVariableInt("layer", pyflamegpu.getVariableInt("layer"))
    return pyflamegpu.ALIVE

# --- SFM Functions -------------

@pyflamegpu.agent_function
def output_pedestrian_location(message_in: pyflamegpu.MessageNone, message_out: pyflamegpu.MessageSpatial2D):
    message_out.setLocation(pyflamegpu.getVariableFloat("x"), pyflamegpu.getVariableFloat("y"))
    message_out.setVariableInt("group_id", pyflamegpu.getVariableInt("group_id"))
    message_out.setVariableInt("sender_id", pyflamegpu.getID())
    message_out.setVariableInt("layer", pyflamegpu.getVariableInt("layer"))
    return pyflamegpu.ALIVE

@pyflamegpu.agent_function
def compute_environment_forces(message_in: pyflamegpu.MessageSpatial2D, message_out: pyflamegpu.MessageNone):
    x = pyflamegpu.getVariableFloat("x")
    y = pyflamegpu.getVariableFloat("y")
    vx = pyflamegpu.getVariableFloat("vx")
    vy = pyflamegpu.getVariableFloat("vy")
    shoulder_width = pyflamegpu.environment.getPropertyFloat("shoulder_width")
    desired_speed = pyflamegpu.getVariableFloat("desired_speed")
    target_poi = pyflamegpu.getVariableInt("target_poi")
    num_pois = pyflamegpu.environment.getPropertyInt("num_pois")
    is_moving = pyflamegpu.getVariableChar("is_moving")
    layer = pyflamegpu.getVariableInt("layer")

    group_centroid_x = pyflamegpu.getVariableFloat("group_centroid_x")
    group_centroid_y = pyflamegpu.getVariableFloat("group_centroid_y")

    tau = pyflamegpu.environment.getPropertyFloat("tau")

    fx = 0.0
    fy = 0.0

    A_OBS = pyflamegpu.environment.getPropertyFloat("A_obs")
    B_OBS = pyflamegpu.environment.getPropertyFloat("B_obs")

    # Keep the nearest valid individual flow as a fallback for bad centroid samples.
    min_distance = 1000.0
    min_flow_distance = 1000.0
    flow_angle = -1
    obstacle_angle = -1
    for msg in message_in(x, y):
        if msg.getVariableInt("layer") != layer:
            continue
        is_obstacle = msg.getVariableInt("is_obstacle")
        if is_obstacle == 1:
            continue

        cell_x = msg.getVariableFloat("x")
        cell_y = msg.getVariableFloat("y")

        dist = distance(x, y, cell_x, cell_y)
        if layer == 0 and target_poi >= 0 and target_poi < num_pois:
            candidate_flow_angle = msg.getVariableIntArray22("flow_angle_list", target_poi)
            if (
                candidate_flow_angle >= 0
                and candidate_flow_angle < 360
                and dist < min_flow_distance
            ):
                min_flow_distance = dist
                flow_angle = candidate_flow_angle
        elif layer == -1 and target_poi >= 1 and target_poi <= 3:
            candidate_flow_angle = msg.getVariableIntArray3("underground_flow_angle_list", target_poi - 1)
            if (
                candidate_flow_angle >= 0
                and candidate_flow_angle < 360
                and dist < min_flow_distance
            ):
                min_flow_distance = dist
                flow_angle = candidate_flow_angle

        if dist < min_distance:
            min_distance = dist
            nearby_obstacle_angle = msg.getVariableInt("nearby_obstacle_angle")
            obstacle_angle = nearby_obstacle_angle

    # check if centroid is in a valid cell (group is separated)
    centroid_in_walkable_cell = 0
    cell_size = pyflamegpu.environment.getPropertyFloat("cell_size")
    for msg in message_in(group_centroid_x, group_centroid_y):
        if msg.getVariableInt("layer") != layer:
            continue
        if msg.getVariableInt("is_obstacle") == 1:
            continue

        cell_x = msg.getVariableFloat("x")
        cell_y = msg.getVariableFloat("y")
        dist = distance(group_centroid_x, group_centroid_y, cell_x, cell_y)
        if dist < (cell_size * 0.5):
            centroid_in_walkable_cell = 1
            break

    if centroid_in_walkable_cell == 0:
        pyflamegpu.setVariableChar("disable_cohesion", 1)

    dx = 0.0
    dy = 0.0
    if flow_angle >= 0:
        dx = pyflamegpu.environment.getPropertyFloat("angle_to_vx", flow_angle)
        dy = pyflamegpu.environment.getPropertyFloat("angle_to_vy", flow_angle)

    real_speed = desired_speed

    
    if obstacle_angle != -1:
        obs_dx = pyflamegpu.environment.getPropertyFloat("angle_to_vx", obstacle_angle)
        obs_dy = pyflamegpu.environment.getPropertyFloat("angle_to_vy", obstacle_angle)
        rep = A_OBS * math.exp((shoulder_width/2) / B_OBS) # distance is effectively 0 since it's a neighboring cell
        
        fx += rep * obs_dx
        fy += rep * obs_dy
        
    if is_moving == 1:
        desired_vx = real_speed * dx
        desired_vy = real_speed * dy
        fx += (desired_vx - vx) / tau
        fy += (desired_vy - vy) / tau


    pyflamegpu.setVariableFloat("fx", fx)
    pyflamegpu.setVariableFloat("fy", fy)

    return pyflamegpu.ALIVE

@pyflamegpu.agent_function
def compute_forces(message_in: pyflamegpu.MessageSpatial2D, message_out: pyflamegpu.MessageNone):

    x = pyflamegpu.getVariableFloat("x")
    y = pyflamegpu.getVariableFloat("y")

    fx = pyflamegpu.getVariableFloat("fx")
    fy = pyflamegpu.getVariableFloat("fy")

    A = pyflamegpu.environment.getPropertyFloat("A")
    B = pyflamegpu.environment.getPropertyFloat("B")

    group_cohesion = pyflamegpu.environment.getPropertyFloat("B_group_cohesion")
    group_repulsion = pyflamegpu.environment.getPropertyFloat("B_group_repulsion")
    shoulder_width = pyflamegpu.environment.getPropertyFloat("shoulder_width")
    interaction_radius = pyflamegpu.environment.getPropertyFloat("interaction_radius")

    my_group = pyflamegpu.getVariableInt("group_id")
    group_size = pyflamegpu.getVariableInt("group_size")
    layer = pyflamegpu.getVariableInt("layer")

    for msg in message_in(x, y):
        if msg.getVariableInt("layer") != layer:
            continue
        if msg.getVariableInt("sender_id") == pyflamegpu.getID():
            continue

        ox = msg.getVariableFloat("x")
        oy = msg.getVariableFloat("y")
        dx = x - ox
        dy = y - oy

        dist_sq = dx*dx + dy*dy + 1e-6
        inv_dist = math.rsqrtf(dist_sq)
        dist = dist_sq * inv_dist

        if msg.getVariableInt("group_id") == my_group:
            if dist < 0.8:
                fx += group_repulsion * dx * inv_dist
                fy += group_repulsion * dy * inv_dist
            continue
        
        if dist > interaction_radius:
            continue
        
        d_eff = dist - shoulder_width
        rep = A * math.__expf(-d_eff / B)

        fx += rep * dx * inv_dist
        fy += rep * dy * inv_dist

    if group_size > 1 and pyflamegpu.getVariableChar("disable_cohesion") == 0:
        gx = pyflamegpu.getVariableFloat("group_centroid_x") 
        gy = pyflamegpu.getVariableFloat("group_centroid_y")

        dx = gx - x
        dy = gy - y

        dist_sq = dx*dx + dy*dy + 1e-6
        inv_dist = math.rsqrtf(dist_sq)
        dist_to_group_center = distance(x, y, gx, gy)

        group_attraction_threshold = 0.0
        if group_size > 2:
            group_attraction_threshold = (group_size - 1)/2
        else:
            group_attraction_threshold = 1.0

        if  dist_to_group_center > group_attraction_threshold:
            fx += group_cohesion * dx * inv_dist
            fy += group_cohesion * dy * inv_dist


    pyflamegpu.setVariableFloat("fx", fx)
    pyflamegpu.setVariableFloat("fy", fy)
        
    return pyflamegpu.ALIVE

@pyflamegpu.agent_function
def integrate(message_in: pyflamegpu.MessageSpatial2D, message_out: pyflamegpu.MessageNone):

    dt = pyflamegpu.environment.getPropertyFloat("dt")
    max_speed = pyflamegpu.environment.getPropertyFloat("max_speed")

    x = pyflamegpu.getVariableFloat("x")
    y = pyflamegpu.getVariableFloat("y")
    vx = pyflamegpu.getVariableFloat("vx")
    vy = pyflamegpu.getVariableFloat("vy")

    fx = pyflamegpu.getVariableFloat("fx")
    fy = pyflamegpu.getVariableFloat("fy")
    is_moving = pyflamegpu.getVariableChar("is_moving")
    stuck_steps = pyflamegpu.getVariableInt("stuck_steps")
    layer = pyflamegpu.getVariableInt("layer")

    if is_moving == 0:
        vx = 0
        vy = 0
        pyflamegpu.setVariableChar("disable_cohesion", 0)

    vx += fx * dt
    vy += fy * dt

    speed_sq = vx*vx + vy*vy
    if speed_sq > max_speed * max_speed:
        inv = max_speed / math.sqrtf(speed_sq)
        vx *= inv
        vy *= inv

    dx = vx * dt
    dy = vy * dt
    travelled_dist = math.sqrtf(dx*dx + dy*dy)

    x_next = x + dx
    y_next = y + dy

    collision = False
    normal_x = 0.0
    normal_y = 0.0
    for msg in message_in(x_next, y_next):
        if msg.getVariableInt("layer") != layer:
            continue
        cell_x = msg.getVariableFloat("x")
        cell_y = msg.getVariableFloat("y")
        is_obstacle = msg.getVariableInt("is_obstacle")
        if is_obstacle != 1:
            continue

        dist = distance(x_next, y_next, cell_x, cell_y)

        if dist < 0.5:
            collision = True
            break
    
    if not collision:
        x = x_next
        y = y_next
        
    else:
        vx = -vx
        vy = -vy
        travelled_dist = 0.0
        pyflamegpu.setVariableChar("disable_cohesion", 1)


    pyflamegpu.setVariableFloat("x", x)
    pyflamegpu.setVariableFloat("y", y)
    pyflamegpu.setVariableFloat("vx", vx)
    pyflamegpu.setVariableFloat("vy", vy)
    pyflamegpu.setVariableInt("stuck_steps", stuck_steps)

    # Animation
    if pyflamegpu.environment.getPropertyChar("visualization") == 1:
        is_first_foot_phase = pyflamegpu.getVariableChar("first_foot_phase")
        keyframe = pyflamegpu.getVariableFloat("keyframe_vis")

        if is_first_foot_phase == 1:
            keyframe += travelled_dist
        else:
            keyframe -= travelled_dist

        if keyframe >= 1.0:
            keyframe = 1.0
            is_first_foot_phase = 0

        elif keyframe <= 0.0:
            keyframe = 0.0
            is_first_foot_phase = 1

        pyflamegpu.setVariableFloat("y_vis", -y)
        pyflamegpu.setVariableFloat("vy_vis", -vy)
        pyflamegpu.setVariableFloat("keyframe_vis", keyframe)
        pyflamegpu.setVariableChar("first_foot_phase", is_first_foot_phase)

    return pyflamegpu.ALIVE

@pyflamegpu.agent_function
def notify_group(message_in: pyflamegpu.MessageNone, message_out: pyflamegpu.MessageBucket):
    message_out.setKey(pyflamegpu.getVariableInt("group_id"))
    message_out.setVariableFloat("x", pyflamegpu.getVariableFloat("x"))
    message_out.setVariableFloat("y", pyflamegpu.getVariableFloat("y"))
    message_out.setVariableInt("layer", pyflamegpu.getVariableInt("layer"))
    return pyflamegpu.ALIVE

# ------- Agent definitions ------------------~

def cell_agent_definition(model):
    agent = model.newAgent("cell")
    agent.newState("private")
    agent.newState("public")

    agent.newVariableChar("outputs_done", 0)
    agent.newVariableFloat("x") #center x coordinate
    agent.newVariableFloat("y") #center y coordinate
    agent.newVariableFloat("y_vis") #center y coordinate
    agent.newVariableFloat("z", -0.01) #center z coordinate
    agent.newVariableInt("layer", 0)

    agent.newVariableArrayInt("flow_angle_list", NUM_POIS) #flow field angle for each POI, -1 if obstacle
    agent.newVariableArrayInt("underground_flow_angle_list", 3)
    agent.newVariableInt("nearby_obstacle_angle") #number of adjacent obstacle cells, used for visualization and debugging
    agent.newVariableInt("is_obstacle", 1) #flag indicating if the cell is an obstacle

    func_output_data = agent.newRTCFunction("output_cell_info", pyflamegpu.codegen.translate(output_cell_info))
    func_output_data.setMessageOutput("cell_info")
    func_output_data.setInitialState("private")
    func_output_data.setEndState("private")

    func_output_location = agent.newRTCFunction("output_cell_location", pyflamegpu.codegen.translate(output_cell_location))
    func_output_location.setMessageOutput("walkable_cell_location")
    func_output_location.setInitialState("private")
    func_output_location.setEndState("public")
    
def group_agent_definition(model):
    agent = model.newAgent("group")
    agent.newState("out")
    agent.newState("in")
    agent.newState("exited")

    # Group characteristics
    agent.newVariableInt("group_id")
    agent.newVariableInt("size")
    agent.newVariableInt("type")

    # Spatial variables
    agent.newVariableFloat("x")
    agent.newVariableFloat("y")
    agent.newVariableFloat("y_vis")
    agent.newVariableFloat("z", 0.0)
    agent.newVariableInt("layer", 0)

    # Auxiliary variables
    agent.newVariableArrayInt("utilities", 30)
    agent.newVariableArrayInt("aux_idx", 22)
    agent.newVariableArrayFloat("aux_distance", 22)
    agent.newVariableArrayFloat("aux_popularity", 22)
    agent.newVariableArrayFloat("aux_estimated_waiting_time", 22)
    agent.newVariableArrayFloat("aux_pedestrian_density", 22)
    agent.newVariableArrayFloat("aux_weight", 22)
    agent.newVariableChar("crowd_aware", 0)

    # State flags
    agent.newVariableChar("is_inside", 0)
    agent.newVariableChar("needs_poi_choice", 1)
    agent.newVariableChar("has_arrived_at_poi")
    agent.newVariableChar("is_waiting")
    agent.newVariableChar("is_dwelling")
    agent.newVariableChar("is_moving", 1)
    agent.newVariableChar("is_leaving_poi")
    agent.newVariableChar("is_exiting", 0)
    agent.newVariableChar("exited", 0)

    # State Variables
    agent.newVariableArrayInt("visited_pois", 30)
    agent.newVariableArrayInt("balked_pois", 30)
    agent.newVariableArrayInt("visited_zones", 30)
    agent.newVariableInt("target_poi")
    agent.newVariableInt("resume_target_poi", -1)
    agent.newVariableInt("departing_poi", -1)
    agent.newVariableInt("dwell_start_time")
    
    # Visitation characteristics
    agent.newVariableInt("entrance_time")
    agent.newVariableFloat("visit_time")

    # Statistic variables
    agent.newVariableInt("num_surrounding_pedestrians")
    agent.newVariableChar("isolated")
    agent.newVariableFloat("pedestrian_density")
    agent.newVariableChar("los_A")
    agent.newVariableChar("los_B")
    agent.newVariableChar("los_C")
    agent.newVariableChar("los_D")
    agent.newVariableChar("los_E")
    agent.newVariableChar("los_F")
    agent.newVariableInt("num_visited_pois")


    # Functions

    func_spawn = agent.newRTCFunction("spawn", pyflamegpu.codegen.translate(spawn))
    func_spawn.setRTCFunctionCondition(pyflamegpu.codegen.translate(can_enter))
    func_spawn.setInitialState("out")
    func_spawn.setEndState("in")

    func_choose_next_poi = agent.newRTCFunction(
        "calculate_next_poi", pyflamegpu.codegen.translate(calculate_next_poi)
    )
    func_choose_next_poi.setRTCFunctionCondition(pyflamegpu.codegen.translate(will_choose_next_poi))
    func_choose_next_poi.setMessageInput("poi_status")
    func_choose_next_poi.setInitialState("in")
    func_choose_next_poi.setEndState("in")

    func_output_location = agent.newRTCFunction("output_group_location", pyflamegpu.codegen.translate(output_group_location))
    func_output_location.setInitialState("in")
    func_output_location.setEndState("in")
    func_output_location.setMessageOutput("group_location")


    func_update_group = agent.newRTCFunction("update_group_state", pyflamegpu.codegen.translate(update_group_state))
    func_update_group.setMessageInput("group_member_location")
    func_update_group.setMessageOutput("group_info")
    func_update_group.setInitialState("in")
    func_update_group.setEndState("in")

    func_exit_venue = agent.newRTCFunction(
        "exit_venue", pyflamegpu.codegen.translate(exit_venue)
    )
    func_exit_venue.setRTCFunctionCondition(
        pyflamegpu.codegen.translate(has_exited_venue)
    )
    func_exit_venue.setInitialState("in")
    func_exit_venue.setEndState("exited")

    func_signal_poi_departure = agent.newRTCFunction("signal_poi_departure", pyflamegpu.codegen.translate(signal_poi_departure))
    func_signal_poi_departure.setRTCFunctionCondition(pyflamegpu.codegen.translate(is_leaving_poi))
    func_signal_poi_departure.setMessageOutput("poi_departure")
    func_signal_poi_departure.setInitialState("in")
    func_signal_poi_departure.setEndState("in")

    func_signal_poi_arrival = agent.newRTCFunction("signal_poi_arrival", pyflamegpu.codegen.translate(signal_poi_arrival))
    func_signal_poi_arrival.setRTCFunctionCondition(pyflamegpu.codegen.translate(has_arrived_at_poi))
    func_signal_poi_arrival.setMessageOutput("poi_arrival")
    func_signal_poi_arrival.setInitialState("in")
    func_signal_poi_arrival.setEndState("in")

    func_listen_to_poi = agent.newRTCFunction(
        "listen_to_poi", pyflamegpu.codegen.translate(listen_to_poi)
    )
    func_listen_to_poi.setRTCFunctionCondition(pyflamegpu.codegen.translate(waiting_for_poi_response))
    func_listen_to_poi.setMessageInput("poi_status")
    func_listen_to_poi.setInitialState("in")
    func_listen_to_poi.setEndState("in")

    func_sense_nearby_groups = agent.newRTCFunction("sense_nearby_groups", pyflamegpu.codegen.translate(sense_nearby_groups))
    func_sense_nearby_groups.setRTCFunctionCondition(pyflamegpu.codegen.translate(simulated_minute_passed))
    func_sense_nearby_groups.setMessageInput("group_location")
    func_sense_nearby_groups.setInitialState("in")
    func_sense_nearby_groups.setEndState("in")

    func_calculate_pedestrian_density = agent.newRTCFunction("calculate_pedestrian_density", pyflamegpu.codegen.translate(calculate_pedestrian_density))
    func_calculate_pedestrian_density.setMessageInput("walkable_cell_location")
    func_calculate_pedestrian_density.setInitialState("in")
    func_calculate_pedestrian_density.setEndState("in")

def pedestrian_agent_definition(model):
    agent = model.newAgent("pedestrian")
    agent.newState("out")
    agent.newState("in")
    agent.newState("exited")

    agent.newVariableChar("is_inside")
    agent.newVariableChar("exited", 0)
    agent.newVariableInt("layer", 0)
    agent.newVariableInt("entrance_time")

    agent.newVariableChar("is_moving")

    agent.newVariableFloat("x")
    agent.newVariableFloat("y")
    agent.newVariableFloat("z")
    agent.newVariableFloat("vx")
    agent.newVariableFloat("vy")
    agent.newVariableFloat("fx")
    agent.newVariableFloat("fy")

    agent.newVariableInt("target_poi")

    agent.newVariableFloat("desired_speed")
    agent.newVariableInt("group_id")
    agent.newVariableFloat("group_centroid_x")
    agent.newVariableFloat("group_centroid_y")
    agent.newVariableInt("group_size")
    agent.newVariableInt("stuck_steps", 0)
    agent.newVariableChar("disable_cohesion", 0)
    
    # Visualization variables
    agent.newVariableFloat("y_vis")
    agent.newVariableFloat("vy_vis")
    agent.newVariableFloat("keyframe_vis")
    agent.newVariableChar("first_foot_phase")

    # Pedestrian functions
    func_spawn = agent.newRTCFunction("spawn", pyflamegpu.codegen.translate(spawn))
    func_spawn.setRTCFunctionCondition(pyflamegpu.codegen.translate(can_enter))
    func_spawn.setInitialState("out")
    func_spawn.setEndState("in")

    func_get_group_info = agent.newRTCFunction("get_group_info", pyflamegpu.codegen.translate(get_group_info))
    func_get_group_info.setMessageInput("group_info")
    func_get_group_info.setInitialState("in")
    func_get_group_info.setEndState("in")

    func_exit_venue = agent.newRTCFunction(
        "exit_venue", pyflamegpu.codegen.translate(exit_venue)
    )
    func_exit_venue.setRTCFunctionCondition(
        pyflamegpu.codegen.translate(has_exited_venue)
    )
    func_exit_venue.setInitialState("in")
    func_exit_venue.setEndState("exited")

    func_output_loc = agent.newRTCFunction("output_pedestrian_location", pyflamegpu.codegen.translate(output_pedestrian_location))
    func_output_loc.setMessageOutput("location")
    func_output_loc.setInitialState("in")
    func_output_loc.setEndState("in")

    func_compute_environment_forces = agent.newRTCFunction("compute_environment_forces", pyflamegpu.codegen.translate(compute_environment_forces))
    func_compute_environment_forces.setMessageInput("cell_info")
    func_compute_environment_forces.setInitialState("in")
    func_compute_environment_forces.setEndState("in")

    func_compute_forces = agent.newRTCFunction("compute_forces", pyflamegpu.codegen.translate(compute_forces))
    func_compute_forces.setMessageInput("location")
    func_compute_forces.setInitialState("in")
    func_compute_forces.setEndState("in")

    func_integrate = agent.newRTCFunction("integrate", pyflamegpu.codegen.translate(integrate))
    func_integrate.setMessageInput("cell_info")
    func_integrate.setInitialState("in")
    func_integrate.setEndState("in")

    func_notify_group = agent.newRTCFunction("notify_group", pyflamegpu.codegen.translate(notify_group))
    func_notify_group.setMessageOutput("group_member_location")
    func_notify_group.setInitialState("in")
    func_notify_group.setEndState("in")

def poi_agent_definition(model):
    ''' Groups reach POI, and wait according to current visitors and visitation time per visitor'''

    agent = model.newAgent("poi")
    
    agent.newVariableInt("id")
    agent.newVariableInt("capacity", 50)
    agent.newVariableInt("dwell_time", 10) #time spent at POI per visitor, in seconds
    agent.newVariableFloat("popularity", 0.0)
    agent.newVariableFloat("walkable_area", 0.0)
    agent.newVariableChar("expositive", 0)

    #queue of group ids waiting to enter
    agent.newVariableArrayInt("waiting_queue", 2000)
    agent.newVariableArrayInt("waiting_queue_sizes", 2000)
    agent.newVariableArrayInt("waiting_queue_times", 2000)
    agent.newVariableFloat("estimated_waiting_time", 0.0)
    agent.newVariableInt("queue_size", 0)
    agent.newVariableInt("queue_capacity", 2000)
    agent.newVariableInt("queue_head", 0)
    agent.newVariableInt("queue_tail", 0)
    agent.newVariableFloat("total_wait_time", 0.0)
    agent.newVariableInt("completed_waiting_groups", 0)
    agent.newVariableFloat("max_wait_time", 0.0)
    agent.newVariableInt("total_groups_entered", 0)
    agent.newVariableInt("groups_did_not_wait", 0)
    agent.newVariableInt("visitors_did_not_wait", 0)

    agent.newVariableInt("occupancy", 0)
    agent.newVariableInt("total_visitors", 0)

    func_process_departures = agent.newRTCFunction("process_departures", pyflamegpu.codegen.translate(process_departures))
    func_process_departures.setMessageInput("poi_departure")

    func_process_entrances = agent.newRTCFunction(
        "process_entrances", pyflamegpu.codegen.translate(process_entrances)
    )
    func_process_entrances.setMessageInput("poi_arrival")
    func_process_entrances.setMessageOutput("poi_status")

def log_agent_definition(model):
    agent = model.newAgent("log")

    agent.newVariableInt("zone_A_visits")
    agent.newVariableInt("zone_B_visits")
    agent.newVariableInt("zone_C_visits")
    agent.newVariableInt("zone_D_visits")
    agent.newVariableInt("zone_E_visits")
    agent.newVariableInt("zone_F_visits")
    agent.newVariableInt("zone_G_visits")
    agent.newVariableInt("zone_H_visits")

def function_layering(model):
    layer1 = model.newLayer()
    layer1.addAgentFunction("cell", "output_cell_info")
    layer1.addAgentFunction("pedestrian", "spawn")  
    layer1.addAgentFunction("group", "spawn") 

    layer2 = model.newLayer() 
    layer2.addAgentFunction("cell", "output_cell_location")
    layer2.addAgentFunction("pedestrian", "notify_group")

    model.newLayer().addAgentFunction("group", "calculate_next_poi")
    model.newLayer().addAgentFunction("group", "update_group_state")
    model.newLayer().addAgentFunction("group", "exit_venue")
    model.newLayer().addAgentFunction("group", "output_group_location")
    model.newLayer().addAgentFunction("group", "signal_poi_departure")
    model.newLayer().addAgentFunction("group", "signal_poi_arrival")


    layer3 = model.newLayer()
    layer3.addAgentFunction("poi", "process_departures")
    layer3.addAgentFunction("group", "sense_nearby_groups")
    layer3.addAgentFunction("pedestrian", "get_group_info")

    model.newLayer().addAgentFunction("pedestrian", "exit_venue")

    layer4 = model.newLayer()
    layer4.addAgentFunction("poi", "process_entrances")
    layer4.addAgentFunction("group", "calculate_pedestrian_density")
    layer4.addAgentFunction("pedestrian", "output_pedestrian_location")

    layer5 = model.newLayer()
    layer5.addAgentFunction("group", "listen_to_poi")
    layer5.addAgentFunction("pedestrian", "compute_environment_forces")
    
    model.newLayer().addAgentFunction("pedestrian", "compute_forces")
    model.newLayer().addAgentFunction("pedestrian", "integrate")


def index_poi_features(utm_features):
    features_by_id = {}
    for index, feature in enumerate(utm_features):
        properties = feature.get("properties")
        geometry = feature.get("geometry")
        coordinates = geometry.get("coordinates") if isinstance(geometry, dict) else None
        if not isinstance(properties, dict):
            raise ValueError(f"UTM POI feature {index} has invalid properties")
        if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 2:
            raise ValueError(f"UTM POI feature {index} must have two coordinates")
        poi_id = int(properties.get("id", index))
        if poi_id in features_by_id:
            raise ValueError(f"UTM POI data contains duplicate id {poi_id}")

        merged = dict(feature)
        merged_properties = dict(properties)
        merged_properties["id"] = poi_id
        merged["properties"] = merged_properties
        features_by_id[poi_id] = merged

    return list(features_by_id.values())


def load_poi_features():
    poi_utm_file = os.path.join(MODEL_DATA_DIR, "poi_utm.json")
    try:
        with open(poi_utm_file, "r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not load {poi_utm_file}: {exc}") from exc
    features = data.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError(f"{poi_utm_file} must contain POI features")
    return index_poi_features(features)


def build_model(config_file=f"{MODEL_DATA_DIR}/walkable_grid.json"):

    model = pyflamegpu.ModelDescription(MODEL_NAME)

    # ======================
    # Environment
    # ======================
    env = model.Environment()

    cell_size = 1.0
    bounds = [-100.0, -100.0, 100.0, 100.0]
    rows = 1
    cols = 1

    try:
        global CELL_SIZE, MODEL_BOUNDS, BOUNDS, GRID_ROWS, GRID_COLS, OBSTACLE_FIELD
        with open(config_file, 'r') as f:
            print(f"Loading environment configuration from {config_file}")
            data = json.load(f)
            if "grid" in data:
                grid = data["grid"]
                if len(grid) > 0:
                    rows = len(grid)
                    cols = len(grid[0])
                    GRID_ROWS = rows
                    GRID_COLS = cols
                    print(f"Grid size: {cols} cols x {rows} rows")
            if "cell_size" in data:
                print("Cell size:", data["cell_size"])
                cell_size = float(data["cell_size"])
                CELL_SIZE = cell_size
            if "bounds" in data:
                raw_bounds = [float(b) for b in data["bounds"]]
                bounds = [0.0, 0.0, raw_bounds[2] - raw_bounds[0], raw_bounds[3] - raw_bounds[1]]
                MODEL_BOUNDS = bounds
                BOUNDS = raw_bounds
                print("Bounds:", MODEL_BOUNDS)
                print("UTM Bounds:", BOUNDS)
            if "obstacle_vector_field" in data:
                OBSTACLE_FIELD = data["obstacle_vector_field"]
                print("Loaded obstacle vector field with dimensions:", len(OBSTACLE_FIELD), "x", len(OBSTACLE_FIELD[0]))

    except Exception as e:
        print(f"Warning: Could not load {config_file}: {e}")

    global POI_X, POI_Y, POI_FEATURES, ZONE_NAMES
    POI_FEATURES = load_poi_features()
    zone_names = {
        str(feature["properties"]["zone"]).strip()
        for feature in POI_FEATURES[:-1]
        if feature["properties"].get("zone") is not None
        and str(feature["properties"]["zone"]).strip()
    }
    ZONE_NAMES = sorted(zone_names)
    if len(ZONE_NAMES) > 30:
        raise ValueError("The model supports at most 30 distinct POI zones")
    poi_x = [
        float(feature["geometry"]["coordinates"][0]) - BOUNDS[0]
        for feature in POI_FEATURES
    ]
    poi_y = [
        float(feature["geometry"]["coordinates"][1]) - BOUNDS[1]
        for feature in POI_FEATURES
    ]
    POI_X = poi_x
    POI_Y = poi_y

    env.newPropertyFloat("cell_size", cell_size)
    env.newPropertyInt("grid_rows", rows)
    env.newPropertyInt("grid_cols", cols)
    env.newPropertyFloat("min_x", bounds[0])
    env.newPropertyFloat("min_y", bounds[1])
    env.newPropertyArrayFloat("bounds", bounds)
    env.newPropertyArrayFloat("poi_x", poi_x) 
    env.newPropertyArrayFloat("poi_y", poi_y) 

    poi_popularity = []
    poi_not_selectable = []
    poi_expositive = []
    poi_dwell_time = []
    zone_index_by_name = {
        zone_name: zone_index for zone_index, zone_name in enumerate(ZONE_NAMES)
    }
    poi_zone_index = []
    underground_entrance_to = []
    for feature in POI_FEATURES:
        properties = feature["properties"]
        zone = properties.get("zone")
        poi_zone_index.append(
            zone_index_by_name.get(str(zone).strip(), -1)
            if zone is not None and str(zone).strip()
            else -1
        )
        popularity = properties.get("popular")
        poi_popularity.append(float(popularity) if popularity is not None else 0.0)
        not_selectable = properties.get("not_selectable", 0)
        if not_selectable is None:
            not_selectable = 0
        if not_selectable not in (0, 1):
            raise ValueError(
                f"POI {properties.get('id')} not_selectable must be 0 or 1"
            )
        poi_not_selectable.append(int(not_selectable))
        poi_expositive.append(1 if properties.get("expositive", False) else 0)
        dwell_time = properties.get("dwell_time")
        poi_dwell_time.append(int(dwell_time if dwell_time is not None else 5) * 60)
        underground_entrance_value = properties.get("underground_entrance_to")
        underground_entrance_to.append(
            int(underground_entrance_value)
            if underground_entrance_value is not None
            else -1
        )

    with open(f"{MODEL_DATA_DIR}/distance_matrix.json", "r", encoding="UTF-8") as f:
        distance_matrix = json.load(f)
    env.newPropertyArrayFloat(
        "distance_matrix",
        [value for row in distance_matrix for value in row],
    )
    env.newPropertyArrayFloat("poi_popularity", poi_popularity)
    env.newPropertyArrayInt("poi_not_selectable", poi_not_selectable)
    env.newPropertyArrayInt("poi_expositive", poi_expositive)
    env.newPropertyArrayInt("poi_zone_index", poi_zone_index)
    env.newPropertyArrayFloat("poi_dwell_time", poi_dwell_time)
    env.newPropertyArrayInt("underground_entrance_to", underground_entrance_to)
    env.newPropertyInt(
        "expositive_poi_closing_time",
        max(0, int(SIMULATED_TIME - POI_CLOSING_BUFFER_MINUTES * 60)),
    )
    env.newPropertyInt("distance_stride", len(distance_matrix[0]))
    env.newPropertyFloat("max_inter_poi_distance", MAX_INTER_POI_DISTANCE)
    env.newPropertyFloat("max_wait_time", MAX_WAIT_TIME)
    env.newPropertyInt("crowding_range", CROWDING_RANGE)
    env.newPropertyInt("isolation_range", ISOLATION_RANGE)
    env.newPropertyFloat("dwell_max_distance", DWELL_MAX_DISTANCE)
    env.newPropertyChar("visualization", 1 if VISUALIZATION else 0)

    env.newPropertyFloat("weight_popularity", WEIGHT_POPULARITY)
    env.newPropertyFloat("weight_distance", WEIGHT_DISTANCE)
    env.newPropertyFloat("weight_crowding", WEIGHT_CROWDING)
    env.newPropertyFloat("weight_queue", WEIGHT_QUEUE)

    # Underground environment
    global UNDERGROUND_WALKABLE_GRID, UNDERGROUND_POI_FEATURES, UNDERGROUND_FLOW_FIELDS
    underground_grid_file = os.path.join(MODEL_DATA_DIR, "walkable_grid_underground.json")
    underground_poi_file = os.path.join(MODEL_DATA_DIR, "underground_poi_utm.json")
    try:
        with open(underground_grid_file, "r", encoding="utf-8") as stream:
            underground_grid_data = json.load(stream)
        UNDERGROUND_WALKABLE_GRID = underground_grid_data.get("grid", [])
        underground_raw_bounds = [
            float(value) for value in underground_grid_data.get("bounds", [])
        ]
        underground_cell_size = float(
            underground_grid_data.get("cell_size", cell_size)
        )
        if len(UNDERGROUND_WALKABLE_GRID) == 0:
            raise ValueError("Underground walkable grid is empty")
        underground_rows = len(UNDERGROUND_WALKABLE_GRID)
        underground_cols = len(UNDERGROUND_WALKABLE_GRID[0])
        if len(underground_raw_bounds) != 4:
            raise ValueError("Underground walkable grid requires four bounds")
        global UNDERGROUND_GRID_ROWS, UNDERGROUND_GRID_COLS
        UNDERGROUND_GRID_ROWS = underground_rows
        UNDERGROUND_GRID_COLS = underground_cols
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Could not load underground walkable grid {underground_grid_file}: {exc}"
        ) from exc

    try:
        with open(underground_poi_file, "r", encoding="utf-8") as stream:
            underground_poi_data = json.load(stream)
        underground_features = underground_poi_data.get("features", [])
        if not underground_features:
            raise ValueError("Underground POI file is empty")
        underground_features_by_id = {}
        for feature in underground_features:
            properties = feature.get("properties", {})
            coordinates = feature.get("geometry", {}).get("coordinates", [])
            poi_id = int(properties["id"])
            if poi_id in underground_features_by_id:
                raise ValueError(f"Duplicate underground POI id {poi_id}")
            underground_features_by_id[poi_id] = {
                "id": poi_id,
                "x": float(coordinates[0]) - BOUNDS[0],
                "y": float(coordinates[1]) - BOUNDS[1],
                "type": int(properties["type"]),
                "goto": int(properties["goto"]),
            }
        underground_poi_count = len(underground_features_by_id)
        if underground_poi_count == 0:
            raise ValueError("Underground POI file must contain at least one POI")
        underground_poi_x = []
        underground_poi_y = []
        underground_poi_type = []
        underground_poi_goto = []
        for poi_id in range(1, underground_poi_count + 1):
            if poi_id not in underground_features_by_id:
                raise ValueError("Underground POI ids must be consecutive starting at 1")
            poi = underground_features_by_id[poi_id]
            underground_poi_x.append(poi["x"])
            underground_poi_y.append(poi["y"])
            underground_poi_type.append(poi["type"])
            underground_poi_goto.append(poi["goto"])
        UNDERGROUND_POI_FEATURES = [
            underground_features_by_id[poi_id]
            for poi_id in range(1, underground_poi_count + 1)
        ]
        env.newPropertyInt("num_underground_pois", underground_poi_count)
        env.newPropertyArrayFloat("underground_poi_x", underground_poi_x)
        env.newPropertyArrayFloat("underground_poi_y", underground_poi_y)
        env.newPropertyArrayInt("underground_poi_type", underground_poi_type)
        env.newPropertyArrayInt("underground_poi_goto", underground_poi_goto)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Could not load underground POI file {underground_poi_file}: {exc}"
        ) from exc

    underground_flow_dir = os.path.join(MODEL_DATA_DIR, "flow_fields_underground")
    try:
        import glob
        underground_flow_files = glob.glob(
            os.path.join(underground_flow_dir, "*.json")
        )
        underground_flow_files.sort()
        UNDERGROUND_FLOW_FIELDS = [None] * len(underground_flow_files)
        for flow_file in underground_flow_files:
            with open(flow_file, "r", encoding="utf-8") as stream:
                flow_data = json.load(stream)
            flow_index = int(flow_data["poi_id"])
            angles = flow_data["angles"]
            if (
                len(angles) != underground_cols
                or len(angles[0]) != underground_rows
            ):
                raise ValueError(
                    f"Underground flow field dimensions do not match underground grid: {flow_file}"
                )
            UNDERGROUND_FLOW_FIELDS[flow_index] = angles
        if len(UNDERGROUND_FLOW_FIELDS) != len(underground_features_by_id):
            raise ValueError(
                "Underground flow field count must match underground POI count"
            )
        if any(field is None for field in UNDERGROUND_FLOW_FIELDS):
            raise ValueError("Underground flow field indices must be consecutive from 0")
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        raise RuntimeError(
            f"Could not load underground flow fields {underground_flow_dir}: {exc}"
        ) from exc

    # Flow fields macro environment properties
    try:
        import glob
        flow_files = glob.glob(os.path.join(MODEL_DATA_DIR, "flow_fields", "*.json"))
        flow_files.sort()
        num_pois = len(flow_files)    
        env.newPropertyInt("num_pois", num_pois)
        global NUM_POIS
        NUM_POIS = num_pois
        print("Number of POIs:", num_pois)
        
        if num_pois > 0:
            print(f"Loading {num_pois} navigation fields...")
            # Note: We must construct it as env.newMacroPropertyFloat("flow_fields", num_pois, cols, rows)
            # env.newMacroPropertyFloat("flow_fields", num_pois, cols, rows)
            
            global FLOW_FIELDS
            FLOW_FIELDS = [None] * num_pois
            
            for f_path in flow_files:
                with open(f_path, 'r') as f:
                    d = json.load(f)
                    poi_id = int(d.get("poi_id", None))
                    angles = d.get("angles", [])
                    if not angles:
                        continue
                    
                    # The array is already transposed to [x][y] by calculate_flow_fields_comp_smooth.py
                    # So len(angles) refers to cols (x), and len(angles[0]) refers to rows (y).
                    cols_count = len(angles)
                    rows_count = len(angles[0])
                    
                    poi_data = []
                    for x in range(cols_count):
                        col_data = []
                        for y in range(rows_count):
                            val = int(angles[x][y])
                            col_data.append(val)
                        poi_data.append(col_data)
                    
                    FLOW_FIELDS[poi_id] = poi_data
            
            if FLOW_FIELDS:
                print(f"Loaded {len(FLOW_FIELDS)}, with {len(FLOW_FIELDS[0])} cols and {len(FLOW_FIELDS[0][0])} rows")
                    
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Warning: Could not create flow_fields macro property: {e}")

    # Angle to Vector Lookup Tables
    angle_to_vx = []
    angle_to_vy = []
    for i in range(360):
        rad = math.radians(i)
        angle_to_vx.append(float(math.cos(rad)))
        angle_to_vy.append(float(math.sin(rad)))
    env.newPropertyArrayFloat("angle_to_vx", angle_to_vx)
    env.newPropertyArrayFloat("angle_to_vy", angle_to_vy)

    # Claasic SFM parameters
    env.newPropertyFloat("tau", TR)
    env.newPropertyFloat("A", A) #8.0
    env.newPropertyFloat("B", B) #0.8
    env.newPropertyFloat("A_obs", A_OBS) #8.0
    env.newPropertyFloat("B_obs", B_OBS) #0.8
    env.newPropertyFloat("dt", STEP_TIME)
    env.newPropertyFloat("shoulder_width", SHOULDER_WIDTH)
    env.newPropertyFloat("B_group_cohesion", B_GROUP_COHESION)
    env.newPropertyFloat("B_group_repulsion", B_GROUP_REPULSION)
    env.newPropertyFloat("max_speed", MAX_SPEED)

    env.newPropertyFloat("interaction_radius", INTERACTION_RADIUS)

    # ======================
    # _Messaging
    # ======================
    
    
    msg = model.newMessageSpatial2D("cell_info")
    msg.newVariableArrayInt("flow_angle_list", NUM_POIS) #flow field angle for each POI, -1 if obstacle
    msg.newVariableArrayInt("underground_flow_angle_list", 3)
    msg.newVariableInt("layer")
    msg.newVariableInt("nearby_obstacle_angle") # if this value is -1, is not a border
    msg.newVariableInt("is_obstacle") # if this value is 1, is an obstacle
    msg.setRadius(CELL_SIZE)
    msg.setMin(bounds[0], bounds[1])
    msg.setMax(bounds[2], bounds[3])
    msg.setPersistent(True)

    msg = model.newMessageSpatial2D("walkable_cell_location")
    msg.newVariableInt("layer")
    msg.setRadius(CROWDING_RANGE)
    msg.setMin(bounds[0], bounds[1])
    msg.setMax(bounds[2], bounds[3])
    msg.setPersistent(True)
    
    msg = model.newMessageSpatial2D("location")
    msg.setRadius(INTERACTION_RADIUS)
    msg.newVariableInt("group_id")
    msg.newVariableInt("sender_id")
    msg.newVariableInt("layer")
    msg.setMin(bounds[0], bounds[1])
    msg.setMax(bounds[2], bounds[3])

    msg = model.newMessageSpatial2D("group_location")
    msg.setRadius(ISOLATION_RANGE)
    msg.newVariableInt("group_id")
    msg.newVariableInt("size")
    msg.newVariableInt("layer")
    msg.setMin(bounds[0], bounds[1])
    msg.setMax(bounds[2], bounds[3])

    msg = model.newMessageBucket("group_info")
    msg.newVariableInt("target_poi")
    msg.newVariableFloat("x")
    msg.newVariableFloat("y")
    msg.newVariableChar("is_moving")
    msg.newVariableChar("exited")
    msg.newVariableInt("layer")
    msg.newVariableChar("teleport")
    msg.setBounds(0, NUM_PEDESTRIANS)

    msg = model.newMessageBucket("group_member_location")
    msg.newVariableFloat("x")
    msg.newVariableFloat("y")
    msg.newVariableInt("layer")
    msg.setBounds(0, NUM_PEDESTRIANS)

    msg = model.newMessageBucket("poi_arrival")
    msg.newVariableInt("group_id")
    msg.newVariableInt("group_size")
    msg.setBounds(0, NUM_PEDESTRIANS)

    msg = model.newMessageBucket("poi_departure")
    msg.newVariableInt("group_id")
    msg.newVariableInt("group_size")
    msg.setBounds(0, NUM_PEDESTRIANS)

    #POI->GROUP MSG
    msg = model.newMessageBucket("poi_status")
    msg.newVariableArrayInt("enter_list", 2000)
    msg.newVariableInt("enter_list_size")
    msg.newVariableArrayInt("balked_list", 2000)
    msg.newVariableInt("balked_list_size")
    msg.newVariableChar("queue_closed")
    msg.newVariableInt("waiting_pedestrians")
    msg.newVariableFloat("estimated_waiting_time")
    msg.newVariableFloat("pedestrian_density")
    msg.setBounds(0, NUM_POIS)
    msg.setPersistent(True)

    # ======================
    # Agent definitions
    # ======================
    cell_agent_definition(model)
    group_agent_definition(model)
    pedestrian_agent_definition(model)
    poi_agent_definition(model)
    function_layering(model)
    
    return model


# ======================
# Initialize population
# ======================

def init_cell_population(model):
    cell_desc = model.Agent("cell")
    print("Initializing cell population...")

    cells = []
    num_walkable_cells = 0
    num_underground_walkable_cells = 0
    num_obstacle_cells = 0
    num_underground_obstacle_cells = 0

    for i in range(GRID_COLS):
        for j in range(GRID_ROWS):
            flow_field_angle = FLOW_FIELDS[0][i][j]
            if flow_field_angle != -1:
                obstacle_angle = (
                    OBSTACLE_FIELD[GRID_ROWS - 1 - j][i]
                    if OBSTACLE_FIELD
                    else -1
                )
                if obstacle_angle is None:
                    obstacle_angle = -1
                cells.append({
                    "x": (i + 0.5) * model.Environment().getPropertyFloat("cell_size"),
                    "y": (j + 0.5) * model.Environment().getPropertyFloat("cell_size"),
                    "obstacle_angle": obstacle_angle,
                    "is_obstacle": 0,
                    "layer": 0,
                    "flow_fields": FLOW_FIELDS,
                    "x_index": i,
                    "y_index": j,
                })
                num_walkable_cells += 1
            elif any(
                FLOW_FIELDS[0][x][y] != -1
                for x in range(max(0, i - 1), min(GRID_COLS, i + 2))
                for y in range(max(0, j - 1), min(GRID_ROWS, j + 2))
            ):
                cells.append({
                    "x": (i + 0.5) * model.Environment().getPropertyFloat("cell_size"),
                    "y": (j + 0.5) * model.Environment().getPropertyFloat("cell_size"),
                    "obstacle_angle": -1,
                    "is_obstacle": 1,
                    "layer": 0,
                    "flow_fields": FLOW_FIELDS,
                    "x_index": i,
                    "y_index": j,
                })
                num_obstacle_cells += 1
    underground_grid_file = os.path.join(MODEL_DATA_DIR, "walkable_grid_underground.json")
    with open(underground_grid_file, "r", encoding="utf-8") as stream:
        underground_grid_data = json.load(stream)
    underground_grid = underground_grid_data["grid"]
    underground_bounds = underground_grid_data["bounds"]
    underground_cell_size = float(
        underground_grid_data.get("cell_size", model.Environment().getPropertyFloat("cell_size"))
    )
    underground_cols = len(underground_grid[0])
    underground_rows = len(underground_grid)
    for i in range(underground_cols):
        for j in range(underground_rows):
            is_walkable = underground_grid[j][i] == 1
            if not is_walkable and not any(
                0 <= ni < underground_cols
                and 0 <= nj < underground_rows
                and underground_grid[nj][ni] == 1
                for ni in range(i - 1, i + 2)
                for nj in range(j - 1, j + 2)
            ):
                continue
            x = (
                underground_bounds[0]
                - BOUNDS[0]
                + (i + 0.5) * underground_cell_size
            )
            y = (
                underground_bounds[3]
                - BOUNDS[1]
                - (j + 0.5) * underground_cell_size
            )
            cells.append({
                "x": x,
                "y": y,
                "obstacle_angle": -1,
                "is_obstacle": 0 if is_walkable else 1,
                "layer": -1,
                "flow_fields": UNDERGROUND_FLOW_FIELDS,
                "x_index": i,
                "y_index": underground_rows - 1 - j,
            })
            if is_walkable:
                num_underground_walkable_cells += 1
            else:
                num_underground_obstacle_cells += 1
    cell_agents = pyflamegpu.AgentVector(cell_desc, len(cells))
    for idx, cell in enumerate(cells):
        cell_agents[idx].setVariableFloat("x", cell["x"])
        cell_agents[idx].setVariableFloat("y", cell["y"])
        cell_agents[idx].setVariableFloat("y_vis", -cell["y"])
        cell_agents[idx].setVariableInt("nearby_obstacle_angle", int(cell["obstacle_angle"]))
        cell_agents[idx].setVariableInt("is_obstacle", cell["is_obstacle"])
        cell_agents[idx].setVariableInt("layer", cell["layer"])
        if cell["layer"] == 0:
            surface_flow_fields = [
                FLOW_FIELDS[poi_idx][cell["x_index"]][cell["y_index"]]
                for poi_idx in range(NUM_POIS)
            ]
            underground_flow_fields = [-1, -1, -1]
            cell_agents[idx].setVariableArrayInt("flow_angle_list", surface_flow_fields)
        else:
            underground_flow_fields = [
                UNDERGROUND_FLOW_FIELDS[flow_idx][cell["x_index"]][cell["y_index"]]
                for flow_idx in range(3)
            ] if cell["is_obstacle"] == 0 else [-1, -1, -1]
            surface_flow_fields = [-1] * NUM_POIS
            cell_agents[idx].setVariableArrayInt("flow_angle_list", surface_flow_fields)
        cell_agents[idx].setVariableArrayInt(
            "underground_flow_angle_list",
            underground_flow_fields,
        )

    print("Total cells initialized:", len(cells))
    print(f"Surface: Initialized {num_walkable_cells} walkable cells and {num_obstacle_cells} obstacles.")
    print(f"Underground: Initialized {num_underground_walkable_cells} walkable cells and {num_underground_obstacle_cells} obstacles.")
    print("Total cell check: ", num_walkable_cells + num_obstacle_cells + num_underground_walkable_cells + num_underground_obstacle_cells)
    return cell_agents



def init_population(model, n=2000):
    global POIS
    if (
        not math.isfinite(PERCENTAGE_CROWD_AWARE_USERS)
        or PERCENTAGE_CROWD_AWARE_USERS < 0.0
        or PERCENTAGE_CROWD_AWARE_USERS > 1.0
    ):
        raise ValueError("Crowd-aware user percentage must be between 0 and 1")

    pois = []
    if not POI_FEATURES:
        raise RuntimeError("POI features must be loaded before initializing the population")
    for feature in POI_FEATURES:
        properties = feature["properties"]
        coordinates = feature["geometry"]["coordinates"]
        poi_id = int(properties["id"])
        capacity_value = properties.get("capacity")
        capacity = int(capacity_value if capacity_value is not None else 50)
        dwell_time_value = properties.get("dwell_time")
        dwell_time = int(dwell_time_value if dwell_time_value is not None else 5) * 60
        if dwell_time < 0:
            raise ValueError(f"POI {poi_id} dwell_time cannot be negative")
        popularity = properties.get("popular")
        walkable_area_value = properties.get("walkable_area")
        walkable_area = (
            float(walkable_area_value)
            if walkable_area_value is not None
            else 0.0
        )
        if not math.isfinite(walkable_area) or walkable_area < 0.0:
            raise ValueError(f"POI {poi_id} walkable_area must be a finite non-negative number")
        pois.append({
            "id": poi_id,
            "x": float(coordinates[0]),
            "y": float(coordinates[1]),
            "type": properties.get("type", "unknown"),
            "popularity": float(popularity) if popularity is not None else 0.0,
            "walkable_area": walkable_area,
            "expositive": bool(properties.get("expositive", False)),
            "dwell_time": dwell_time,
            "capacity": capacity,
        })
    POIS = pois

    poi_desc = model.Agent("poi")
    poi_agents = pyflamegpu.AgentVector(poi_desc, len(POIS))
    for i, poi in enumerate(POIS):
        poi_agents[i].setVariableInt("id", poi["id"])
        poi_agents[i].setVariableInt("dwell_time", poi["dwell_time"])
        poi_agents[i].setVariableFloat("popularity", poi["popularity"])
        poi_agents[i].setVariableFloat("walkable_area", poi["walkable_area"])
        poi_agents[i].setVariableChar("expositive", 1 if poi["expositive"] else 0)
        poi_agents[i].setVariableInt("capacity", poi["capacity"])
        poi_agents[i].setVariableInt("queue_capacity", 2000)
        poi_agents[i].setVariableInt("occupancy", 0)
        poi_agents[i].setVariableInt("total_visitors", 0)

    global DISTANCE_MATRIX
    distance_matrix = []
    try:
        with open(f"{MODEL_DATA_DIR}/distance_matrix.json", "r") as f:
            data = json.load(f)
            distance_matrix = data
            DISTANCE_MATRIX = distance_matrix
  
    except Exception as e:
        print(f"Warning: Could not load {MODEL_DATA_DIR}/distance_matrix.json: {e}")


    try:
        with open(f"{MODEL_DATA_DIR}/entrance_utm.json", "r") as f:
            data = json.load(f)
            coords = data["geometry"]["coordinates"][0]
            xs = [p[0] - BOUNDS[0] for p in coords]
            ys = [p[1] - BOUNDS[1] for p in coords]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            global ENTRANCE
            ENTRANCE = {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y}
            print(f"Entrance bounds: {ENTRANCE}")
    except Exception as e:
        print(f"Warning: Could not load {MODEL_DATA_DIR}/entrance_utm.json for spawn bounds: {e}")

    group_size_dist = GROUP_SIZE_DIST
    group_speed_values = GROUP_SPEED_VALUES

    num_pedestrians = 0
    group_id = 0

    group_size_sequence_list = []
    while num_pedestrians < n:
        group_size = min(
            random.choices(range(1, len(group_size_dist) + 1), weights=group_size_dist, k=1)[0],
            n - num_pedestrians,
        )
        group_size_sequence_list.append(group_size)
        num_pedestrians += group_size

    global NUM_GROUPS
    NUM_GROUPS = len(group_size_sequence_list)
    group_desc = model.Agent("group")
    group_agents = pyflamegpu.AgentVector(group_desc, NUM_GROUPS)

    agent_desc = model.Agent("pedestrian")
    agents = pyflamegpu.AgentVector(agent_desc, num_pedestrians)
    
    num_pedestrians = 0
    group_id = 0

    entrance_schedule = build_entrance_schedule(group_size_sequence_list)

    def clamp(value, min_value, max_value):
        return max(min_value, min(value, max_value))

    def generate_visit_time():
        return clamp(rng.lognormal(4.262679877, 1.284443695), 23, 310)

    for group, group_size in enumerate(group_size_sequence_list):

        group_speed = group_speed_values[min(int(group_size) - 1, len(group_speed_values) - 1)]
        center_x = random.uniform(min_x, max_x)
        center_y = random.uniform(min_y, max_y)
        entrance_time = entrance_schedule[group]
    
        visit_time = min(
            SIMULATED_TIME - entrance_time,
            generate_visit_time() * 60,
        )
        
        sum_x = 0
        sum_y = 0

        for i in range(num_pedestrians, num_pedestrians + group_size):
            x = random.uniform(center_x-0.5, center_x+0.5)
            y = random.uniform(center_y-0.5, center_y+0.5)


            agents[i].setVariableChar("is_inside", 0)
            agents[i].setVariableInt("layer", 0)
            agents[i].setVariableInt("entrance_time", entrance_time)

            agents[i].setVariableFloat("x", x)
            agents[i].setVariableFloat("y", y)
            agents[i].setVariableFloat("z", 0.0)

            agents[i].setVariableFloat("vx", 0.0)
            agents[i].setVariableFloat("vy", 0.0)

            agents[i].setVariableFloat("fx", 0.0)
            agents[i].setVariableFloat("fy", 0.0)

            agents[i].setVariableInt("target_poi", -1)

            agents[i].setVariableFloat("desired_speed", group_speed)

            agents[i].setVariableInt("group_id", group_id)
            agents[i].setVariableFloat("keyframe_vis", 0.5)
            agents[i].setVariableChar("first_foot_phase", 1)
            agents[i].setVariableInt("group_size", group_size)
            agents[i].setVariableInt("stuck_steps", 0)

            sum_x += x
            sum_y += y
        
        group_agents[group].setVariableFloat("x", sum_x / group_size)
        group_agents[group].setVariableFloat("y", sum_y / group_size)   
        group_agents[group].setVariableInt("group_id", group_id)
        group_agents[group].setVariableInt("size", group_size)  
        group_agents[group].setVariableInt("entrance_time", entrance_time)
        group_agents[group].setVariableChar("is_dwelling", 0)  
        group_agents[group].setVariableChar("is_moving", 1)
        group_agents[group].setVariableInt("layer", 0)
        group_agents[group].setVariableFloat("visit_time", visit_time)
        group_agents[group].setVariableInt("type", 0)
        group_agents[group].setVariableInt("target_poi", -1)
        group_agents[group].setVariableChar("is_exiting", 0)
        group_agents[group].setVariableChar(
            "crowd_aware",
            1 if random.random() < PERCENTAGE_CROWD_AWARE_USERS else 0,
        )

        num_pedestrians += group_size
        group_id += 1
        
    return agents, group_agents, poi_agents

def init_visualization_aerial():
    vis = sim.getVisualisation()

    # Camera: top-down
    center_x = (MODEL_BOUNDS[0] + MODEL_BOUNDS[2]) / 2
    center_y = (MODEL_BOUNDS[1] + MODEL_BOUNDS[3]) / 2
    vis.setInitialCameraLocation(center_x, 1000,  -center_y+0.1)
    vis.setInitialCameraTarget(center_x, 0,  -center_y)


    # Load walkable areas (grid == 1)
    try:
        with open(f"{MODEL_DATA_DIR}/walkable_grid.json", "r") as f:
            obs_data = json.load(f)
            grid = obs_data.get("grid", [])
            cell_size = float(obs_data.get("cell_size", 1.0))
            if grid:
                rows = len(grid)
                cols = len(grid[0])
                
                # Light beige: RGB roughly (0.96, 0.87, 0.70)
                sketch = vis.newLineSketch(0.96, 0.87, 0.70)
                half_cs = cell_size / 2.0

                for j in range(rows):
                    for i in range(cols):
                        if grid[j][i] == 1:
                            cx = (i + 0.5) * cell_size
                            cy = -((rows - j - 1 + 0.5) * cell_size)
                            
                            # Draw a small cross for each walkable cell at y=0.0
                            sketch.addVertex(cx - half_cs, 0.0, cy - half_cs)
                            sketch.addVertex(cx + half_cs, 0.0, cy - half_cs)

                            sketch.addVertex(cx + half_cs, 0.0, cy - half_cs)
                            sketch.addVertex(cx + half_cs, 0.0, cy + half_cs)

                            sketch.addVertex(cx + half_cs, 0.0, cy + half_cs)
                            sketch.addVertex(cx - half_cs, 0.0, cy + half_cs)

                            sketch.addVertex(cx - half_cs, 0.0, cy + half_cs)
                            sketch.addVertex(cx - half_cs, 0.0, cy - half_cs)
    except Exception as e:
        print(f"Warning: Could not load {MODEL_DATA_DIR}/walkable_grid.json for visualization: {e}")

    try:
         with open(f"{MODEL_DATA_DIR}/walkable_grid_underground.json", "r") as f:
             obs_data = json.load(f)
             grid = obs_data.get("grid", [])
             cell_size = float(obs_data.get("cell_size", 1.0))
             if grid:
                 rows = len(grid)
                 cols = len(grid[0])
                 
                 # Light beige: RGB roughly (0.96, 0.87, 0.70)
                 sketch = vis.newLineSketch(0.55, 0.27, 0.07)
                 half_cs = cell_size / 2.0
 
                 for j in range(rows):
                     for i in range(cols):
                         if grid[j][i] == 1:
                             cx = (i + 0.5) * cell_size
                             cy = -((rows - j - 1 + 0.5) * cell_size)
                             
                             # Draw a small cross for each walkable cell at y=0.0
                             sketch.addVertex(cx - half_cs, 0.0, cy - half_cs)
                             sketch.addVertex(cx + half_cs, 0.0, cy - half_cs)
 
                             sketch.addVertex(cx + half_cs, 0.0, cy - half_cs)
                             sketch.addVertex(cx + half_cs, 0.0, cy + half_cs)
 
                             sketch.addVertex(cx + half_cs, 0.0, cy + half_cs)
                             sketch.addVertex(cx - half_cs, 0.0, cy + half_cs)
 
                             sketch.addVertex(cx - half_cs, 0.0, cy + half_cs)
                             sketch.addVertex(cx - half_cs, 0.0, cy - half_cs)
    except Exception as e:
        print(f"Warning: Could not load {MODEL_DATA_DIR}/walkable_grid_under.json for visualization: {e}")   

    # Agent rendering
    agent_vis = vis.addAgent("pedestrian")
    agent_vis.setXVariable("x")
    agent_vis.setZVariable("y_vis")
    agent_vis.setYVariable("z")
    agent_vis.setForwardXVariable("vx")
    agent_vis.setForwardZVariable("vy_vis")
    agent_vis.setModelScale(0.6, 1.7, 0.5)
    agent_vis.State("out").setVisible(False)
    agent_vis.State("exited").setVisible(False)

    cmap = pyflamegpu.iDiscreteColor("group_id", pyflamegpu.WHITE)
    for i in range(NUM_GROUPS):
         cmap[i] = pyflamegpu.Color(random.random(), random.random(), random.random())      

    # Bind cmap to the 'boid' agent
    agent_vis.setColor(cmap)

    agent_vis.setKeyFrameModel(pyflamegpu.PEDESTRIAN, "keyframe_vis")


    vis.activate()

def init_visualization():
    vis = sim.getVisualisation()
    vis.setCameraSpeed(0.1, 5.0)
    vis.setInitialCameraLocation(ENTRANCE["max_x"], 40, -ENTRANCE["max_y"])
    vis.setInitialCameraTarget((ENTRANCE["max_x"] - ENTRANCE["min_x"])/2, 0, -(ENTRANCE["min_y"] - ENTRANCE["max_y"])/2)

    # Load paths
    try:
        with open(f"{MODEL_DATA_DIR}/paths_utm.json", "r") as f:
            paths_data = json.load(f)
            for feature in paths_data.get("features", []):
                geometry = feature.get("geometry", {})
                geom_type = geometry.get("type")
                if geom_type == "LineString":
                    coords = geometry.get("coordinates", [])
                    sketch = vis.newPolylineSketch(1.0, 1.0, 1.0)
                    for c in coords:
                        sketch.addVertex(c[0] - BOUNDS[0], 0.0, BOUNDS[1]-c[1])
                elif geom_type == "MultiLineString":
                    for line_coords in geometry.get("coordinates", []):
                        sketch = vis.newPolylineSketch(1.0, 1.0, 1.0)
                        for c in line_coords:
                            sketch.addVertex(c[0] - BOUNDS[0], 0.0, BOUNDS[1]-c[1])
    except Exception as e:
        print(f"Warning: Could not load {MODEL_DATA_DIR}/paths_utm.json: {e}")

    # Load walkable areas (grid == 1)
    try:
        with open(f"{MODEL_DATA_DIR}/walkable_grid.json", "r") as f:
            obs_data = json.load(f)
            grid = obs_data.get("grid", [])
            cell_size = float(obs_data.get("cell_size", 0.5))
            if grid:
                rows = len(grid)
                cols = len(grid[0])
                
                # Light beige: RGB roughly (0.96, 0.87, 0.70)
                sketch = vis.newLineSketch(0, 0, 0)
                #sketch = vis.newLineSketch(0.96, 0.87, 0.70)
                half_cs = cell_size / 2.0

                for j in range(rows):
                    for i in range(cols):
                        if grid[j][i] == 1:
                            cx = (i + 0.5) * cell_size
                            cy = -((rows - j - 1 + 0.5) * cell_size)
                            
                            # Draw a small cross for each walkable cell at y=0.0
                            sketch.addVertex(cx - half_cs, 0.0, cy - half_cs)
                            sketch.addVertex(cx + half_cs, 0.0, cy - half_cs)

                            sketch.addVertex(cx + half_cs, 0.0, cy - half_cs)
                            sketch.addVertex(cx + half_cs, 0.0, cy + half_cs)

                            sketch.addVertex(cx + half_cs, 0.0, cy + half_cs)
                            sketch.addVertex(cx - half_cs, 0.0, cy + half_cs)

                            sketch.addVertex(cx - half_cs, 0.0, cy + half_cs)
                            sketch.addVertex(cx - half_cs, 0.0, cy - half_cs)
    except Exception as e:
        print(f"Warning: Could not load {MODEL_DATA_DIR}/walkable_grid.json for visualization: {e}")

    # Agent rendering
    agent_vis = vis.addAgent("pedestrian")
    agent_vis.setXVariable("x")
    agent_vis.setZVariable("y_vis")
    agent_vis.setYVariable("z")
    agent_vis.setForwardXVariable("vx")
    agent_vis.setForwardZVariable("vy_vis")
    agent_vis.setModelScale(0.6, 1.7, 0.5)
    agent_vis.State("out").setVisible(False)
    agent_vis.State("exited").setVisible(False)

    cell_vis = vis.addAgent("cell")
    cell_vis.setXVariable("x")
    cell_vis.setZVariable("y_vis")
    cell_vis.setYVariable("z")
    cell_vis.setModel(pyflamegpu.CUBE)
    cell_vis.setModelScale(0.5, 0.0001, 0.5)
    
    cell_cmap = pyflamegpu.iDiscreteColor("is_obstacle", pyflamegpu.RED)
    cell_cmap[0] = pyflamegpu.Color(0.96, 0.87, 0.70, 0.9) # Walkable
    cell_cmap[1] = pyflamegpu.Color("#ff0000")
    cell_vis.setColor(cell_cmap)


    cmap = pyflamegpu.iDiscreteColor("group_id", pyflamegpu.WHITE)
    for i in range(NUM_GROUPS):
         cmap[i] = pyflamegpu.Color(random.random(), random.random(), random.random())      

    agent_vis.setColor(cmap)
    '''group_vis.setColor(cmap)'''
    
    agent_vis.setKeyFrameModel(pyflamegpu.PEDESTRIAN, "keyframe_vis")


    vis.activate()


# --------------- Host functions ---------------
def get_waiting_pedestrian_count(poi):
    queue_size = poi.getVariableInt("queue_size")
    queue_head = poi.getVariableInt("queue_head")
    queue_capacity = poi.getVariableInt("queue_capacity")
    waiting_queue_sizes = poi.getVariableArrayInt("waiting_queue_sizes")
    return sum(
        waiting_queue_sizes[(queue_head + offset) % queue_capacity]
        for offset in range(queue_size)
    )

def update_poi_waiting_summary(waiting_data, poi):
    total_groups_entered = poi.getVariableInt("total_groups_entered")
    total_wait_time = poi.getVariableFloat("total_wait_time")
    completed_waiting_groups = poi.getVariableInt("completed_waiting_groups")

    waiting_data["average_wait_time_all_groups"] = (
        total_wait_time / total_groups_entered if total_groups_entered > 0 else 0.0
    )
    waiting_data["max_wait_time_all_groups"] = poi.getVariableFloat("max_wait_time")
    waiting_data["average_wait_time_waiting_groups"] = (
        total_wait_time / completed_waiting_groups
        if completed_waiting_groups > 0
        else 0.0
    )
    waiting_data["groups_that_did_not_wait"] = poi.getVariableInt(
        "groups_did_not_wait"
    )
    waiting_data["visitors_that_did_not_wait"] = poi.getVariableInt(
        "visitors_did_not_wait"
    )


class log_data(pyflamegpu.HostFunction):
    def run(self, FLAMEGPU):
        step = FLAMEGPU.getStepCounter()
        if (step * STEP_TIME) % 60 == 0:
            pedestrian = FLAMEGPU.agent("pedestrian", "in")
            group = FLAMEGPU.agent("group", "in")
            num_groups = group.count()
            num_pedestrians = pedestrian.count()
            num_isolated_groups = group.countChar("isolated", 1)
            num_groups_LOS_A = group.countChar("los_A", 1)
            num_groups_LOS_B = group.countChar("los_B", 1)
            num_groups_LOS_C = group.countChar("los_C", 1)
            num_groups_LOS_D = group.countChar("los_D", 1)
            num_groups_LOS_E = group.countChar("los_E", 1)
            num_groups_LOS_F = group.countChar("los_F", 1)

            num_groups_LOS_C_or_worse = num_groups_LOS_C + num_groups_LOS_D + num_groups_LOS_E + num_groups_LOS_F
            num_groups_LOS_D_or_worse = num_groups_LOS_D + num_groups_LOS_E + num_groups_LOS_F
            num_groups_LOS_E_or_worse = num_groups_LOS_E + num_groups_LOS_F

            group_population = group.getPopulationData()
            pedestrian_counts_by_los = {
                level: sum(
                    group_agent.getVariableInt("size")
                    for group_agent in list(group_population)
                    if group_agent.getVariableChar(f"los_{level}") == "\x01"
                )
                for level in "ABCDEF"
            }

            pedestrian_los_values = {}
            for level, count in pedestrian_counts_by_los.items():
                pedestrian_los_values[f"num_pedestrians_LOS_{level}"] = count
                pedestrian_los_values[f"percentage_pedestrians_LOS_{level}"] = (
                    count / num_pedestrians * 100 if num_pedestrians > 0 else None
                )
            for cutoff, levels in (
                ("C", "CDEF"),
                ("D", "DEF"),
                ("E", "EF"),
            ):
                count = sum(pedestrian_counts_by_los[level] for level in levels)
                pedestrian_los_values[
                    f"num_pedestrians_LOS_{cutoff}_or_worse"
                ] = count
                pedestrian_los_values[
                    f"percentage_pedestrians_LOS_{cutoff}_or_worse"
                ] = count / num_pedestrians * 100 if num_pedestrians > 0 else None

            avg_pedestrian_density = group.meanStandardDeviationFloat("pedestrian_density")[0]
            percentage_isolated = (num_isolated_groups / num_groups * 100) if num_groups > 0 else None
            percentage_groups_LOS_A = (num_groups_LOS_A / num_groups * 100) if num_groups > 0 else None
            percentage_groups_LOS_B = (num_groups_LOS_B / num_groups * 100) if num_groups > 0 else None
            percentage_groups_LOS_C = (num_groups_LOS_C / num_groups * 100) if num_groups > 0 else None
            percentage_groups_LOS_D = (num_groups_LOS_D / num_groups * 100) if num_groups > 0 else None
            percentage_groups_LOS_E = (num_groups_LOS_E / num_groups * 100) if num_groups > 0 else None
            percentage_groups_LOS_F = (num_groups_LOS_F / num_groups * 100) if num_groups > 0 else None

            percentage_groups_LOS_C_or_worse = (num_groups_LOS_C_or_worse / num_groups * 100) if num_groups > 0 else None
            percentage_groups_LOS_D_or_worse = (num_groups_LOS_D_or_worse / num_groups * 100) if num_groups > 0 else None
            percentage_groups_LOS_E_or_worse = (num_groups_LOS_E_or_worse / num_groups * 100) if num_groups > 0 else None

            crowding_values = {
                "num_groups": num_groups,
                "num_pedestrians": num_pedestrians,
                "num_isolated_groups": num_isolated_groups,
                "mean_pedestrian_density": avg_pedestrian_density,
                "num_groups_LOS_A": num_groups_LOS_A,
                "num_groups_LOS_B": num_groups_LOS_B,
                "num_groups_LOS_C": num_groups_LOS_C,
                "num_groups_LOS_D": num_groups_LOS_D,
                "num_groups_LOS_E": num_groups_LOS_E,
                "num_groups_LOS_F": num_groups_LOS_F,
                "num_groups_LOS_C_or_worse": num_groups_LOS_C_or_worse,
                "num_groups_LOS_D_or_worse": num_groups_LOS_D_or_worse,
                "num_groups_LOS_E_or_worse": num_groups_LOS_E_or_worse,
                "percentage_groups_LOS_A": percentage_groups_LOS_A,
                "percentage_groups_LOS_B": percentage_groups_LOS_B,
                "percentage_groups_LOS_C": percentage_groups_LOS_C,
                "percentage_groups_LOS_D": percentage_groups_LOS_D,
                "percentage_groups_LOS_E": percentage_groups_LOS_E,
                "percentage_groups_LOS_F": percentage_groups_LOS_F,
                "percentage_groups_LOS_C_or_worse": percentage_groups_LOS_C_or_worse,
                "percentage_groups_LOS_D_or_worse": percentage_groups_LOS_D_or_worse,
                "percentage_groups_LOS_E_or_worse": percentage_groups_LOS_E_or_worse,
                "percentage_isolated_groups": percentage_isolated,
                **pedestrian_los_values,
            }
            for name, value in crowding_values.items():
                CROWDING_DATA[name].append(value)

            poi_names_by_id = {
                int(feature["properties"]["id"]): str(feature["properties"]["name"])
                for feature in POI_FEATURES
            }
            for poi in FLAMEGPU.agent("poi").getPopulationData():
                if poi.getVariableInt("id") == NUM_POIS - 1:
                    continue
                poi_name = poi_names_by_id[poi.getVariableInt("id")]
                visitation_data = POI_VISITATION_DATA.setdefault(
                    poi_name,
                    {"occupancy": [], "total_visitors": []},
                )
                visitation_data["occupancy"].append(
                    poi.getVariableInt("occupancy")
                )
                visitation_data["total_visitors"].append(
                    poi.getVariableInt("total_visitors")
                )

                if poi.getVariableInt("capacity") > 0:
                    waiting_data = POI_WAITING_DATA.setdefault(
                        poi_name,
                        {
                            "waiting_pedestrians": [],
                            "waiting_groups": [],
                            "estimated_wait_time": [],
                            "average_wait_time_all_groups": 0.0,
                            "max_wait_time_all_groups": 0.0,
                            "average_wait_time_waiting_groups": 0.0,
                            "groups_that_did_not_wait": 0,
                            "visitors_that_did_not_wait": 0,
                        },
                    )
                    waiting_data["waiting_pedestrians"].append(
                        get_waiting_pedestrian_count(poi)
                    )
                    waiting_data["waiting_groups"].append(
                        poi.getVariableInt("queue_size")
                    )
                    waiting_data["estimated_wait_time"].append(
                        poi.getVariableFloat("estimated_waiting_time")
                    )
                    update_poi_waiting_summary(waiting_data, poi)
            if TEST_MODE:
                print(f"Step {step}: {num_groups} groups of {num_pedestrians} persons")


class group_data_summary(pyflamegpu.HostFunction):
    def run(self, FLAMEGPU):
        groups = list(FLAMEGPU.agent("group", "in").getPopulationData())
        groups.extend(
            FLAMEGPU.agent("group", "exited").getPopulationData()
        )
        poi_balking = {
            str(feature["properties"]["name"]): {
                "groups": 0,
                "pedestrians": 0,
            }
            for feature in POI_FEATURES[:-1]
        }
        unique_balked_groups = 0
        unique_balked_pedestrians = 0
        for group in groups:
            group_size = group.getVariableInt("size")
            balked_pois = group.getVariableArrayInt("balked_pois")
            balked_at_any_poi = False
            for poi_index, feature in enumerate(POI_FEATURES[:-1]):
                if balked_pois[poi_index]:
                    poi_name = str(feature["properties"]["name"])
                    poi_balking[poi_name]["groups"] += 1
                    poi_balking[poi_name]["pedestrians"] += group_size
                    balked_at_any_poi = True
            if balked_at_any_poi:
                unique_balked_groups += 1
                unique_balked_pedestrians += group_size
        POI_BALKING_DATA.clear()
        POI_BALKING_DATA.update({
            "total": {
                "groups": sum(
                    poi_data["groups"] for poi_data in poi_balking.values()
                ),
                "pedestrians": sum(
                    poi_data["pedestrians"] for poi_data in poi_balking.values()
                ),
                "unique_groups": unique_balked_groups,
                "unique_pedestrians": unique_balked_pedestrians,
            },
            "per_poi": poi_balking,
        })

        zone_visitation = {zone_name: 0 for zone_name in ZONE_NAMES}
        for group in groups:
            group_size = group.getVariableInt("size")
            visited_zones = group.getVariableArrayInt("visited_zones")
            for zone_index, zone_name in enumerate(ZONE_NAMES):
                if visited_zones[zone_index]:
                    zone_visitation[zone_name] += group_size
        ZONE_TOTAL_VISITATION.clear()
        ZONE_TOTAL_VISITATION.update(zone_visitation)

        total_venue_visitors = sum(
            group.getVariableInt("size") for group in groups
        )
        zone_percentages = {
            zone_name: (
                visitors / total_venue_visitors * 100.0
                if total_venue_visitors > 0
                else 0.0
            )
            for zone_name, visitors in zone_visitation.items()
        }
        ZONE_VISIT_PERCENTAGES.clear()
        ZONE_VISIT_PERCENTAGES.update({
            "total_venue_visitors": total_venue_visitors,
            "zone_percentages": zone_percentages,
        })

        visited_poi_counts = [
            group.getVariableInt("num_visited_pois") for group in groups
        ]
        if not visited_poi_counts:
            return

        GROUP_DATA["average_visited_pois"] = float(np.mean(visited_poi_counts))
        GROUP_DATA["std_visited_pois"] = float(np.std(visited_poi_counts))
        GROUP_DATA["min_visited_pois"] = min(visited_poi_counts)
        GROUP_DATA["max_visited_pois"] = max(visited_poi_counts)
        GROUP_DATA["median_visited_pois"] = float(np.median(visited_poi_counts))

        visit_times_minutes = [
            group.getVariableFloat("visit_time") / 60.0 for group in groups
        ]
        GROUP_DATA["average_visit_time_minutes"] = float(
            np.mean(visit_times_minutes)
        )
        GROUP_DATA["median_visit_time_minutes"] = float(
            np.median(visit_times_minutes)
        )
        GROUP_DATA["max_visit_time_minutes"] = max(visit_times_minutes)
        GROUP_DATA["min_visit_time_minutes"] = min(visit_times_minutes)


def save_results(poi_population, elapsed_time):
    poi_names_by_id = {
        int(feature["properties"]["id"]): str(feature["properties"]["name"])
        for feature in POI_FEATURES
    }
    poi_total_visitation = {}
    for poi in poi_population:
        poi_id = poi.getVariableInt("id")
        if poi_id == NUM_POIS - 1:
            continue
        poi_name = poi_names_by_id[poi_id]
        poi_total_visitation[poi_name] = poi.getVariableInt("total_visitors")
        POI_VISITATION_DATA.setdefault(
            poi_name,
            {"occupancy": [], "total_visitors": []},
        )
        if poi.getVariableInt("capacity") > 0:
            waiting_data = POI_WAITING_DATA.setdefault(
                poi_name,
                {
                    "waiting_pedestrians": [],
                    "waiting_groups": [],
                    "estimated_wait_time": [],
                    "average_wait_time_all_groups": 0.0,
                    "max_wait_time_all_groups": 0.0,
                    "average_wait_time_waiting_groups": 0.0,
                    "groups_that_did_not_wait": 0,
                    "visitors_that_did_not_wait": 0,
                },
            )
            update_poi_waiting_summary(waiting_data, poi)

    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    run_directory = os.path.join(
        RESULTS_DIR,
        f"{MODEL_NAME}_{timestamp}_{random.randint(0, 9999999)}",
    )
    os.makedirs(run_directory, exist_ok=False)

    results = {
        "crowding": CROWDING_DATA,
        "group_data": GROUP_DATA,
        "poi_visitation": POI_VISITATION_DATA,
        "poi_waiting": POI_WAITING_DATA,
        "poi_balking": POI_BALKING_DATA,
        "poi_total_visitation": poi_total_visitation,
        "zone_total_visitation": ZONE_TOTAL_VISITATION,
        "zone_visit_percentages": ZONE_VISIT_PERCENTAGES,
    }
    for name, data in results.items():
        with open(
            os.path.join(run_directory, f"{name}.json"),
            "w",
            encoding="utf-8",
        ) as stream:
            json.dump(data, stream, indent=4)
    with open(os.path.join(run_directory, "elapsed_time.txt"),"w",encoding="utf-8") as stream:
        stream.write(f"{elapsed_time:.2f}")
    print(f"Results saved to {run_directory}")


# ======================
# Run simulation
# ======================
if __name__ == "__main__":

    config_file = f"{MODEL_DATA_DIR}/walkable_grid.json"

    model = build_model(config_file)
    model.addStepFunction(log_data())
    model.addExitFunction(group_data_summary())

    sim = pyflamegpu.CUDASimulation(model)

    sim.SimulationConfig().steps = NUM_STEPS
    sim.SimulationConfig().seatbelts = True

    if SET_SEED:
        sim.SimulationConfig().random_seed = RANDOM_SEED
        random.seed(RANDOM_SEED)


    if not sim.SimulationConfig().input_file:
        ped_pop, group_pop, poi_pop = init_population(model, n=NUM_PEDESTRIANS)
        sim.setPopulationData(ped_pop, "out")
        sim.setPopulationData(group_pop, "out")
        sim.setPopulationData(poi_pop)
        cell_pop = init_cell_population(model)
        sim.setPopulationData(cell_pop, "private")

    FLOW_FIELDS = None
    OBSTACLE_FIELD = None

    if VISUALIZATION:
        init_visualization()
    
    starttime = time.perf_counter()
    print(f"Simulation started")
    sim.simulate()
    endtime = time.perf_counter()
    elapsed_time = endtime - starttime
    print(f"Simulation completed in {elapsed_time:.2f} seconds")
    print("Storing simulation data...")
    poi_population = pyflamegpu.AgentVector(model.Agent("poi"), len(POIS))
    sim.getPopulationData(poi_population)
    save_results(poi_population, elapsed_time)
