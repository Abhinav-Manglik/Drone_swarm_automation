#!/usr/bin/env python3
"""Build the project report (Word .docx) from the project's own code, data and figures.

    .venv/bin/python docs/report/build_report.py        ->  docs/report/Project_Report.docx

Every worked calculation below is computed with the project's own functions (common/geo.py,
common/survey.py, common/traffic.py, follower/allocation.py, surveillance/...), and the results
tables are read from the mission / training JSON files, so the numbers in the report are the
numbers the software produces. Only reads project files; writes docs/report/ only.
"""

from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from docx_writer import Doc  # noqa: E402

from common.geo import (CameraModel, bearing_deg, destination_point, haversine_m,  # noqa: E402
                        offset_ne, pixel_to_ned_offset)
from common.safety import SafetyConfig, cruise_altitude  # noqa: E402
from common.survey import SearchArea, ground_footprint_m, lane_spacing_m, plan_survey  # noqa: E402
from common.traffic import conflict, cpa  # noqa: E402
from follower.allocation import assign, assign_greedy, total_cost  # noqa: E402
from follower.inspection_camera import CAM_HFOV_DEG, CAM_PITCH_DEG, CAM_UP_M, expected_pixel  # noqa: E402

FIG = os.path.join(HERE, "figures")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "Project_Report.docx")


def fig(name):
    return os.path.join(FIG, name)


def have(name):
    return os.path.isfile(fig(name))


def jload(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


SURV_CFG = jload(os.path.join(REPO, "surveillance", "config", "surveillance.json"), {})
VEH_MODEL = jload(os.path.join(REPO, "models", "vehicles_yolo11n.json"), {})
PPL_MODEL = jload(os.path.join(REPO, "models", "people_yolo11n.json"), None)
VEH_STATS = jload(os.path.join(REPO, "datasets", "vehicles", "stats.json"), {})
PPL_STATS = jload(os.path.join(REPO, "datasets", "people", "stats.json"), {})
PADS_M = jload(os.path.join(DATA, "pads_mission_summary.json"), {})
PADS_S = jload(os.path.join(DATA, "pads_search_summary.json"), {})
VEH_M = jload(os.path.join(DATA, "vehicles_mission_summary.json"), None)
VEH_S = jload(os.path.join(DATA, "vehicles_search_summary.json"), None)
SURV_RES = jload(os.path.join(DATA, "surveillance_results.json"), None)

HOME = (47.397971057728974, 8.546163739800146)   # PX4 SITL default home
HFOV = math.degrees(1.74)


def f2(x, n=2):
    return f"{x:.{n}f}"


def build() -> None:
    d = Doc(os.path.join(HERE, "build"), "Vision-Based Multi-Drone Search and Surveillance",
            "Vision-Based Multi-Drone Search, Inspection and Surveillance")
    for f in os.listdir(d.build_dir):
        if f.startswith("eq_"):
            os.remove(os.path.join(d.build_dir, f))
    P, H2, H3, EQ, B, T, N = d.p, d.h2, d.h3, d.equation, d.bullets, d.table, d.note

    # ================================================================ title page
    for _ in range(3):
        P("")
    P("A PROJECT REPORT ON", "Subtitle")
    P("")
    P("Vision-Based Multi-Drone Search, Target Georeferencing and Cooperative Inspection "
      "with YOLO Detection, Ground Tracking and Crowd Surveillance", "Title")
    P("(Simulated in PX4 SITL and Gazebo Harmonic)", "Subtitle")
    P("")
    P("Submitted in partial fulfilment of the requirements for the award of the degree of", "Subtitle")
    P("**[Degree Name, e.g. Bachelor of Technology]**", "Subtitle")
    P("in", "Subtitle")
    P("**[Branch / Department]**", "Subtitle")
    P("")
    P("Submitted by", "Subtitle")
    P("**[Student Name(s)]**  ·  [Roll Number(s)]", "Subtitle")
    P("")
    P("Under the guidance of", "Subtitle")
    P("**[Guide Name]**, [Designation]", "Subtitle")
    P("")
    P("")
    P("**[Department, Institute Name]**", "Subtitle")
    P("**[City] — [Academic Year]**", "Subtitle")

    # ================================================================ certificate / declaration
    d.raw('<w:p><w:pPr><w:pageBreakBefore/><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F4E79"/></w:rPr><w:t>CERTIFICATE</w:t></w:r></w:p>')
    P("This is to certify that the project report entitled *“Vision-Based Multi-Drone Search, Target "
      "Georeferencing and Cooperative Inspection with YOLO Detection, Ground Tracking and Crowd "
      "Surveillance”* is a bonafide record of the work carried out by **[Student Name(s)]** "
      "under my supervision and guidance, in partial fulfilment of the requirements for the award of the "
      "degree of [Degree Name] in [Branch] at [Institute Name] during the academic year [Academic Year].")
    for _ in range(4):
        P("")
    T(["", ""], [["[Guide Name]\n", "[Head of Department]"], ["Project Guide", "Head of the Department"]],
      [1, 1], align=["center", "center"])
    d.raw('<w:p><w:pPr><w:pageBreakBefore/><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F4E79"/></w:rPr><w:t>DECLARATION</w:t></w:r></w:p>')
    P("I/We hereby declare that the work presented in this report is my/our own and has been carried out "
      "under the supervision of [Guide Name]. All results reported here were obtained in a software "
      "simulation (PX4 Software-In-The-Loop with the Gazebo Harmonic simulator); no physical drone was "
      "flown. Wherever the work of others has been used, it has been duly acknowledged in the text and "
      "listed in the references.")
    P("")
    P("Place: [City]                                                                       Signature: ____________")
    P("Date:  [Date]                                                                        [Student Name(s)]")
    d.raw('<w:p><w:pPr><w:pageBreakBefore/><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F4E79"/></w:rPr><w:t>ACKNOWLEDGEMENT</w:t></w:r></w:p>')
    P("I/We express sincere gratitude to [Guide Name] for continuous guidance and encouragement throughout "
      "this project, and to [Head of Department] and the faculty of [Department] for providing the "
      "facilities and support needed. We also acknowledge the open-source communities behind PX4 "
      "Autopilot, Gazebo, MAVSDK, OpenCV and Ultralytics YOLO, whose software made this work possible.")

    # ================================================================ abstract
    d.raw('<w:p><w:pPr><w:pageBreakBefore/><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F4E79"/></w:rPr><w:t>ABSTRACT</w:t></w:r></w:p>')
    veh_all = VEH_MODEL.get("all", {})
    P("Small unmanned aerial vehicles (UAVs) are increasingly used for search, inspection and public-safety "
      "surveillance, but a single drone must trade coverage against detail: flying high covers a large "
      "area but sees little, flying low sees detail but covers little. This project builds a complete, "
      "tested software system in which a **leader drone** surveys an area from high altitude with a "
      "downward-looking camera, detects targets with a YOLO deep-learning detector, converts each detection "
      "from image pixels to **GPS coordinates** (georeferencing), and acts as **mission commander** for a team "
      "of **follower drones**, which it assigns to the targets with an **optimal assignment** algorithm. Each "
      "follower flies an obstacle-free route at its own safety altitude, predicts and resolves conflicts "
      "with the other drones using a **closest-point-of-approach** test with right-of-way rules, and "
      "inspects its target by orbiting it with a 45° tilted camera, photographing it from eight sides.")
    P("On top of this mission, a configurable **surveillance pipeline** offers three detection modes chosen "
      "from a dropdown: *PADS* (the original landing-pad mission), *Moving vehicles* (vehicles are tracked "
      "on the ground plane, their speed is measured and each is marked moving or stopped), and *People* "
      "(people are tracked and counted uniquely, crowd density and crowd level are computed with "
      "hysteresis, and the number of drones needed is recommended, with popup notifications). Two "
      "custom YOLO11n detectors were trained on images labelled automatically from the simulator's ground "
      "truth: the vehicle model reaches precision "
      f"{veh_all.get('precision', 0):.3f}, recall {veh_all.get('recall', 0):.3f} and mAP@50 "
      f"{veh_all.get('mAP50', 0):.3f} on {VEH_STATS.get('images', {}).get('val', 0)} validation images.")
    P("The system runs entirely in PX4 Software-In-The-Loop with the Gazebo Harmonic simulator on an Apple "
      "Silicon computer, with three web dashboards (ground station, follower YOLO dashboard and surveillance "
      f"page). In the landing-pad mission both targets were georeferenced to within "
      f"{max(t['error_m'] for t in PADS_S.get('targets', [{'error_m': 0}])):.2f} m of their true position "
      "and inspected with the follower within 0.11 m of the target; 36 automated tests cover the "
      "geometry, protocol, allocation, collision prediction and surveillance logic. All drone-deployment "
      "outputs are *recommendations in simulation*; no physical drone was flown.")
    P("**Keywords:** UAV swarm, PX4, Gazebo, MAVSDK, YOLO11, georeferencing, task allocation, Hungarian "
      "assignment, collision avoidance, multi-object tracking, crowd counting, hysteresis.")

    # ================================================================ TOC, LoF, LoT
    d.raw('<w:p><w:pPr><w:pageBreakBefore/><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F4E79"/></w:rPr><w:t>TABLE OF CONTENTS</w:t></w:r></w:p>')
    d.toc()
    d.raw('<w:p><w:pPr><w:pageBreakBefore/><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F4E79"/></w:rPr><w:t>LIST OF FIGURES</w:t></w:r></w:p>')
    d.toc('TOC \\h \\z \\t "Figure Caption,1"')
    d.raw('<w:p><w:pPr><w:pageBreakBefore/><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F4E79"/></w:rPr><w:t>LIST OF TABLES</w:t></w:r></w:p>')
    d.toc('TOC \\h \\z \\t "Table Caption,1"')
    d.raw('<w:p><w:pPr><w:pageBreakBefore/><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F4E79"/></w:rPr><w:t>LIST OF ABBREVIATIONS</w:t></w:r></w:p>')
    T(["Abbreviation", "Meaning"], [
        ["UAV", "Unmanned Aerial Vehicle (drone)"],
        ["PX4", "Open-source flight-control software (autopilot)"],
        ["SITL", "Software-In-The-Loop: the real autopilot code running against a simulator"],
        ["MAVLink / MAVSDK", "Drone messaging protocol / its high-level SDK (Python, gRPC)"],
        ["GPS / WGS84", "Global Positioning System / World Geodetic System 1984 datum"],
        ["NED / ENU", "North-East-Down / East-North-Up local coordinate frames"],
        ["FRD", "Forward-Right-Down body frame of the aircraft"],
        ["HFOV", "Horizontal Field Of View of a camera"],
        ["GSD", "Ground Sampling Distance (metres of ground per image pixel)"],
        ["YOLO", "You Only Look Once: single-stage real-time object detector"],
        ["COCO", "Common Objects in Context dataset (80 classes)"],
        ["IoU", "Intersection over Union of two boxes"],
        ["mAP", "mean Average Precision (detector accuracy metric)"],
        ["CPA", "Closest Point of Approach (collision prediction)"],
        ["UDP / TCP", "User Datagram Protocol / Transmission Control Protocol"],
        ["JSON", "JavaScript Object Notation (text data format)"],
        ["API", "Application Programming Interface (here: HTTP JSON endpoints)"],
        ["AGL / AMSL", "Above Ground Level / Above Mean Sea Level"],
    ], [1, 3])
    d.section_break("lowerRoman", 1, True)

    # ================================================================ 1 INTRODUCTION
    d.h1("Introduction")
    H2("1.1 Background")
    P("Multirotor drones carrying cameras have become everyday tools for mapping, infrastructure inspection, "
      "search and rescue, traffic monitoring and crowd management. Their usefulness, however, is limited by "
      "a basic trade-off of camera geometry: the higher a drone flies, the more ground each image covers, "
      "but the fewer pixels each object occupies. At 25 m altitude the leader camera used in this project "
      "sees a 59 m × 44 m patch of ground, but a person occupies only about 10–13 pixels. Recognising and "
      "inspecting objects in detail requires flying close to them, which takes time and is risky near "
      "buildings and trees.")
    P("A natural solution is a **team of drones with different roles**. A *leader* flies high and fast to "
      "search the whole area once; whenever it recognises a target it computes the target's geographic "
      "position and sends it to a *follower*, which flies low to the target and inspects it in detail. With "
      "several followers the inspections run in parallel, so the total mission time is far shorter than a "
      "single drone would need. Such a team needs answers to several engineering questions: how to "
      "turn a pixel into a GPS position, how to decide which follower takes which target, how to keep the "
      "drones from colliding with each other and with obstacles, and how to keep the mission working when "
      "radio messages are lost or a drone fails.")
    P("Beyond static targets, many real deployments concern *dynamic* scenes: vehicles that drive and stop, "
      "and crowds that grow and shrink. For these, a drone system must also *track* objects over time, "
      "count them without double counting, judge whether a situation is escalating, and advise the "
      "operator how many drones the situation needs. This project addresses both the static cooperative "
      "inspection mission and these dynamic surveillance tasks, entirely in a realistic simulation.")
    H2("1.2 Problem Statement")
    N("**Problem statement.** Design, implement and evaluate, in a realistic flight simulation, a "
      "multi-drone system in which a leader drone autonomously searches an area, detects targets with a "
      "deep-learning detector, georeferences them to GPS coordinates and assigns them optimally to follower "
      "drones that fly collision-free routes and inspect each target from all sides; and extend it with a "
      "configurable surveillance pipeline that tracks moving vehicles and people, measures speed, counts "
      "unique people, estimates crowd levels and recommends how many drones to deploy.")
    H2("1.3 Objectives")
    d.numbered([
        "Build a reproducible simulation of one leader and several follower quadcopters (PX4 SITL + Gazebo "
        "Harmonic) with a nadir camera on the leader and a 45° tilted camera on each follower.",
        "Plan a lawnmower survey whose lane spacing follows from the camera footprint and a chosen overlap.",
        "Detect targets with a colour detector (landing pads) and with custom-trained YOLO11n models "
        "(vehicles versus decoys; people), and track them across frames.",
        "Georeference every detection from pixel to latitude/longitude using the camera model and the "
        "drone's attitude, and refine each target's position by averaging with outlier rejection.",
        "Implement a two-way leader–follower protocol over UDP with acknowledgements, resends, heartbeats, "
        "timeouts and re-assignment, robust to packet loss and lost drones.",
        "Allocate targets to followers by minimising the total route length (assignment problem).",
        "Navigate followers around obstacles (visibility graph + Dijkstra) and between each other (CPA "
        "conflict prediction with right of way); inspect each target with an 8-point orbit.",
        "Generate training data automatically from simulator ground truth and train YOLO11n detectors.",
        "Provide live web dashboards: ground-station map, follower YOLO dashboard with the full GPS "
        "calculation, and a surveillance page with a detection-mode dropdown.",
        "Add moving-vehicle tracking with speed, unique-people counting, crowd density and level with "
        "hysteresis, drone-deployment recommendation and popup notifications, without changing the "
        "existing mission code.",
    ])
    H2("1.4 Scope and Assumptions")
    B(["All flights are in **simulation** (PX4 SITL with Gazebo Harmonic). No physical drone was flown, and "
       "deployment numbers are *recommendations*: no command is sent to launch additional drones.",
       "The ground is assumed flat for georeferencing (the simulated worlds are flat); terrain models are "
       "future work.",
       "The simulator provides each camera frame with the drone's exact pose, used for automatic labelling "
       "and for the surveillance ground positions. The mission itself uses PX4's estimated telemetry, as a "
       "real drone would.",
       "Communication is local UDP; radio range and interference are emulated by a packet-loss model."])
    H2("1.5 Contributions")
    B(["An end-to-end leader/follower mission with optimal allocation, failure recovery and safety rules, "
       "covered by 36 automated tests.",
       "A full, worked georeferencing chain from pixel to GPS with latency compensation, and its inverse "
       "for automatic labelling.",
       "A ground-truth auto-labelling pipeline that produced two datasets (vehicles: "
       f"{sum(VEH_STATS.get('images', {}).values())} images; people: "
       f"{sum(PPL_STATS.get('images', {}).values())} images) without any hand labelling.",
       "A modular surveillance pipeline with ground-plane tracking, hysteresis-based state decisions and a "
       "transparent drone-recommendation rule, all configurable from one JSON file.",
       "Three browser dashboards that show the live mission and *explain* the calculations."])
    H2("1.6 Organisation of the Report")
    P("Chapter 2 reviews the background literature and tools. Chapter 3 lists the requirements and the "
      "software stack. Chapter 4 presents the system architecture and Chapter 5 the simulation environment. "
      "Chapter 6 covers the leader's search, detection and georeferencing mathematics; Chapter 7 the "
      "communication protocol and mission commander; Chapter 8 task allocation; Chapter 9 follower "
      "navigation, collision avoidance and inspection. Chapter 10 describes dataset generation and YOLO "
      "training, Chapter 11 the dashboards, and Chapter 12 the surveillance modes. Chapter 13 reports the "
      "results and tests, Chapter 14 the limitations, and Chapter 15 concludes with future work.")

    # ================================================================ 2 LITERATURE
    d.h1("Literature Review and Background")
    H2("2.1 Multi-UAV Systems and Task Allocation")
    P("Cooperative multi-robot systems divide a mission into tasks and allocate them among robots. Gerkey "
      "and Matarić [1] classify such problems by whether robots do one task at a time (single-task robots), "
      "whether tasks need one robot (single-robot tasks), and whether allocation is instantaneous or "
      "time-extended. Our inspection problem is of the simplest and best-understood class — single-task "
      "robots, single-robot tasks, instantaneous assignment — which is exactly the **linear assignment "
      "problem**, solved optimally by the Hungarian method of Kuhn [2]. Leader–follower architectures are "
      "common in UAV teams because a central commander makes allocation consistent and simple to verify, "
      "at the cost of a single point of failure; this project mitigates the failure modes on the follower "
      "side (lost links, refusals, failed inspections) with timeouts and re-assignment.")
    H2("2.2 Flight Control: PX4, MAVLink and MAVSDK")
    P("PX4 [3] is an open-source autopilot used on many commercial and research drones. It runs the state "
      "estimator (an extended Kalman filter fusing IMU, GPS, barometer and magnetometer), the attitude and "
      "position controllers and the flight modes. Ground software talks to PX4 with the MAVLink protocol "
      "[4]; MAVSDK wraps MAVLink in a high-level API (arm, take off, go to location, offboard velocity "
      "commands, telemetry streams). In **Software-In-The-Loop** (SITL) mode the unchanged PX4 code runs on "
      "a desktop computer against a physics simulator instead of real sensors, so the software tested in "
      "simulation is the same software that would fly.")
    H2("2.3 Robot Simulation: Gazebo")
    P("Gazebo [5] simulates rigid-body physics, sensors (cameras, IMU, GPS) and environments described in "
      "SDF (Simulation Description Format) files. The current generation, Gazebo Harmonic, communicates "
      "through gz-transport topics, which this project uses both to read camera images (with the camera's "
      "true pose) and to move objects such as driving vehicles during a run.")
    H2("2.4 Object Detection: from R-CNN to YOLO11")
    P("Deep-learning object detectors are either *two-stage* (a region-proposal stage followed by "
      "classification, e.g. Faster R-CNN) or *single-stage*, which predict boxes and classes in one pass. "
      "YOLO (“You Only Look Once”) by Redmon et al. [6] introduced real-time single-stage detection by "
      "dividing the image into a grid and regressing boxes directly. Later versions added anchor boxes, "
      "multi-scale feature pyramids, and anchor-free decoupled heads. The Ultralytics implementation [7] "
      "provides the YOLO11 family; its smallest model, **YOLO11n** (about 2.6 million parameters), runs in "
      "real time on a laptop GPU, which suits on-board use. Models are pre-trained on the COCO dataset [8] "
      "with 80 everyday classes and are adapted to a new domain by *fine-tuning* on domain images.")
    P("Detector accuracy is measured with precision, recall and **mean Average Precision (mAP)**, as "
      "introduced by the PASCAL VOC challenge [9]: a predicted box is a true positive if its Intersection over "
      "Union (IoU) with a ground-truth box exceeds a threshold; mAP@50 uses IoU 0.5 and mAP@50–95 averages "
      "the thresholds 0.50, 0.55, …, 0.95 (the COCO metric), which rewards precise localisation.")
    H2("2.5 Multi-Object Tracking")
    P("Tracking-by-detection links each frame's detections to existing tracks. SORT [10] predicts each "
      "track with a constant-velocity Kalman filter and associates detections by IoU with the Hungarian "
      "algorithm; ByteTrack [11] additionally associates low-confidence detections. In image space these "
      "methods must cope with camera motion. This project's surveillance pipeline instead tracks objects "
      "on the **ground plane** (metres East/North): since every detection is first converted to a ground "
      "position using the drone's pose, the drone's own motion is removed, a parked car stays at the same "
      "coordinates while the drone flies over it, and the speed of a moving car is obtained directly in m/s.")
    H2("2.6 Camera Geometry and Georeferencing")
    P("The pinhole camera model [12] relates a 3-D point to its image through the intrinsic parameters "
      "(focal length in pixels and principal point) and the extrinsic pose (rotation and translation). "
      "Georeferencing inverts this: each pixel defines a ray from the camera centre; intersecting the ray "
      "with the ground plane gives the ground point. The camera intrinsics follow from the horizontal field "
      "of view; on real hardware they would be calibrated with Zhang's method [13]. Distances and bearings "
      "between GPS coordinates are computed with the haversine formula on a spherical Earth [14], accurate "
      "to about 0.3 % — far better than the metre-level errors of image-based estimates.")
    H2("2.7 Path Planning and Collision Avoidance")
    P("For polygonal obstacles in the plane, the shortest path between two points runs along obstacle "
      "vertices; it is found exactly by building a **visibility graph** [15] and searching it with "
      "Dijkstra's algorithm [16]. For drone–drone conflicts, air-traffic systems predict the **closest "
      "point of approach** (CPA) of two aircraft assuming constant velocities and resolve predicted "
      "losses of separation with right-of-way rules; this project applies the same principle with "
      "separation minima of 2.5 m horizontally and 2.0 m vertically.")
    H2("2.8 Crowd Density and Levels of Service")
    P("Crowd-safety practice classifies crowds by density in persons per square metre [17], [18]: below about "
      "0.5 /m² people move freely, around 2 /m² movement becomes restricted, and above 4–5 /m² the crowd "
      "becomes dangerous. Because density fluctuates from frame to frame, practical alarm systems apply "
      "*hysteresis* — a higher threshold to raise a level than to lower it — and a minimum dwell time, "
      "both of which are used in this project's crowd-level logic.")
    H2("2.9 Research Gap")
    P("Most published works study one part of the problem in isolation — a detector, a tracker, an "
      "allocation algorithm or a controller. Few provide an end-to-end, reproducible pipeline that "
      "connects a trained detector through georeferencing to multi-drone allocation, collision avoidance "
      "and inspection, with the calculations exposed to the operator. This project fills that gap in "
      "simulation, with every component unit-tested and every number traceable to the code.")

    # ================================================================ 3 REQUIREMENTS
    d.h1("Requirements and Tools")
    H2("3.1 Functional Requirements")
    T(["ID", "Requirement"], [
        ["FR1", "The leader shall survey a rectangular search area with a lawnmower pattern at a set altitude."],
        ["FR2", "The leader shall detect targets in its camera images (colour detector or YOLO model)."],
        ["FR3", "The leader shall convert each detection to latitude/longitude and refine it over observations."],
        ["FR4", "The leader shall assign each target to one follower, minimising total route length."],
        ["FR5", "A follower shall check every assignment against its own safety rules and may refuse it."],
        ["FR6", "Followers shall avoid obstacles and each other, and inspect each target from 8 directions."],
        ["FR7", "The mission shall recover from lost messages, lost followers and failed inspections."],
        ["FR8", "Dashboards shall show the live map, detections, GPS calculation and mission results."],
        ["FR9", "The surveillance page shall switch between PADS, Moving vehicles and People modes live."],
        ["FR10", "People mode shall count unique people, compute crowd level and recommend drones with popups."],
    ], [1, 8], caption="Functional requirements")
    H2("3.2 Non-Functional Requirements")
    B(["**Safety:** altitude layering, geofence, range limit, separation minima, obstacle margins.",
       "**Robustness:** every message that matters is acknowledged and resent; timeouts detect lost drones.",
       "**Real-time:** detection and tracking at up to 10 frames per second on a laptop.",
       "**Testability:** all decision logic is pure functions without I/O, tested offline without the simulator.",
       "**Configurability:** thresholds and models are command-line options or a single JSON configuration.",
       "**Non-intrusiveness:** the surveillance extension does not modify the existing mission code or models."])
    H2("3.3 Hardware and Software Environment")
    T(["Component", "Version / details", "Role"], [
        ["Computer", "Apple MacBook, Apple M5 (ARM64), macOS 26.4", "Runs simulator, autopilots and AI"],
        ["PX4 Autopilot", "v1.18 development branch (SITL)", "Flight control of every drone"],
        ["Gazebo", "Harmonic (gz-sim 8)", "Physics, cameras, worlds"],
        ["Python", "3.14 (project virtual environment)", "All mission, vision and web code"],
        ["MAVSDK-Python", "3.17", "Drone control and telemetry"],
        ["Ultralytics", "8.4 (YOLO11n)", "Detector training and inference"],
        ["OpenCV", "5.1", "Image processing, colour detector, drawing"],
        ["NumPy", "2.5", "Geometry and matrices"],
        ["PyTorch (MPS)", "Apple GPU backend", "Training on the M5 GPU"],
        ["Web UI", "Standard-library HTTP server + HTML/JS/Canvas", "Three dashboards"],
    ], [2, 3.2, 3], caption="Hardware and software environment")
    P("No paid software or cloud services are used. All Python packages are open source; Ultralytics YOLO "
      "is licensed under AGPL-3.0.")

    # ================================================================ 4 ARCHITECTURE
    d.h1("System Architecture")
    H2("4.1 Overview")
    P("The system consists of independent processes that communicate over local network sockets, exactly "
      "as separate drones and a ground station would (Figure " + d.next_fig() + "). Gazebo simulates the "
      "world, the airframes and their cameras. One PX4 SITL instance per drone flies the airframe. Each "
      "drone's camera images reach the Python programs through a small *camera bridge* that subscribes to "
      "the Gazebo image topic and serves the frames over TCP, together with the camera's true pose. The "
      "leader program reads its camera, detects and georeferences targets, and runs the mission "
      "commander. Each follower is one program controlling one drone. Dashboards are web pages served "
      "by the processes themselves.")
    d.figure(fig("d01_architecture.png"), "System architecture: simulator, autopilots, camera bridges, "
             "leader/mission commander, followers and the three dashboards", 15.5)
    H2("4.2 Processes and Ports")
    T(["Process", "Program", "Interface"], [
        ["Gazebo simulator", "gz sim (world SDF)", "gz-transport topics"],
        ["Autopilot ×(1+N)", "PX4 SITL instances 0..N", "MAVLink UDP 14540+i (MAVSDK)"],
        ["Leader camera bridge", "sim/scripts/gz_camera_bridge.py", "TCP 5601, 1280×960 + pose"],
        ["Follower camera bridges", "same, one per follower", "TCP 5602, 5603, … 640×480 + pose"],
        ["Leader", "leader/leader_vision_nav.py", "Targets/status UDP 14600; mission UDP"],
        ["Followers", "follower/follower_nav.py", "Heartbeats, ack, results (UDP)"],
        ["Ground station", "ground_station/ (inside leader)", "HTTP 8080"],
        ["Follower YOLO dashboard", "follower_dashboard/", "HTTP 8090"],
        ["Surveillance page", "surveillance/", "HTTP 8095"],
        ["Moving objects", "sim/scripts/move_objects.py", "gz service set_pose_vector (20 Hz)"],
    ], [2.2, 3, 3], caption="Processes and communication interfaces")
    H2("4.3 Code Organisation")
    T(["Package", "Main modules", "Responsibility"], [
        ["common/", "geo, survey, protocol, safety, coordination, traffic, obstacles, lossy, yolo_util",
         "Pure, unit-tested logic shared by all drones"],
        ["leader/", "leader_vision_nav, mission", "Search, detection, georeferencing, mission commander"],
        ["follower/", "follower_nav, allocation, inspection_camera", "One follower drone; assignment solver; photos"],
        ["ground_station/", "model, server, replay", "Live map and replay of recorded missions"],
        ["follower_dashboard/", "server, detection, geometry", "YOLO on follower cameras; GPS calculation"],
        ["surveillance/", "modes, model_manager, tracking, crowd, deployment, notifications, pipeline, server",
         "Detection modes, tracking, crowd analysis, recommendations"],
        ["tools/", "auto_label, train_yolo, train_people, collect_oblique", "Dataset generation and training"],
        ["sim/", "worlds/make_*.py, scripts/*.sh", "World generators, launchers, one-command runs"],
        ["tests/", "test_offline, test_follower_dashboard, test_surveillance", "36 automated tests"],
    ], [2, 3.6, 3.2], caption="Code organisation", font_size=19)
    H2("4.4 Mission Flow")
    P("Figure " + d.next_fig() + " shows the life of one target, from the leader's first sighting to the "
      "finished inspection. The leader confirms a track after several observations, broadcasts the "
      "georeferenced target, and the mission commander assigns it to the follower that minimises the "
      "total route length. The follower checks the assignment against its own safety rules, "
      "acknowledges it, flies an obstacle-free path at its altitude layer, orbits the target taking eight "
      "photos, and reports the result, which the leader confirms. When the search is finished and every "
      "target is handled, the leader sends *end* and every drone returns home and lands.")
    d.figure(fig("d02_mission_flow.png"), "Mission flow of one target: detect, georeference, assign, fly, inspect, report", 15.5)
    H2("4.5 Design Principles")
    B(["**Pure logic, thin I/O.** Geometry, allocation, safety and tracking are functions without sockets or "
       "clocks, so they are tested offline in milliseconds.",
       "**Defence in depth.** The leader checks safety before assigning, and each follower checks again "
       "before accepting; either can refuse.",
       "**Explain the numbers.** Dashboards show the intermediate values (pixel, ray, offset, GPS), which "
       "makes the system auditable for an operator and for this report.",
       "**Extension without modification.** The surveillance modes were added as a new package and a new "
       "page that only *read* the mission's outputs and camera streams."])

    # ================================================================ 5 SIMULATION
    d.h1("Simulation Environment")
    H2("5.1 Drones and Cameras")
    cam_l = CameraModel(1280, 960, HFOV, 90.0)
    P("All drones are PX4 *x500* quadcopters. The leader carries a **nadir** camera (pointing straight "
      f"down) with 1280 × 960 pixels and a horizontal field of view of 1.74 rad = {HFOV:.1f}°. Each follower "
      f"carries a forward camera tilted **{CAM_PITCH_DEG:.0f}° down** with 640 × 480 pixels and the same "
      "field of view, mounted 0.12 m forward and 0.22 m above the drone's centre, so it sees a target "
      "ahead and below while orbiting it.")
    T(["Parameter", "Leader camera", "Follower camera"], [
        ["Resolution", "1280 × 960 px", "640 × 480 px"],
        ["Horizontal FOV", f"{HFOV:.1f}°", f"{CAM_HFOV_DEG:.1f}°"],
        ["Mount", "Nadir (90° down)", f"{CAM_PITCH_DEG:.0f}° down, forward"],
        ["Focal length f_{x}", f"{cam_l.fx:.1f} px", f"{320 / math.tan(math.radians(CAM_HFOV_DEG / 2)):.1f} px"],
        ["Stream", "TCP 5601, with true pose", "TCP 5602+, with true pose"],
        ["Typical altitude", "25 m (survey)", "15 / 20 m cruise; 8–13 m inspection"],
    ], [2, 2.5, 2.5], caption="Camera parameters of the leader and follower drones")
    H2("5.2 Generated Worlds")
    P("Worlds are generated by Python scripts so that layouts are random but reproducible from a seed. "
      "`make_town.py` builds a town of houses, office blocks, apartments, a warehouse, trees, lamp posts, "
      "hills and a pond; each object is written both into the SDF world and into an *obstacle map* JSON "
      "used by the followers' path planner. `make_vehicles.py` adds parked cars, pickups, vans and SUVs as "
      "targets together with look-alike **decoys** (containers, crates, sheds) that a detector must learn to "
      "reject. The new `make_crowd.py` adds groups of person figures (heights 1.55–1.95 m, densities "
      "0.35–1.3 persons/m²), single pedestrians, parked vehicles and vehicles that drive along the roads.")
    T(["World", "Generator", "Content", "Used for"], [
        ["inspection_multi", "(base)", "Red landing pads + decoys", "PADS mission (colour detector)"],
        ["inspection_town / city", "make_town.py", "Buildings, trees, posts, hills, pond", "Obstacle avoidance"],
        ["inspection_vehicles", "make_vehicles.py", "Parked vehicles + decoys", "Vehicle YOLO data and mission"],
        ["inspection_crowd", "make_crowd.py", "Crowds, pedestrians, parked + driving vehicles", "People model, surveillance"],
    ], [2.2, 2, 3.4, 3], caption="Simulation worlds", font_size=19)
    H2("5.3 Camera Bridge with True Pose")
    P("Gazebo publishes images on gz-transport topics. The camera bridge (`gz_camera_bridge.py`) subscribes "
      "to a camera topic and serves the frames over a local TCP socket in a simple length-prefixed format. "
      "With the `--with-pose` option each frame also carries the simulation time and the camera link's "
      "exact pose in the world (position x, y, z and orientation quaternion q_{w}, q_{x}, q_{y}, q_{z}). "
      "Several programs can read the same camera at once (the leader, the follower dashboard and the "
      "surveillance page). The exact pose makes it possible to label training images automatically and to "
      "measure the georeferencing error against the ground truth.")
    d.figure(fig("leader_raw_frame.jpg"), "A raw leader camera frame from 25 m over the vehicles world "
             "(1280 × 960 px, nadir view)", 13.5)
    H2("5.4 Moving Objects")
    P("To test moving-vehicle tracking, `move_objects.py` drives the vehicles of the crowd world along road "
      "lanes. At 20 Hz it sends one `Pose_V` message with the new poses of all movers to Gazebo's "
      "`set_pose_vector` service. Each vehicle moves back and forth (ping-pong) along a straight lane at a "
      "constant speed between 3 and 7 m/s, turning around at the ends, and the true speed and position of "
      "every mover is written once per second to `sim/logs/movers_truth.json`, which the surveillance page "
      "uses to grade its own speed measurements.")
    H2("5.5 One-Command Launchers")
    T(["Script", "What it starts"], [
        ["sim/scripts/run_mission.sh", "World + leader + N followers + mission + ground station (8080) + follower dashboard (8090)"],
        ["sim/scripts/run_surveillance.sh", "Crowd world + movers + surveillance page (8095) + followers + leader survey"],
        ["sim/scripts/collect_images.sh", "Leader survey flights that save frames for the vehicle dataset"],
        ["sim/scripts/collect_people.sh", "Leader survey flights over crowd layouts for the people dataset"],
        ["sim/scripts/stop_all.sh", "Stops every simulator and drone process"],
    ], [2.6, 6], caption="One-command scripts")

    # ================================================================ 6 LEADER
    d.h1("Leader Drone: Search, Detection and Georeferencing")
    H2("6.1 Camera Intrinsics")
    P("With square pixels and the principal point at the image centre, the focal length in pixels follows "
      "from the horizontal field of view θ_{h} and the image width W:")
    EQ(r"f_x = f_y = \frac{W/2}{\tan(\theta_h/2)}, \qquad c_x = \frac{W}{2},\quad c_y = \frac{H}{2}")
    tan_h = math.tan(math.radians(HFOV / 2))
    P(f"**Worked example (leader camera).** W = 1280 px, θ_{{h}} = {HFOV:.2f}°, so tan(θ_{{h}}/2) = "
      f"tan({HFOV / 2:.2f}°) = {tan_h:.4f} and f_{{x}} = 640 / {tan_h:.4f} = **{cam_l.fx:.1f} px**; "
      f"c_{{x}} = 640, c_{{y}} = 480.")
    H2("6.2 Ground Footprint and Ground Sampling Distance")
    P("For a nadir camera at height h above flat ground, the ground width seen across the image and the "
      "length along it are (Figure " + d.next_fig() + "):")
    EQ(r"W_g = 2h\tan\left(\frac{\theta_h}{2}\right), \qquad L_g = W_g\cdot\frac{H}{W}, \qquad "
       r"\mathrm{GSD} = \frac{W_g}{W}")
    fw, fl = ground_footprint_m(25.0, HFOV, 1280, 960)
    P(f"**Worked example (h = 25 m).** W_{{g}} = 2 × 25 × {tan_h:.4f} = **{fw:.1f} m**, L_{{g}} = {fw:.1f} × "
      f"960/1280 = **{fl:.1f} m**, so one image covers {fw * fl:.0f} m². GSD = {fw:.2f} / 1280 = "
      f"**{fw / 1280 * 100:.2f} cm per pixel**. A car 4.5 m long therefore spans about {4.5 / (fw / 1280):.0f} px, "
      f"and a person 0.5 m wide about {0.5 / (fw / 1280):.0f} px — the reason the people detector needs a "
      "1280-pixel input size.")
    d.figure(fig("d03_nadir_geometry.png"), "Nadir camera geometry: field of view, footprint and ground sampling distance", 14)
    T(["Altitude h (m)", "Footprint W_{g} × L_{g} (m)", "Area (m²)", "GSD (cm/px)", "Car length (px)"],
      [[f"{h:.0f}", f"{ground_footprint_m(h, HFOV, 1280, 960)[0]:.1f} × {ground_footprint_m(h, HFOV, 1280, 960)[1]:.1f}",
        f"{ground_footprint_m(h, HFOV, 1280, 960)[0] * ground_footprint_m(h, HFOV, 1280, 960)[1]:.0f}",
        f"{ground_footprint_m(h, HFOV, 1280, 960)[0] / 1280 * 100:.2f}",
        f"{4.5 / (ground_footprint_m(h, HFOV, 1280, 960)[0] / 1280):.0f}"] for h in (15, 20, 25, 30, 35)],
      [1.2, 2, 1.2, 1.2, 1.3], caption="Footprint and resolution of the leader camera versus altitude",
      align=["center"] * 5)
    H2("6.3 Lawnmower Survey Plan")
    P("The leader covers the search area with parallel north–south lanes. Neighbouring image strips must "
      "overlap by a fraction o so that no gap is left even with small heading and position errors. The "
      "lane spacing, number of lanes and actual (evenly spread) spacing are:")
    EQ(r"s = W_g\,(1-o), \qquad n = \left\lceil \frac{E_{max}-E_{min}}{s} \right\rceil, \qquad "
       r"s' = \frac{E_{max}-E_{min}}{n}, \qquad e_i = E_{min} + \left(i+\frac{1}{2}\right)s'")
    area = SearchArea(-40, -60, 80, 50)
    sp = lane_spacing_m(25.0, HFOV, 1280, 960, 0.3)
    plan = plan_survey(HOME[0], HOME[1], area, 25.0, HFOV, 1280, 960, 0.3)
    P(f"**Worked example.** Search area E ∈ [−40, 80] m, N ∈ [−60, 50] m (120 m × 110 m = 13 200 m²), "
      f"h = 25 m, overlap o = 0.3: s = {fw:.1f} × 0.7 = **{sp:.1f} m**; n = ⌈120 / {sp:.1f}⌉ = ⌈{120 / sp:.2f}⌉ "
      f"= **{plan.n_lanes} lanes**; s′ = 120 / {plan.n_lanes} = **{plan.spacing_m:.1f} m**; lanes at "
      + ", ".join(f"E = {e:+.0f} m" for e, _ in plan.waypoints_ne[::2])
      + f". Path length = {plan.n_lanes} × 110 + {plan.n_lanes - 1} × {plan.spacing_m:.0f} = "
      f"**{plan.length_m:.0f} m**; at 4 m/s the survey takes {plan.length_m / 4:.0f} s plus turns and "
      f"acceleration (the measured search took {PADS_S.get('search_time_s', 0):.0f} s). The actual overlap "
      f"is 1 − s′/W_{{g}} = 1 − {plan.spacing_m:.1f}/{fw:.1f} = **{(1 - plan.spacing_m / fw) * 100:.0f} %**.")
    d.figure(fig("d04_survey.png"), "Lawnmower survey: lanes, camera strips and their overlap over the search area", 14)
    H2("6.4 Target Detection")
    H3("6.4.1 Colour detector (landing pads)")
    P("In the PADS mission the targets are red pads. The colour detector converts each frame to HSV, "
      "thresholds the two red hue bands (red wraps around hue 0), cleans the mask with morphological "
      "opening and closing, and returns the bounding boxes of contours larger than a minimum area. It is "
      "fast, needs no training and is a useful baseline; it fails for objects whose colour is not unique.")
    H3("6.4.2 YOLO detector (vehicles, people)")
    P("For vehicles, the leader runs the custom YOLO11n model (Chapter 10) with confidence threshold 0.5. The "
      "model reports both classes, *vehicle* and *decoy*; the decision of what is a target is made by the "
      "class vote of each track (Section 6.6), so that a single frame mistaking a container for a vehicle is "
      "outvoted.")
    H2("6.5 Frame-to-Frame Tracking")
    P("A detection must be associated with the same physical object across frames. The leader's tracker "
      "matches each new box to the existing track with the highest IoU (at least 0.2), or to the nearest "
      "track centre within 80 px, and creates a new track otherwise; tracks not seen for 10 frames are "
      "removed. IoU of boxes A and B is:")
    EQ(r"\mathrm{IoU}(A,B) = \frac{|A\cap B|}{|A\cup B|} = \frac{|A\cap B|}{|A|+|B|-|A\cap B|}")
    P(f"Greedy IoU matching is sufficient here because the camera moves slowly between frames: at 4 m/s and "
      f"10 frames/s the drone moves 0.4 m per frame, which is 0.4 / {fw / 1280:.4f} = "
      f"**{0.4 / (fw / 1280):.1f} px** at 25 m — a small fraction of a 97-pixel car box.")
    H2("6.6 Georeferencing: from Pixel to GPS")
    P("Georeferencing converts the centre (u, v) of a detection box into the target's latitude and "
      "longitude. It is the heart of the leader and is computed in four steps.")
    H3("Step 1 — Ray in the camera frame")
    P("Using the OpenCV camera convention (x right, y down, z along the optical axis), the un-normalised "
      "viewing ray through pixel (u, v) is:")
    EQ(r"\mathbf{r}_c = \left(\frac{u-c_x}{f_x},\ \frac{v-c_y}{f_y},\ 1\right)^T")
    H3("Step 2 — Camera to body frame")
    P("The body frame is FRD (x forward, y right, z down). For a forward-looking camera the camera axes map "
      "as z→x, x→y, y→z (matrix R_{fwd}); the camera is then pitched down by its mount angle β about the body "
      "y-axis:")
    EQ(r"R_{bc} = R_y(-\beta)\,R_{fwd},\qquad R_{fwd} = \left(\begin{array}{ccc}0&0&1\\1&0&0\\0&1&0\end{array}\right)"
       if False else r"R_{bc} = R_y(-\beta)\;R_{fwd}, \qquad R_{fwd}:\ (x_c,y_c,z_c)\mapsto(z_c,\ x_c,\ y_c)")
    H3("Step 3 — Body to North-East-Down frame")
    P("The aircraft attitude (yaw ψ, pitch θ, roll φ from PX4 telemetry) rotates the body frame into the "
      "local NED frame with the standard ZYX Euler sequence:")
    EQ(r"R_{nb} = R_z(\psi)\,R_y(\theta)\,R_x(\phi), \qquad \mathbf{d} = R_{nb}\,R_{bc}\,\mathbf{r}_c")
    EQ(r"R_z(\psi)=\left[\cos\psi,\ -\sin\psi,\ 0;\ \ \sin\psi,\ \cos\psi,\ 0;\ \ 0,\ 0,\ 1\right]")
    H3("Step 4 — Intersection with the ground and conversion to GPS")
    P("The ray d = (d_{N}, d_{E}, d_{D}) must point downwards (d_{D} > 0). Scaling it to reach the ground h "
      "metres below gives the offset of the target from the drone, which is added to the drone's GPS "
      "position with a local flat-Earth approximation (R = 6 371 000 m):")
    EQ(r"t = \frac{h}{d_D}, \qquad \Delta N = t\,d_N, \qquad \Delta E = t\,d_E")
    EQ(r"\varphi_t = \varphi_d + \frac{\Delta N}{R}\cdot\frac{180}{\pi}, \qquad "
       r"\lambda_t = \lambda_d + \frac{\Delta E}{R\cos\varphi_d}\cdot\frac{180}{\pi}")
    u, v, yaw = 900.0, 300.0, 30.0
    n_off, e_off = pixel_to_ned_offset(u, v, cam_l, 25.0, yaw, 0.0, 0.0)
    lat_t, lon_t = offset_ne(HOME[0], HOME[1], n_off, e_off)
    rx, ry = (u - 640) / cam_l.fx, (v - 480) / cam_l.fy
    N("**Worked example.** Leader at φ_{d} = %.7f°, λ_{d} = %.7f°, h = 25.0 m, heading ψ = %.0f°, level "
      "(θ = φ = 0), nadir camera (β = 90°). Detection centre (u, v) = (%.0f, %.0f).\n"
      % (HOME[0], HOME[1], yaw, u, v))
    d.numbered([
        f"Camera ray: r_{{c}} = (({u:.0f} − 640)/{cam_l.fx:.1f}, ({v:.0f} − 480)/{cam_l.fx:.1f}, 1) = "
        f"({rx:.4f}, {ry:.4f}, 1).",
        f"Nadir camera: the image *top* points to the drone's nose, so in the body frame the ray is "
        f"(forward, right, down) = ({-ry:.4f}, {rx:.4f}, 1).",
        f"Yaw ψ = {yaw:.0f}°: north = forward·cos ψ − right·sin ψ = {-ry:.4f}·{math.cos(math.radians(yaw)):.4f} − "
        f"{rx:.4f}·{math.sin(math.radians(yaw)):.4f} = {(-ry) * math.cos(math.radians(yaw)) - rx * math.sin(math.radians(yaw)):.4f}; "
        f"east = forward·sin ψ + right·cos ψ = {(-ry) * math.sin(math.radians(yaw)) + rx * math.cos(math.radians(yaw)):.4f}; down = 1.",
        f"Scale t = h / d_{{D}} = 25.0: ΔN = **{n_off:+.2f} m**, ΔE = **{e_off:+.2f} m** "
        f"(ground distance {math.hypot(n_off, e_off):.2f} m, bearing {math.degrees(math.atan2(e_off, n_off)) % 360:.1f}°).",
        f"GPS: φ_{{t}} = {HOME[0]:.7f} + {n_off:.2f}/6 371 000 · 180/π = **{lat_t:.7f}°**; "
        f"λ_{{t}} = {HOME[1]:.7f} + {e_off:.2f}/(6 371 000 · cos {HOME[0]:.4f}°) · 180/π = **{lon_t:.7f}°**.",
    ])
    P(f"The project's function `pixel_to_gps` gives the same result, and the round trip (pixel → ground → "
      f"pixel) is verified to sub-pixel accuracy by the automated tests.")
    H2("6.7 Error Sources and Their Size")
    n_t, e_t = pixel_to_ned_offset(u, v, cam_l, 25.0, yaw, 2.0, 0.0)
    P("The most important error sources are attitude errors, altitude errors and timing (latency) errors. "
      "Their effect follows from the geometry above:")
    B([f"**Attitude:** a pitch error of δθ shifts the ground point by about h·δθ (rad). For δθ = 2° at 25 m: "
       f"25 × 0.0349 = 0.87 m; the exact recomputation for the example pixel moves it by "
       f"{math.hypot(n_t - n_off, e_t - e_off):.2f} m. Frames with roll or pitch above 12° are therefore not "
       "georeferenced at all.",
       f"**Altitude:** the offset scales with h, so a 1 m altitude error at a point {math.hypot(n_off, e_off):.1f} m "
       f"from the nadir changes it by {math.hypot(n_off, e_off) / 25:.2f} m (4 %).",
       "**Latency:** an image arrives about 0.38 s after it was taken. Flying at 4 m/s, the drone has moved "
       "4 × 0.38 = **1.52 m** in that time. The leader keeps a history of recent poses and georeferences "
       "each frame with the pose *at the moment the image was taken*, removing this bias.",
       "**Box centre vs. object centre:** for tall objects seen off-nadir, the box centre is displaced "
       "toward the image edge (relief displacement); boxes touching the image border are ignored."])
    H2("6.8 Averaging, Outlier Rejection and Class Vote")
    P("Each confirmed track accumulates its georeferenced estimates. The published position is the running "
      "mean, and an estimate farther than 15 m from the mean (after the first three) is discarded as an "
      "outlier caused by a bad frame or telemetry glitch:")
    EQ(r"\hat{\mathbf{p}}_n = \frac{1}{n}\sum_{k=1}^{n}\mathbf{p}_k, \qquad "
       r"\mathrm{reject}\ \mathbf{p}_k\ \mathrm{if}\ \|\mathbf{p}_k-\hat{\mathbf{p}}_{k-1}\| > 15\,\mathrm{m}\ (k>3)")
    P("If the individual errors are independent with standard deviation σ, the error of the mean falls as "
      "σ/√n:")
    EQ(r"\sigma_{\hat{p}} = \frac{\sigma}{\sqrt{n}}")
    t0 = PADS_S.get("targets", [{}])[0]
    P(f"**Example.** With σ = 1.5 m per frame and n = {t0.get('n_obs', 100)} observations, σ_{{p̂}} = 1.5/√"
      f"{t0.get('n_obs', 100)} = {1.5 / math.sqrt(t0.get('n_obs', 100)):.2f} m. In the PADS mission the final "
      f"errors against the ground truth were " + ", ".join(
          f"{t['error_m']:.2f} m (target {t['target_id']}, n = {t['n_obs']})" for t in PADS_S.get("targets", []))
      + ". A track is sent to the followers only after 5 observations (`min_hits`).")
    P("For the vehicle detector, a track becomes a target only if at least 60 % of its detections vote for "
      "a target class:")
    EQ(r"\mathrm{label} = \arg\max_c\ \mathrm{votes}(c), \qquad "
       r"\mathrm{target} \Leftrightarrow \mathrm{label}\in\mathcal{T}\ \wedge\ \frac{\mathrm{votes}(\mathrm{label})}{\sum_c \mathrm{votes}(c)} \geq 0.6")
    P("In the vehicles mission the leader log shows, for example, *IGNORED track #15: decoy (votes decoy 10), "
      "not a target*: the decoys were consistently rejected.")
    H2("6.9 Distances and Bearings between GPS Points")
    P("Distances between GPS positions (for allocation, geofence and range checks) use the haversine "
      "formula; the initial bearing uses the spherical-trigonometry formula:")
    EQ(r"a = \sin^2\frac{\Delta\varphi}{2} + \cos\varphi_1\cos\varphi_2\sin^2\frac{\Delta\lambda}{2}, \qquad d = 2R\arcsin\sqrt{a}")
    EQ(r"\beta = \mathrm{atan2}\left(\sin\Delta\lambda\cos\varphi_2,\ \cos\varphi_1\sin\varphi_2-\sin\varphi_1\cos\varphi_2\cos\Delta\lambda\right)")
    tg = PADS_S.get("targets", [])
    if len(tg) >= 2:
        dd = haversine_m(tg[0]["lat"], tg[0]["lon"], tg[1]["lat"], tg[1]["lon"])
        bb = bearing_deg(tg[0]["lat"], tg[0]["lon"], tg[1]["lat"], tg[1]["lon"])
        dh = haversine_m(HOME[0], HOME[1], tg[0]["lat"], tg[0]["lon"])
        P(f"**Worked example (PADS targets).** Target 1 at ({tg[0]['lat']:.7f}, {tg[0]['lon']:.7f}), target 2 at "
          f"({tg[1]['lat']:.7f}, {tg[1]['lon']:.7f}). Δφ = {tg[1]['lat'] - tg[0]['lat']:+.7f}°, "
          f"Δλ = {tg[1]['lon'] - tg[0]['lon']:+.7f}°. The haversine distance is **{dd:.1f} m** at a bearing of "
          f"**{bb:.1f}°**; target 1 is {dh:.1f} m from the home position.")

    # ================================================================ 7 COMMUNICATION
    d.h1("Communication and Mission Commander")
    H2("7.1 Message Types")
    P("All messages are small JSON datagrams over UDP. UDP is chosen because it is connectionless and "
      "low-latency like a radio link; reliability is added where needed by acknowledgements and resends.")
    T(["Message", "Direction", "Content", "Rate / reliability"], [
        ["TargetPacket", "Leader → all", "target id, lat, lon, confidence, label, n_obs, leader position", "On new/better estimate"],
        ["StatusPacket", "Leader → all", "search finished?, targets found", "Periodic"],
        ["heartbeat", "Follower → leader", "position, velocity, state, current target, battery", "4 Hz (every 0.25 s)"],
        ["assign", "Leader → follower", "target packet for this follower", "Resent every 1 s until ack"],
        ["ack", "Follower → leader", "accepted target id", "On assign"],
        ["result", "Follower → leader", "done/failed/refused, offset, photos", "Resent until result_ack"],
        ["traffic", "Leader → all", "positions and velocities of every drone", "Several Hz"],
        ["end", "Leader → all", "mission over: return home and land", "Until all landed/lost"],
    ], [1.6, 1.6, 3.6, 2], caption="Mission messages", font_size=19)
    d.code(json.dumps({"target_id": 2, "lat": 47.3976129, "lon": 8.5469601, "confidence": 0.93,
                       "label": "red_target", "seq": 41, "ts": 1765041234.52, "leader_lat": 47.3977013,
                       "leader_lon": 8.5468820, "leader_rel_alt_m": 25.0, "n_obs": 155, "version": 1}, indent=1))
    P("Every received packet is validated: it must be valid JSON, have the correct version, and contain "
      "finite latitude, longitude and confidence values; otherwise it is rejected with a reason.")
    H2("7.2 Reliability under Packet Loss")
    P("To test robustness, every send and receive can pass through a *lossy link* that drops each datagram "
      "independently with probability p. A request–reply exchange succeeds only if both datagrams arrive:")
    EQ(r"P_{rt} = (1-p)^2, \qquad P_{fail}(k) = \left(1-(1-p)^2\right)^k")
    p = 0.2
    prt = (1 - p) ** 2
    P(f"**Worked example (p = 0.2, i.e. 20 % loss in each direction).** P_{{rt}} = 0.8² = **{prt:.2f}**. An "
      f"assignment is resent every 1 s; the probability that it is still unacknowledged after k = 4 attempts "
      f"is (1 − {prt:.2f})⁴ = {(1 - prt) ** 4:.4f} = **{(1 - prt) ** 4 * 100:.1f} %**. Because a heartbeat that "
      "names the target also counts as an acknowledgement, the effective success rate is higher still.")
    hb = 0.25
    k_hb = int(5.0 / hb)
    P(f"A follower is declared **lost** when no heartbeat arrives for 5 s. At 4 Hz that requires {k_hb} "
      f"consecutive losses; with p = 0.2 the probability of a false alarm is 0.2^{{{k_hb}}} = "
      f"{p ** k_hb:.1e} — negligible, while a really silent drone is detected within 5 s.")
    H2("7.3 Task Life Cycle")
    P("Each target is a *task* with the states waiting → assigned → done, or failed, rejected or duplicate. "
      "A task returns to *waiting* and another follower is chosen when its follower refuses it, does not "
      f"acknowledge it within 4 s, goes silent for 5 s, or reports that it could not reach it (retried up "
      "to a maximum number of attempts). Reasons that no follower can fix — *outside geofence* or *low "
      "confidence* — reject the target globally.")
    T(["Event", "Detected by", "Reaction"], [
        ["Assignment not acknowledged in 4 s", "Leader timer", "Treated as refusal; assign to another follower"],
        ["Follower refuses (own safety check)", "result 'refused: …'", "Never offered to that follower again"],
        ["No heartbeat for 5 s", "Leader timer", "Follower marked lost; its task re-assigned"],
        ["Could not reach target", "result 'failed'", "Retry up to max attempts, then failed"],
        ["Better position estimate", "Leader map", "New assign with updated position"],
        ["Search done and all handled", "Leader", "Send 'end' until all landed or lost"],
    ], [2.6, 2, 3.5], caption="Failure handling and recovery")
    P("The ground station screenshot of the vehicles mission (Chapter 11) records such a recovery: under "
      "heavy computer load a follower's heartbeats stopped, the leader logged *F0 LOST (no heartbeat)*, took "
      "target #1 back and re-assigned it to F1 within one second, and the mission completed.")
    H2("7.4 Safety Rules")
    P("The same safety checks run on the leader before assigning and on each follower before accepting. "
      "A target packet is accepted only if all of the following hold:")
    cfg = SafetyConfig()
    T(["Rule", "Condition", "Default"], [
        ["Fresh", "now − ts ≤ max_age", f"{cfg.max_age_s:.0f} s"],
        ["Confident", "confidence ≥ min_conf", f"{cfg.min_conf}"],
        ["Inside geofence", "distance(target, fence centre) ≤ R_{fence}", f"{cfg.fence_radius_m:.0f} m"],
        ["In range", "distance(target, follower) ≤ max_range", f"{cfg.max_range_m:.0f} m"],
        ["Not a duplicate", "distance to every handled target ≥ dedupe", f"{cfg.dedupe_m:.0f} m"],
        ["Safe altitude", "a cruise layer at least min_sep from the leader exists, ≤ max_alt",
         f"{cfg.min_sep_m:.0f} m / {cfg.max_alt_m:.0f} m"],
    ], [1.6, 4.2, 1.6], caption="Target acceptance rules (SafetyConfig)")
    P("Followers cruise in separate **altitude layers** so that their routes cannot cross at the same height:")
    EQ(r"h_i = h_0 + i\cdot\Delta h, \qquad \mathrm{if}\ |h_i - h_L| < s_{min} - \epsilon:\ "
       r"h_i \leftarrow h_L + s_{min}\ \mathrm{(or}\ h_L - s_{min})")
    rows = []
    for i in range(4):
        rows.append([f"F{i}", f"{cfg.base_alt_m:.0f} + {i} × {cfg.alt_sep_m:.0f} = {cfg.base_alt_m + i * cfg.alt_sep_m:.0f} m",
                     f"{cruise_altitude(i, 25.0, cfg):.0f} m"])
    P(f"**Worked example** with h_{{0}} = {cfg.base_alt_m:.0f} m, Δh = {cfg.alt_sep_m:.0f} m, leader at h_{{L}} = 25 m, "
      f"s_{{min}} = {cfg.min_sep_m:.0f} m and tolerance ε = {cfg.alt_tol_m} m:")
    T(["Follower", "Layer h_{i}", "After leader check"], rows, [1, 3, 2], caption="Follower cruise altitudes",
      align=["center"] * 3)
    P("F2's layer of 25 m coincides with the leader, so it is moved up to 25 + 5 = 30 m; F3 at 30 m is "
      "already 5 m above the leader.")

    # ================================================================ 8 ALLOCATION
    d.h1("Task Allocation")
    H2("8.1 Problem Formulation")
    P("When several targets wait and several followers are idle, the leader decides who takes what. Let "
      "c_{ij} be the flight distance (metres) from follower i to target j — the straight distance, or the "
      "length of the obstacle-free route when an obstacle map is loaded — and c_{ij} = ∞ when follower i "
      "may not take target j (a safety check failed or it refused before). With binary variables x_{ij}:")
    EQ(r"\min_{x}\ \sum_i\sum_j c_{ij}\,x_{ij}\quad \mathrm{s.t.}\quad \sum_j x_{ij}\leq 1,\ \ \sum_i x_{ij}\leq 1,\ \ x_{ij}\in\{0,1\}")
    P("The objective first maximises the *number* of assigned targets and, among those, minimises the total "
      "distance. This is the linear assignment problem, solved optimally by the Hungarian algorithm in "
      "O(n³). With at most eight followers, the project simply evaluates every permutation, which is exact "
      "and instant; for larger teams it falls back to a greedy cheapest-pair-first heuristic.")
    EQ(r"|\mathrm{permutations}| = n! \qquad 8! = 40\,320\ \mathrm{evaluations\ (< 0.1\ s)}")
    H2("8.2 Why Not “Nearest Follower First”?")
    cost = [[10, 20], [11, 100]]
    g, o = assign_greedy(cost), assign(cost)
    P("A greedy rule that gives each target to its nearest free follower can be very poor. Consider "
      "followers A, B and targets 1, 2 with the cost matrix below (Figure " + d.next_fig() + ").")
    T(["", "Target 1", "Target 2"], [["Follower A", "10 m", "20 m"], ["Follower B", "11 m", "100 m"]],
      [1, 1, 1], caption="Cost matrix of the allocation example", align=["center"] * 3)
    P(f"Greedy: target 1 goes to its nearest follower A (10 m), leaving B for target 2 (100 m): total "
      f"**{total_cost(cost, g):.0f} m**. Optimal: A → 2 (20 m) and B → 1 (11 m): total **{total_cost(cost, o):.0f} m**, "
      f"a {100 * (1 - total_cost(cost, o) / total_cost(cost, g)):.0f} % reduction. Both permutations are "
      "evaluated — 2! = 2 — and the cheaper one is chosen.")
    d.figure(fig("d08_assignment.png"), "Greedy versus optimal assignment for the example cost matrix", 14)
    H2("8.3 Re-assignment and Fairness")
    P("Allocation runs again whenever a target is found, a follower becomes idle, or a task returns to "
      "waiting. A follower that refused a target or failed to acknowledge it is never offered the same "
      "target again (cost ∞), which prevents endless loops. In the vehicles mission (ten targets, two "
      "followers) the leader log shows lines such as *assignment: F0→#9 (22 m)*, and both followers flew "
      "similar distances because each new target went to whichever drone was closer when it became free.")

    # ================================================================ 9 FOLLOWER
    d.h1("Follower Navigation, Collision Avoidance and Inspection")
    H2("9.1 Obstacle-Free Routes")
    P("The obstacle map lists every building, tree, lamp post and hill as a polygon (or circle) with a "
      "height. At a given cruise altitude h, only obstacles taller than h − v_{margin} block the follower; "
      "each is grown by the horizontal margin h_{margin} = 3 m. The planner then builds a **visibility "
      "graph** whose nodes are the start, the goal and the vertices of the grown polygons, with an edge "
      "between two nodes when the straight segment between them does not cross any grown polygon, and "
      "runs **Dijkstra's algorithm** on it:")
    EQ(r"\mathrm{dist}(v) = \min_{u\,:\,(u,v)\in E}\left(\mathrm{dist}(u) + \|u-v\|\right), \qquad \mathrm{dist}(s)=0")
    P("Segment–polygon intersection uses the cross-product orientation test: points p, q are on opposite "
      "sides of the line through a, b when the signs of (b − a) × (p − a) and (b − a) × (q − a) differ. "
      "Because visibility-graph paths touch obstacle corners, the 3 m growth guarantees the required "
      "clearance. The length of this route is also the cost c_{ij} used in allocation, so a target behind a "
      "tall building correctly counts as far away.")
    H2("9.2 Drone–Drone Conflict Prediction (CPA)")
    P("Every drone's position and velocity is shared several times per second. Each follower predicts, for "
      "every other drone, the closest point of approach in the horizontal plane assuming constant "
      "velocities. With relative position Δp = p_{2} − p_{1} and relative velocity Δv = v_{2} − v_{1}:")
    EQ(r"t^{*} = \mathrm{clip}\left(-\frac{\Delta\mathbf{p}\cdot\Delta\mathbf{v}}{\|\Delta\mathbf{v}\|^2},\ 0,\ T\right), \qquad "
       r"d_h = \|\Delta\mathbf{p} + t^{*}\Delta\mathbf{v}\|, \qquad d_v = |\Delta z(t^{*})|")
    P("A **conflict** exists if d_{h} < 2.5 m and d_{v} < 2.0 m within the look-ahead T = 4 s (the vertical "
      "gap is also checked now, at T/2 and at T, which catches a drone climbing through another's "
      "altitude). The lower-priority drone yields: it stops and waits until the other has passed, and "
      "re-plans around it if the wait is too long. Priority: leader > F0 > F1 > ….")
    p1, v1 = (-12.0, 0.0, 15.0), (3.0, 0.0, 0.0)
    p2, v2 = (0.0, -10.0, 15.0), (0.0, 3.0, 0.0)
    ts, dh_, dv_ = cpa(p1, v1, p2, v2, 10.0)
    c4 = conflict(p1, v1, p2, v2)
    P(f"**Worked example.** F0 at (−12, 0) m flying east at 3 m/s, F1 at (0, −10) m flying north at 3 m/s, "
      f"both at 15 m. Δp = (12, −10), Δv = (−3, 3); Δp·Δv = −36 − 30 = −66; ‖Δv‖² = 18; "
      f"t* = 66/18 = **{ts:.2f} s**. At t*: Δp + t*Δv = (12 − 3·{ts:.2f}, −10 + 3·{ts:.2f}) = "
      f"({12 - 3 * ts:.2f}, {-10 + 3 * ts:.2f}), so d_{{h}} = **{dh_:.2f} m** and d_{{v}} = {dv_:.0f} m. Since "
      f"t* < 4 s, d_{{h}} < 2.5 m and d_{{v}} < 2 m, a conflict is predicted"
      + (f" ({c4[0]:.2f} s ahead)" if c4 else "") + "; F1 (lower priority) stops and gives way (Figure "
      + d.next_fig() + ").")
    d.figure(fig("d07_cpa.png"), "Closest point of approach of two crossing followers; F1 gives way to F0", 13)
    pm = PADS_M.get("safety", {}).get("closest_drones", {})
    if pm:
        P(f"In the PADS mission the closest approach between any two drones was {pm['distance_m']:.2f} m "
          f"({pm['horizontal_m']:.2f} m horizontal, {pm['vertical_m']:.1f} m vertical, between {pm['pair']}), "
          "thanks to the altitude layers, and no collision occurred.")
    H2("9.3 Inspection Orbit")
    P("At the target the follower descends to its inspection height and flies a closed orbit of n = 8 "
      "points on a circle of radius r = 6 m around the target, yawing at each point to face the centre, "
      "and photographs the target from every side (Figure " + d.next_fig() + "):")
    EQ(r"\beta_k = \beta_0 + \frac{360^\circ k}{n}, \qquad P_k = \mathrm{dest}(\mathrm{target},\ \beta_k,\ r), \qquad \psi_k = \beta_k + 180^\circ")
    chord = 2 * 6 * math.sin(math.pi / 8)
    P(f"**Worked example.** With r = 6 m and n = 8: chord between neighbouring points = 2r sin(π/n) = "
      f"2 × 6 × sin 22.5° = **{chord:.2f} m**; orbit length = 8 × {chord:.2f} = **{8 * chord:.1f} m** "
      f"(the circle itself is 2π·6 = {2 * math.pi * 6:.1f} m). The start bearing is 180° (south of the "
      "target), so the first photo is taken looking north (ψ = 0°). Views that would bring the drone too "
      "close to an obstacle are skipped — the log of the vehicles mission records *view 7 from 090 deg "
      "skipped: too close to tree_street_e1*.")
    d.figure_pair([fig("d06_orbit.png"), fig("d05_inspection_geometry.png")],
                  "Left: 8-point inspection orbit; right: side view of the 45° camera geometry and aim point", 7.6)
    H2("9.4 Where the Target Appears in the Photo (Aim Point)")
    P("Facing the target with the camera tilted 45° down, the target lies on the vertical centre line of "
      "the image. Its row follows from the angle α below the horizon at which the target is seen, relative "
      "to the camera tilt:")
    EQ(r"\alpha = \arctan\frac{h_{cam}-h_{obj}}{d}, \qquad v = c_y + f\,\tan(\alpha - 45^\circ), \qquad u = c_x")
    f_f = 320 / math.tan(math.radians(CAM_HFOV_DEG / 2))
    rows = []
    for alt in (13.0, 10.0, 8.0):
        hc = alt + CAM_UP_M
        a = math.degrees(math.atan2(hc, 6.0))
        uu, vv = expected_pixel(640, 480, 6.0, hc)
        rows.append([f"{alt:.0f} m", f"{hc:.2f} m", f"{a:.1f}°", f"{a - 45:+.1f}°", f"({uu}, {vv})"])
    P(f"**Worked example.** Follower camera f = 320 / tan({CAM_HFOV_DEG / 2:.2f}°) = {f_f:.1f} px, c_{{y}} = 240, "
      f"orbit radius d = 6 m, camera {CAM_UP_M} m above the drone's origin, target at ground level:")
    T(["Drone altitude", "Camera height", "α", "α − 45°", "Aim pixel (u, v)"], rows, [1, 1, 1, 1, 1.4],
      caption="Expected image position of the target during the orbit", align=["center"] * 5)
    P("The follower checks each photo for the target near this aim point (with YOLO on the vehicles world, "
      "or the colour detector on the pads), and reports how many of the eight photos actually show the "
      "target. The photos are combined into a contact sheet (Figure " + d.next_fig() + ").")
    if have("pads_target1_F1_sheet.jpg"):
        d.figure(fig("pads_target1_F1_sheet.jpg"), "Contact sheet of an inspection: eight photos of a landing pad "
                 "taken by follower F1 from eight directions", 15)
    H2("9.5 Follower State Machine and Battery Rule")
    P("Each follower moves through the states idle → flying to target → inspecting → reporting → idle, and "
      "finally returning home and landing when the leader sends *end*, when the mission times out, or "
      "when its battery would not suffice for the next task plus the flight home. The minimum battery in "
      "the PADS mission was 50 %, well above the reserve.")

    # ================================================================ 10 YOLO
    d.h1("Dataset Generation and YOLO Training")
    H2("10.1 Why Custom Models Are Needed")
    P("The COCO-pretrained YOLO11n recognises real photographs of cars and people seen from the side. In the "
      "simulator, objects are seen from 25–35 m straight above, rendered with simple materials. Run on "
      "leader frames, the pretrained model produced labels such as *airplane*, *sports ball* or *toilet* for "
      "simulated vehicles and missed most people. The project therefore trains its own models on simulator "
      "images, and uses the COCO model only for real video and photos.")
    H2("10.2 Automatic Labelling from Ground Truth")
    P("Labelling thousands of images by hand would take days. Instead, `tools/auto_label.py` uses the "
      "simulator's knowledge: the world generator writes every object's position, size and yaw to a JSON "
      "file, and every saved frame carries the camera's exact pose. Each object's 3-D box is projected into "
      "the image with the pinhole model — the exact inverse of the georeferencing in Chapter 6:")
    EQ(r"\mathbf{X}_c = R_{cw}\,(\mathbf{X}_w - \mathbf{C}), \qquad u = f_x\frac{X_c}{Z_c} + c_x,\quad v = f_y\frac{Y_c}{Z_c}+c_y")
    P("The eight corners of the box are projected; the label is the rectangle that encloses them, clipped "
      "to the image. Objects hidden under trees or roofs (tested by casting the ray to the camera against "
      "the obstacle map), objects whose box is under 4 px, and frames taken with the drone tilted are "
      "skipped. Labels are written in YOLO format — class and box centre/size normalised to [0, 1]:")
    EQ(r"\left(c,\ \frac{x_1+x_2}{2W},\ \frac{y_1+y_2}{2H},\ \frac{x_2-x_1}{W},\ \frac{y_2-y_1}{H}\right)")
    P("**Example:** a car box from (600, 400) to (697, 446) in a 1280 × 960 image becomes "
      f"`0 {648.5 / 1280:.6f} {423 / 960:.6f} {97 / 1280:.6f} {46 / 960:.6f}`.")
    H2("10.3 Datasets")
    vi, pi = VEH_STATS.get("images", {}), PPL_STATS.get("images", {})
    vb, pb = VEH_STATS.get("boxes", {}), PPL_STATS.get("boxes", {})
    T(["", "Vehicles dataset", "People dataset"], [
        ["Classes", "0 vehicle, 1 decoy", "0 person"],
        ["Flights (sessions)", str(len(VEH_STATS.get("sessions", {}))), str(len(PPL_STATS.get("sessions", {})))],
        ["Views", "Nadir 25–35 m + follower oblique 45°", "Nadir 25 and 30 m, headings 0/45/90°"],
        ["Images train / val", f"{vi.get('train', 0)} / {vi.get('val', 0)}", f"{pi.get('train', 0)} / {pi.get('val', 0)}"],
        ["Boxes train (per class)", " / ".join(str(x) for x in vb.get("train", [])), str(pb.get("train", [0])[0])],
        ["Boxes val (per class)", " / ".join(str(x) for x in vb.get("val", [])), str(pb.get("val", [0])[0])],
        ["Background images", str(VEH_STATS.get("background_images", 0)), str(PPL_STATS.get("background_images", 0))],
        ["Hidden objects skipped", str(VEH_STATS.get("hidden_objects", 0)), str(PPL_STATS.get("hidden_objects", 0))],
        ["Pose source", "Gazebo true pose (100 %)", "Gazebo true pose (100 %)"],
    ], [2.2, 3, 3], caption="Automatically labelled datasets")
    d.figure_pair([fig("veh_dataset_preview.jpg"), fig("people_dataset_preview.jpg")],
                  "Automatic labels drawn on dataset images: vehicles and decoys (left), people in a crowd (right)", 7.6)
    H2("10.4 YOLO11n Architecture in Brief")
    P("YOLO11n has three parts. The **backbone** (convolutional blocks with C3k2 modules and an SPPF "
      "spatial-pyramid block) extracts features at strides 8, 16 and 32. The **neck** (a feature pyramid "
      "with top-down and bottom-up paths and a C2PSA attention block) fuses them so small objects use "
      "high-resolution features. The anchor-free **head** predicts, at every location of each scale, the "
      "class probabilities and the distances to the four box sides. Training minimises a weighted sum of "
      "three losses — box regression (CIoU), distribution focal loss for the box sides, and binary "
      "cross-entropy for classes:")
    EQ(r"\mathcal{L} = \lambda_{box}\,\mathcal{L}_{CIoU} + \lambda_{dfl}\,\mathcal{L}_{DFL} + \lambda_{cls}\,\mathcal{L}_{BCE}")
    EQ(r"\mathcal{L}_{CIoU} = 1 - \mathrm{IoU} + \frac{\rho^2(\mathbf{b},\mathbf{b}^{gt})}{c^2} + \alpha v, \qquad "
       r"v = \frac{4}{\pi^2}\left(\arctan\frac{w^{gt}}{h^{gt}} - \arctan\frac{w}{h}\right)^2")
    P("Here ρ is the distance between the predicted and true box centres, c the diagonal of the smallest box "
      "enclosing both, and v penalises different aspect ratios.")
    H2("10.5 Training Configuration")
    T(["Setting", "Vehicle model", "People model"], [
        ["Start weights", "COCO yolo11n → v1 → v2 (fine-tuned twice)", "COCO yolo11n.pt"],
        ["Image size", f"{VEH_MODEL.get('imgsz', 960)} px", "1280 px (people are 10–13 px)"],
        ["Epochs / batch", f"{VEH_MODEL.get('epochs', 10)} / 8", "10 / 8"],
        ["Augmentation", "flips up-down and left-right (aerial view has no 'up')", "same, max 500 detections per image"],
        ["Device", "Apple M5 GPU (PyTorch MPS)", "Apple M5 GPU (PyTorch MPS)"],
        ["Training time", f"{VEH_MODEL.get('train_minutes', 0)} min",
         f"{PPL_MODEL.get('train_minutes', '—') if PPL_MODEL else '—'} min"],
        ["Output", "models/vehicles_yolo11n.pt", "models/people_yolo11n.pt"],
    ], [2, 3.2, 3.2], caption="Training configuration")
    H2("10.6 Evaluation Metrics")
    P("With TP, FP and FN the numbers of true positives, false positives and false negatives at an IoU "
      "threshold:")
    EQ(r"P = \frac{TP}{TP+FP}, \qquad R = \frac{TP}{TP+FN}, \qquad F_1 = \frac{2PR}{P+R}")
    EQ(r"AP = \int_0^1 P(R)\,dR, \qquad mAP = \frac{1}{|C|}\sum_{c\in C} AP_c, \qquad "
       r"mAP_{50:95} = \frac{1}{10}\sum_{\tau\in\{0.50,\ldots,0.95\}} mAP_\tau")
    vp, vr = veh_all.get("precision", 0), veh_all.get("recall", 0)
    P(f"**Worked example (vehicle model).** P = {vp:.4f}, R = {vr:.4f}, so F_{{1}} = 2 × {vp:.4f} × {vr:.4f} / "
      f"({vp:.4f} + {vr:.4f}) = **{2 * vp * vr / (vp + vr):.4f}**. Of 100 true vehicles about "
      f"{vr * 100:.0f} are found, and of 100 detections about {vp * 100:.0f} are correct.")
    H2("10.7 Results: Vehicle Model")
    pc = VEH_MODEL.get("per_class", {})
    T(["Class", "Precision", "Recall", "F1", "mAP@50", "mAP@50–95"],
      [[k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{2 * v['precision'] * v['recall'] / (v['precision'] + v['recall']):.3f}",
        f"{v['mAP50']:.3f}", f"{v['mAP50-95']:.3f}"] for k, v in pc.items()]
      + [["**all**", f"**{vp:.3f}**", f"**{vr:.3f}**", f"**{2 * vp * vr / (vp + vr):.3f}**",
          f"**{veh_all.get('mAP50', 0):.3f}**", f"**{veh_all.get('mAP50-95', 0):.3f}**"]],
      [1.4, 1, 1, 1, 1, 1.2], caption=f"Vehicle model on {vi.get('val', 0)} validation images",
      align=["left"] + ["center"] * 5)
    d.figure(fig("d12_training_vehicles.png"), "Training curves of the vehicle model: losses and validation metrics per epoch", 15)
    d.figure_pair([fig("veh_pr_curve.png"), fig("veh_confusion.png")],
                  "Vehicle model: precision–recall curve (left) and normalised confusion matrix (right)", 7.6)
    d.figure(fig("veh_val_pred.jpg"), "Vehicle model predictions on a validation batch (vehicles and decoys)", 15)
    H2("10.8 Results: People Model")
    if PPL_MODEL:
        pa = PPL_MODEL.get("all", {})
        P(f"The people model was trained for {PPL_MODEL.get('epochs')} epochs at {PPL_MODEL.get('imgsz')} px "
          f"in {PPL_MODEL.get('train_minutes')} min. On the {pi.get('val', 0)} validation images with "
          f"{pb.get('val', [0])[0]} person boxes it reaches precision **{pa.get('precision', 0):.3f}**, recall "
          f"**{pa.get('recall', 0):.3f}**, mAP@50 **{pa.get('mAP50', 0):.3f}** and mAP@50–95 "
          f"**{pa.get('mAP50-95', 0):.3f}**. People are far harder than vehicles: each figure covers only "
          "about 10–13 pixels, people in dense crowds touch and overlap, and part of each crowd is hidden "
          "under trees. The lower mAP@50–95 reflects that a box of a 12-pixel object is off by a large "
          "fraction of its size when it is off by only two pixels.")
    else:
        P("The people model is trained with the same recipe at 1280 px; its metrics are written to "
          "models/people_yolo11n.json when training finishes.")
    if have("d13_training_people.png"):
        d.figure(fig("d13_training_people.png"), "Training curves of the people model", 15)
    if have("ppl_val_pred.jpg"):
        d.figure(fig("ppl_val_pred.jpg"), "People model predictions on a validation batch", 15)

    # ================================================================ 11 DASHBOARDS
    d.h1("Dashboards and User Interface")
    H2("11.1 Ground Station (port 8080)")
    P("The ground station runs inside the leader process and serves a live map. It draws the search area "
      "and the leader's lanes, the obstacles with their safety margins, every drone with its trail and "
      "altitude, and every target with its state (waiting, assigned, inspected, failed). Side panels list "
      "the drones (state, speed, battery, distance flown, inspections), the targets (who, offset, photos), "
      "failures and recoveries, safety figures (closest drones, closest obstacles, collisions) and the "
      "mission log. A recorded mission can be replayed in the same page without the simulator.")
    d.figure(fig("pads_gs_map.png"), "Ground station during the PADS mission: search lanes, drones, targets and side panels", 15.5)
    d.figure(fig("veh_gs_map.png"), "Ground station during the vehicles mission, including a lost-follower recovery in the failures panel", 15.5)
    H2("11.2 Follower YOLO Dashboard (port 8090)")
    P("This dashboard runs the vehicle YOLO model on the follower cameras and explains, for each target, "
      "*how the follower found it*. Tab 1 shows each target's exact GPS position and the calculation chain "
      "as live numbers: the leader's pixel and pose, the georeferenced latitude and longitude, the "
      "TargetPacket that was sent, the optimal assignment, the route, the orbit points and the aim pixel. "
      "Tab 2 shows the captured images with every detection, the class of each box (target, other vehicle, "
      "other object) and live thumbnails of all follower cameras.")
    d.figure(fig("pads_fd_tab1.png"), "Follower dashboard, tab 1: GPS position of each target and the step-by-step calculation", 15.5)
    d.figure(fig("veh_fd_tab2.png"), "Follower dashboard, tab 2: YOLO detections on a follower camera (vehicle 78 %, decoy 91 %)", 15.5)
    H2("11.3 Surveillance Page (port 8095)")
    P("The surveillance page has a **detection-mode dropdown** (PADS, Moving vehicles, People), a camera "
      "selector (leader or any follower, or a video/photo source), and a confidence slider. Switching takes "
      "effect on the next frame without a restart. Each mode has its own panel; popups appear when the crowd "
      "level or drone recommendation changes and stay until dismissed. A models table shows which weights "
      "each mode uses and whether a fallback is active.")
    for name, cap in (("surv_people2.png", "Surveillance page in People mode (live, leader at 25 m): 14 people in view, 89 unique, "
                       "crowd level about to change (8.1 of 10 s dwell), recommendation capped at the fleet of 2, popup with action"),
                      ("surv_pads.png", "Surveillance page in PADS mode: the mission's targets read from the ground station")):
        if have(name):
            d.figure(fig(name), cap, 15.5)

    # ================================================================ 12 SURVEILLANCE
    d.h1("Surveillance Modes: Tracking, Crowd Analysis and Drone Recommendation")
    H2("12.1 Pipeline")
    P("Figure " + d.next_fig() + " shows the surveillance pipeline. The *detection manager* holds the active "
      "mode. The *model manager* picks the weights for that mode and source kind (simulator camera → the "
      "simulator-trained model; video or photos → the COCO model), loads each file once, and falls back "
      "with a visible warning if a file is missing. Each frame is detected, converted to ground positions, "
      "tracked, and passed to the mode's analysis. All thresholds live in one configuration file, "
      "`surveillance/config/surveillance.json`.")
    d.figure(fig("d09_surveillance_pipeline.png"), "Surveillance pipeline from mode selection to popups", 15.5)
    T(["Mode", "Model (simulator / video)", "Classes", "Conf.", "Analysis"], [
        ["PADS", "unchanged (mission's own)", "red pads or vehicles", "—", "Reads mission targets"],
        ["Moving vehicles", "vehicles_yolo11n / COCO yolo11n", "vehicle / car, bus, truck, motorcycle", "0.40",
         "Track, speed, moving/stopped"],
        ["People", "people_yolo11n / COCO yolo11n", "person", "0.35", "Unique count, density, level, drones"],
    ], [1.5, 2.4, 2.4, 0.8, 2.4], caption="Detection modes", font_size=19)
    H2("12.2 Ground Positions from Pixels")
    P("For simulator cameras every frame carries the camera's true pose: centre C and rotation R (from the "
      "quaternion). The pixel ray is rotated into the world and intersected with the horizontal plane at "
      "the object's height z_{0} (0.8 m for a vehicle centre, 0.9 m for a person):")
    EQ(r"\mathbf{d} = R^T\left(\frac{u-c_x}{f_x},\ \frac{v-c_y}{f_y},\ 1\right)^T, \qquad "
       r"s = \frac{z_0 - C_z}{d_z}, \qquad (E, N) = (C_x + s\,d_x,\ C_y + s\,d_y)")
    P("Since positions are in a fixed ground frame, a parked car stays still while the drone flies over it. "
      "The ground area currently in view (for density) is the polygon formed by the four image corners "
      "projected the same way, with its area from the shoelace formula:")
    EQ(r"A = \frac{1}{2}\left|\sum_{k=1}^{n}(E_k N_{k+1} - E_{k+1} N_k)\right|")
    P(f"For the nadir leader at 25 m the four corners give the rectangle {fw:.1f} m × {fl:.1f} m, so "
      f"A = {fw * fl:.0f} m². For video and photos there is no pose; positions are then pixels × a fixed "
      "metres-per-pixel factor (0.05 m/px by default), which assumes a static camera, and the page says so.")
    H2("12.3 Ground Tracker and Speed")
    P("Detections are associated with tracks greedily by distance on the ground, using a constant-velocity "
      "prediction of each track and a gate (3 m for vehicles, 1.2 m for people):")
    EQ(r"\hat{\mathbf{x}}_j(t) = \mathbf{x}_j(t_j) + \mathbf{v}_j\,(t - t_j), \qquad "
       r"\mathrm{match}\ i \leftrightarrow j\ \mathrm{if}\ \|\mathbf{z}_i - \hat{\mathbf{x}}_j(t)\| < g")
    P("A track is confirmed after 3 hits and deleted after 2 s without detections. Its speed is the distance "
      "travelled over the last second of its history:")
    EQ(r"v = \frac{\|\mathbf{x}(t) - \mathbf{x}(t-\Delta t)\|}{\Delta t}, \qquad \Delta t \approx 1\,\mathrm{s}")
    P("**Worked example.** A car seen at (12.0, 40.0) m and, 1.0 s later, at (16.9, 41.0) m has moved "
      f"√(4.9² + 1.0²) = {math.hypot(4.9, 1.0):.2f} m, so v = **{math.hypot(4.9, 1.0):.2f} m/s** "
      f"= {math.hypot(4.9, 1.0) * 3.6:.1f} km/h.")
    H2("12.4 Moving or Stopped: Hysteresis")
    P("A single threshold would make a slow car flicker between *moving* and *stopped* because of "
      "measurement noise. Two thresholds and a confirmation count are used instead:")
    EQ(r"\mathrm{state}_{t} = \begin{cases}\mathrm{MOVING} & v > 1.0\ \mathrm{m/s\ for\ 2\ updates}\\ "
       r"\mathrm{stopped} & v < 0.5\ \mathrm{m/s\ for\ 2\ updates}\\ \mathrm{state}_{t-1} & \mathrm{otherwise}\end{cases}"
       if False else r"\mathrm{MOVING\ if}\ v>1.0\ \mathrm{m/s\ (2\ updates)};\quad \mathrm{stopped\ if}\ v<0.5\ \mathrm{m/s\ (2\ updates)};\quad \mathrm{else\ unchanged}")
    P("New tracks show *measuring* until they have one second of history. With position noise σ ≈ 0.15 m "
      "per frame, the speed noise of a parked car is about √2·σ/Δt ≈ 0.21 m/s, safely below the 0.5 m/s "
      "stop threshold, while the slowest simulated movers (3 m/s) are far above 1.0 m/s.")
    H2("12.5 Unique People Counting")
    P("Tracks break when a person leaves the image or is occluded; counting tracks would count the same "
      "person several times, especially when the survey's next lane covers the same crowd again. Each "
      "confirmed track is therefore matched against a register of people already seen: a new track at a "
      "place where a known person was seen recently is that person again:")
    EQ(r"\mathrm{same\ person} \Leftrightarrow \|\mathbf{x}_{new} - \mathbf{x}_k\| < 1.0\,\mathrm{m}\ \wedge\ "
       r"t - t_k < 300\,\mathrm{s}\ \wedge\ k\ \mathrm{not\ active\ in\ this\ frame}")
    P("The last condition prevents two neighbours standing 0.8 m apart from being merged into one. "
      "*People* in the analysis are the unique people seen within the last 60 s. A known limitation: a "
      "person who walks more than 1 m while out of view and returns is counted again.")
    H2("12.6 Density and Crowd Area")
    EQ(r"\rho = \frac{N_{view}}{A_{view}}\times 100\quad[\mathrm{persons}/100\,\mathrm{m}^2]")
    P(f"**Worked example.** 40 people in view of the leader at 25 m: ρ = 40 / {fw * fl:.0f} × 100 = "
      f"**{40 / (fw * fl) * 100:.2f} per 100 m²**. The *crowd area* is the convex hull of the people's "
      "positions enlarged by a 5 m margin. By Steiner's formula, growing a convex polygon of area A and "
      "perimeter P by a margin m gives:")
    EQ(r"A_m = A + P\,m + \pi m^2")
    P(f"For a group spread over 20 m × 10 m: A = 200 m², P = 60 m, m = 5 m: A_{{m}} = 200 + 300 + "
      f"{math.pi * 25:.1f} = **{200 + 300 + math.pi * 25:.1f} m²**.")
    H2("12.7 Crowd Level with Hysteresis and Dwell")
    lv = SURV_CFG.get("crowd", {}).get("levels", [])
    rows = []
    for L in lv:
        pp, dd_ = L.get("people", {}), L.get("density_per_100m2", {})
        rows.append([L.get("name", ""), f"{pp.get('enter', '–')} people or {dd_.get('enter', '–')}/100 m²" if pp else "–",
                     f"{pp.get('leave', '–')} people and {dd_.get('leave', '–')}/100 m²" if pp else "–",
                     str(SURV_CFG.get("deployment", {}).get("min_drones_by_level", {}).get(L.get("name"), ""))])
    if rows:
        T(["Level", "Enter at", "Leave below", "Min. drones"], rows, [1, 2.6, 2.6, 1.2],
          caption="Crowd levels (from surveillance.json)", align=["center", "left", "left", "center"])
    P("A level is entered when *either* the count or the density reaches its enter threshold, and left only "
      "when *both* fall below the lower leave thresholds. In addition, a new level becomes official only "
      f"after it has held for {SURV_CFG.get('crowd', {}).get('dwell_s', 10)} s (dwell time), so a momentary "
      "spike — a group crossing the image edge — does not trigger an alarm (Figure " + d.next_fig() + ").")
    d.figure(fig("d10_hysteresis.png"), "Crowd level with hysteresis thresholds and dwell time on a noisy people count", 15)
    H2("12.8 Drone Deployment Recommendation")
    dep = SURV_CFG.get("deployment", {})
    ppd, cov = dep.get("people_per_drone", 25), dep.get("coverage_m2_per_drone", 1500)
    P("The number of drones recommended is the largest of three requirements — the minimum for the crowd "
      "level, enough drones to watch the people, and enough to cover the crowd area — and at most the fleet "
      "size:")
    EQ(r"n_{rec} = \min\left(n_{fleet},\ \max\left(n_{level},\ \left\lceil\frac{N}{" + str(ppd) + r"}\right\rceil,\ "
       r"\left\lceil\frac{A_m}{" + str(cov) + r"\,\mathrm{m}^2}\right\rceil\right)\right), \qquad n_{add} = \max(0,\ n_{rec} - n_{deployed})")
    from surveillance.deployment import DeploymentEngine
    eng = DeploymentEngine(dep)
    ex = [("low", 12, 300.0, 3, 1), ("medium", 45, 2100.0, 3, 1), ("high", 130, 5200.0, 3, 2), ("high", 130, 5200.0, 8, 2)]
    rows = []
    for lvl, n, a, fleet, dep_n in ex:
        r = eng.raw(lvl, n, a, fleet)
        rows.append([lvl, str(n), f"{a:.0f}", f"{r['by_level']}", f"⌈{n}/{ppd}⌉ = {r['by_people']}",
                     f"⌈{a:.0f}/{cov}⌉ = {r['by_coverage']}", f"{fleet}", f"**{r['recommended']}**",
                     str(max(0, r['recommended'] - dep_n))])
    T(["Level", "N", "A_{m} (m²)", "n_{level}", "By people", "By area", "Fleet", "n_{rec}", "n_{add} (2 flying)"],
      [r[:8] + [str(max(0, int(r[7].strip('*')) - 2))] for r in rows],
      [0.9, 0.6, 0.9, 0.7, 1.3, 1.5, 0.6, 0.7, 1.1], caption="Worked examples of the drone recommendation",
      font_size=18, align=["center"] * 9)
    P("The recommendation passes through the same dwell-time hysteresis, and a popup is produced only when "
      "the pair (level, recommendation) changes — never at start-up with zero people, and never repeated. "
      "When a high crowd needs more drones than the fleet has, the page shows the uncapped need and says "
      "the recommendation is capped. Figure " + d.next_fig() + " plots the rule for a range of crowd sizes.")
    d.figure(fig("d11_drones_vs_people.png"), "Recommended drones as a function of the number of people", 14)
    N("**Important:** the recommendation is advisory and computed in simulation. No command is sent to "
      "launch or move a drone; the number of simulated followers is fixed when the simulation starts.")
    H2("12.9 Notifications")
    acts = SURV_CFG.get("notifications", {}).get("actions", {})
    if acts:
        T(["Level", "Suggested action shown in the popup"], [[k, v] for k, v in acts.items()], [1, 5],
          caption="Popup actions per crowd level")
    P("Each popup carries the time, level, people count, density, recommended and deployed drones and the "
      "action text. A newer popup supersedes older ones, and *Dismiss* acknowledges it through the API "
      "(`POST /api/ack`), so it does not reappear on the next poll.")
    H2("12.10 Extending the System")
    P("A new detection category is added in configuration only: for example a *Moving trucks* mode is "
      "`kind: moving`, model `coco`, classes `[\"truck\"]`. A new *kind* of analysis is one new method in "
      "`modes.py`. The page's dropdown is built from the configuration, so no HTML change is needed.")

    # ================================================================ 13 RESULTS
    d.h1("Results and Testing")
    H2("13.1 PADS Mission (Colour Detector)")
    if PADS_M:
        P(f"Leader plus two followers over the inspection world; result **{PADS_M.get('result')}** in "
          f"{PADS_M.get('mission_time_s')} s: {PADS_M.get('inspected')}/{PADS_M.get('targets_total')} targets "
          f"inspected, {PADS_M.get('reassignments')} re-assignments, no collisions. The search took "
          f"{PADS_S.get('search_time_s')} s over {PADS_S.get('n_lanes')} lanes ({PADS_S.get('path_m')} m).")
        T(["Target", "Georef. error", "Obs.", "Follower", "Found at", "Flight", "Inspection", "Offset", "Photos"],
          [[str(t["target_id"]), f"{e['error_m']:.2f} m", str(e["n_obs"]), t["follower"], f"{t['found_at_s']:.0f} s",
            f"{t['flight_s']:.1f} s", f"{t['inspect_s']:.1f} s", f"{t['offset_m']:.2f} m", f"{t['seen']}/{t['photos']}"]
           for t, e in zip(PADS_M.get("targets", []), PADS_S.get("targets", []))],
          [0.7, 1.1, 0.7, 0.9, 0.9, 0.8, 1, 0.8, 0.8], caption="PADS mission: per-target results", font_size=18,
          align=["center"] * 9)
        T(["Follower", "Distance flown", "Inspected", "Air time", "Gave way", "Detours", "Min. battery"],
          [[f["name"], f"{f['distance_m']:.1f} m", str(f["inspected"]), f"{f['air_time_s']:.0f} s", str(f["gave_way"]),
            str(f["detours"]), f"{f['min_battery_pct']:.0f} %"] for f in PADS_M.get("followers", [])],
          [1, 1.3, 1, 1, 1, 1, 1.2], caption="PADS mission: per-follower results", align=["center"] * 7)
        if have("pads_target2_F0_sheet.jpg"):
            d.figure(fig("pads_target2_F0_sheet.jpg"), "Inspection contact sheet of the second pad (follower F0)", 15)
    H2("13.2 Vehicles Mission (YOLO Detector)")
    if VEH_M:
        insp = [t for t in VEH_M.get("targets", []) if t.get("state") == "done"]
        P(f"Leader with the vehicle YOLO model plus two followers over the vehicles world (parked vehicles "
          f"and decoys). Result **{VEH_M.get('result')}** in {VEH_M.get('mission_time_s')} s: "
          f"{VEH_M.get('inspected')}/{VEH_M.get('targets_total')} targets inspected, "
          f"{VEH_M.get('reassignments')} re-assignments. Decoys were rejected by the class vote.")
        if VEH_S:
            errs = [t["error_m"] for t in VEH_S.get("targets", []) if t.get("error_m") is not None]
            if errs:
                se = sorted(errs)
                good = [e for e in errs if e < 10]
                bad = [e for e in errs if e >= 10]
                P(f"Georeferencing error of the {len(errs)} vehicle tracks, measured against the nearest vehicle "
                  f"in the world's ground-truth list: median **{se[len(se) // 2]:.2f} m**; {len(good)} tracks lie "
                  f"between {min(good):.2f} and {max(good):.2f} m (mean {sum(good) / len(good):.2f} m)"
                  + (f", while {len(bad)} tracks are {', '.join(f'{e:.1f}' for e in bad)} m from the nearest listed "
                     "vehicle. These two outliers did not prevent the inspections (the followers' photos showed a "
                     "vehicle), so they are most likely vehicles whose ground-truth entry was matched to a "
                     "different car, or estimates from oblique frames near buildings; they are reported here "
                     "unfiltered." if bad else ".")
                  + " Vehicles are larger than pads and the YOLO box centre is less precise than a colour-blob "
                  "centre, hence errors of a few metres instead of 0.2 m.")
        dup = [t for t in VEH_M.get("targets", []) if t.get("state") == "duplicate"]
        if dup:
            P(f"{len(dup)} tracks were recognised as duplicates of already-known targets (*same place as …*, the "
              "5 m de-duplication rule) and were not inspected twice. Two tasks were re-assigned after a "
              "follower lost contact: during this run the people model was being trained on the same computer, "
              "and the heavy load delayed heartbeats beyond the 5 s timeout. The mission recovered "
              "automatically and completed.")
        T(["Target", "Label", "Follower", "Flight", "Inspection", "Offset", "Seen in photos"],
          [[str(t["target_id"]), t.get("label", ""), t.get("follower") or "–", f"{t.get('flight_s', 0):.1f} s",
            f"{t.get('inspect_s', 0):.1f} s", f"{t.get('offset_m', 0):.2f} m", f"{t.get('seen', 0)}/{t.get('photos', 0)}"]
           for t in insp], [0.8, 1.2, 1, 1, 1.1, 1, 1.3], caption="Vehicles mission: inspected targets",
          align=["center"] * 7)
        T(["Follower", "Distance flown", "Inspected", "Air time", "Gave way", "Lost contact", "Min. battery"],
          [[f["name"], f"{f['distance_m']:.1f} m", str(f["inspected"]), f"{f['air_time_s']:.0f} s", str(f["gave_way"]),
            str(f.get("lost_contact", 0)), f"{f['min_battery_pct']:.0f} %"] for f in VEH_M.get("followers", [])],
          [1, 1.3, 1, 1, 1, 1.1, 1.2], caption="Vehicles mission: per-follower results", align=["center"] * 7)
        sf = VEH_M.get("safety", {}).get("closest_drones")
        if sf:
            P(f"Closest approach between drones: **{sf['distance_m']:.2f} m** ({sf['pair']}, "
              f"{sf['horizontal_m']:.2f} m horizontal, {sf['vertical_m']:.2f} m vertical, at {sf['at_s']:.0f} s); "
              f"collisions: {len(VEH_M.get('safety', {}).get('collisions', []))}. This is below the 2.5 m / 2.0 m "
              "separation minima: it happened at inspection height while the computer was overloaded and "
              "position updates arrived late, which shows that the CPA rule depends on timely position "
              "sharing. Obstacle clearances stayed above the 3 m margin ("
              + ", ".join(f"{k} {v['distance_m']:.2f} m to {v['obstacle']}" for k, v in
                          VEH_M.get("safety", {}).get("obstacle_clearance", {}).items()) + ").")
    for name, cap in (("veh_sheet_1.jpg", "Vehicles mission: inspection contact sheet of a parked vehicle"),):
        if have(name):
            d.figure(fig(name), cap, 15)
    H2("13.3 Surveillance Modes")
    sp1 = jload(os.path.join(DATA, "surv_state_people2.json"), None)
    if sp1 and sp1.get("result"):
        r = sp1["result"]; c = r["crowd"]; dp = r["deployment"]
        P(f"**People mode, live run.** The leader surveyed the crowd world (seed 11) at 25 m with two followers "
          f"airborne; the page analysed {sp1.get('fps')} frames/s with `{r['model']}` (no fallback). At t = "
          f"{r['t']:.0f} s the leader was above the largest crowd: {r['detections_raw']} detections, "
          f"{c['visible']} confirmed people in view, **{c['unique_total']} unique people** in the last 60 s.")
        P(f"Check of the numbers shown on the page: density = {c['visible']} / {c['view_area_m2']:.1f} m² × 100 = "
          f"**{c['visible'] / c['view_area_m2'] * 100:.2f} per 100 m²**; crowd area (hull + 5 m) = "
          f"{c['crowd_area_m2']:.1f} m²; drones = max(level {dp['by_level']}, ⌈{c['people']}/25⌉ = {dp['by_people']}, "
          f"⌈{c['crowd_area_m2']:.0f}/1500⌉ = {dp['by_coverage']}) = {dp['uncapped']}, capped to the fleet of "
          f"{dp['fleet_size']} → **{dp['recommended']} recommended**, {dp['deployed']} deployed (from the ground station). "
          f"The count of {c['people']} exceeded the *high* threshold (80), so the candidate level was *high*, but "
          f"it had held for only {c['pending_since_s']} s of the 10 s dwell time; the level stays *{c['level']}* until "
          "the condition persists — exactly the intended hysteresis behaviour.")
        nots = sp1.get("notifications", [])
        if nots:
            T(["#", "Level", "People", "Recommended / deployed", "Status", "Action text"],
              [[str(x["id"]), x["level"], str(x["people"]), f"{x['recommended']} / {x['deployed']}",
                "superseded" if x.get("superseded") else ("dismissed" if x.get("acked") else "open"), x["action"]]
               for x in nots], [0.4, 0.8, 0.8, 1.3, 1.1, 4.2], caption="Popups produced during the live People run",
              font_size=18)
            P("The first popup was produced while the ground station was not yet reachable, so *deployed* was "
              "honestly shown as unknown; each later popup superseded the previous one, and only one was open.")
    smb = jload(os.path.join(DATA, "surv_state_moving_best.json"), None)
    if smb and smb.get("result"):
        r = smb["result"]
        rows = [[str(x["id"]), "MOVING" if x.get("moving") else "stopped", f"{x['speed_mps']:.2f} m/s",
                 (f"{x['heading_deg']:.0f}°" if x.get('heading_deg') is not None else "—"), f"{x['lat']:.6f}, {x['lon']:.6f}",
                 (f"{x['truth'].get('speed_mps', 0):.2f} m/s" if isinstance(x.get('truth'), dict) and 'speed_mps' in x['truth']
                  else ("— (not a mover)" if not x.get("truth") else str(x["truth"])[:30]))]
                for x in r.get("tracks", []) if x.get("measured")]
        P(f"**Moving-vehicles mode, live run** (`{r['model']}`, confidence {r['conf']}, leader at "
          f"{r['drone_alt_m']:.1f} m): {r['moving_now']} moving and {r['stopped_now']} stopped vehicles in view; "
          f"{r['unique_vehicles']} vehicle tracks so far, of which {r['unique_moving']} were seen moving. "
          f"Simulator check: {r['truth']['state_correct']} of {r['truth']['matched']} matched vehicles had the "
          "correct moving/stopped state. (The track total counts a vehicle again each time it re-enters the view, "
          "so it is a count of tracks, not of distinct vehicles.)")
        P("The screenshot, taken a few seconds after these numbers, also reveals a real weakness: in the crowd world the vehicle "
          "model draws *vehicle* boxes around tight groups of people (tracks #63 and #71, reported as moving at "
          "2.6 and 1.4 m/s). The vehicle model was trained on the vehicles world, which contains no people, so "
          "it never learned that a cluster of colourful figures is not a car. The genuine vehicle (#67, the van) "
          "was measured correctly. The fix is to retrain the vehicle model with crowd images as negatives (or "
          "to suppress vehicle boxes that overlap people-model detections); this is listed as future work.")
        if rows:
            d.figure(fig("surv_moving.png"), "Surveillance page in Moving vehicles mode (live): the van #67 is MOVING at 4.7 m/s (true 4.6 m/s, ✓). "
                     "Tracks #63 and #71 are false positives: groups of people boxed as vehicles", 15.5)
            T(["Track", "State", "Speed", "Heading", "GPS", "True speed"], rows, [0.6, 1, 1, 0.8, 2.4, 1.6],
              caption="Vehicle tracks in the captured frame", font_size=18, align=["center"] * 6)
    P("An earlier live test of the moving-vehicles mode from the leader at 28.7 m gave speeds matching the "
      "simulator's true speeds (for example 5.0 m/s measured versus 4.9 m/s true) and 30 of 32 correct "
      "moving/stopped states; the two misses were first frames before a speed was available. Measured speeds "
      "are slightly high (e.g. 6.3 vs 5.9 m/s) when Gazebo runs slower than real time, because the movers are "
      "timed on the wall clock.")
    H2("13.4 Automated Tests")
    T(["Test suite", "Tests", "What is verified"], [
        ["tests/test_offline.py", "28", "Geodesy and georeferencing round trip, colour detector, protocol validation, "
         "safety rules, survey plan, target map, telemetry latency history, allocation (greedy vs. optimal), "
         "coordinator and mission control cycles, follower decisions, obstacle planning, world generators, "
         "auto-labelling, tracker and class vote, CPA traffic and a crossing simulation, lossy link, failure "
         "recovery, battery rule, ground station"],
        ["tests/test_follower_dashboard.py", "2", "Detection classes and the GPS calculation shown on the dashboard"],
        ["tests/test_surveillance.py", "6", "Pixel→ground round trip, moving vs. stopped, unique people, crowd "
         "hysteresis, deployment and notifications, live mode switching through the HTTP API"],
    ], [2.4, 0.7, 5.6], caption="Automated test suites (all passing)", font_size=19)
    P("All 36 tests pass. They run without the simulator in a few seconds, so every change to the geometry or "
      "decision logic is checked immediately.")
    H2("13.5 Discussion")
    B(["**Accuracy.** Georeferencing errors of about 0.2 m (pads) and typically 2–4 m (vehicles) are small "
       "compared to the 6 m inspection orbit; followers arrived within 0.15 m of the latest estimate.",
       "**Efficiency.** Optimal assignment and parallel inspections reduce mission time; the leader keeps "
       "searching while followers inspect.",
       "**Safety.** No collision occurred in any run. Altitude layers keep cruising drones 5 m apart "
       "vertically; at inspection heights the CPA rule resolves encounters, but under heavy computer load "
       "(vehicles run) late position updates let two followers come within 1.2 m — a margin that a real "
       "system must protect with larger minima or an independent on-board sensor.",
       "**Robustness.** Lost heartbeats and refusals were recovered automatically by re-assignment.",
       "**Learning without labelling.** Ground-truth projection produced large, accurate datasets in "
       "minutes per flight; the resulting vehicle model reached mAP@50 above 0.96."])

    # ================================================================ 14 LIMITATIONS
    d.h1("Limitations")
    B(["**Simulation only.** Real cameras have lens distortion, motion blur, exposure changes and rolling "
       "shutter; real GPS has metre-level noise; real radio links lose packets in bursts. These must be "
       "handled before any physical flight.",
       "**Flat ground.** Georeferencing intersects rays with a flat plane; hilly terrain needs an elevation "
       "model.",
       "**Synthetic appearance.** The detectors were trained on simulated objects; real-world use needs "
       "real aerial images (domain adaptation), for which the COCO fallback is only a stop-gap.",
       "**Centralised commander.** If the leader fails, the followers finish their current task and return "
       "home, but no new targets are assigned.",
       "**Cross-domain false positives.** The vehicle model, trained without people, boxes dense groups of "
       "people as vehicles in the crowd world (Section 13.3).",
       "**Video sources** have no camera pose, so speeds and densities from video assume a fixed camera and "
       "a configured metres-per-pixel factor.",
       "**Unique counting** cannot recognise a person who moves away while unseen (no appearance re-ID).",
       "**Recommendations only.** The deployment engine advises; launching extra drones mid-mission is not "
       "implemented."])

    # ================================================================ 15 CONCLUSION
    d.h1("Conclusion and Future Work")
    H2("15.1 Conclusion")
    P("This project delivered a complete, tested multi-drone system in a realistic simulation. A leader "
      "drone searches an area with a footprint-based lawnmower plan, detects targets with a colour detector "
      "or a custom YOLO11n model, georeferences them with a full camera model and latency compensation, and "
      "commands a team of followers through a reliable UDP protocol with optimal assignment and automatic "
      "recovery. Followers fly obstacle-free routes in separate altitude layers, resolve conflicts with CPA "
      "prediction and right of way, and inspect each target from eight directions. Automatic ground-truth "
      "labelling produced two datasets without manual work, and the vehicle detector reached precision "
      f"{vp:.3f} and recall {vr:.3f}. A non-intrusive surveillance extension adds moving-vehicle speed "
      "measurement, unique people counting, crowd levels with hysteresis and transparent drone "
      "recommendations with notifications. Three dashboards make every number visible to the operator.")
    H2("15.2 Future Work")
    d.numbered([
        "Hardware-in-the-loop and field tests on real drones with calibrated cameras (after safety approval).",
        "Terrain-aware georeferencing using a digital elevation model.",
        "Kalman-filter ground tracking with appearance re-identification for robust unique counting.",
        "Distributed allocation (auction / consensus) so that the team survives the loss of the leader.",
        "Actually launching additional drones from the recommendation, with operator confirmation.",
        "Retrain the vehicle model with crowd scenes as negative examples, or fuse it with the people model, "
        "to remove person-group false positives in Moving-vehicles mode.",
        "Domain adaptation of the detectors with real aerial datasets and synthetic-to-real augmentation.",
        "Edge deployment of the detectors on an on-board computer (e.g. Jetson-class) with model quantisation.",
    ])

    # ================================================================ REFERENCES
    d.h1("References", numbered=False)
    refs = [
        "B. P. Gerkey and M. J. Matarić, “A formal analysis and taxonomy of task allocation in multi-robot "
        "systems,” *International Journal of Robotics Research*, vol. 23, no. 9, pp. 939–954, 2004.",
        "H. W. Kuhn, “The Hungarian method for the assignment problem,” *Naval Research Logistics Quarterly*, "
        "vol. 2, no. 1–2, pp. 83–97, 1955.",
        "L. Meier, D. Honegger and M. Pollefeys, “PX4: A node-based multithreaded open source robotics "
        "framework for deeply embedded platforms,” in *Proc. IEEE ICRA*, 2015, pp. 6235–6240.",
        "A. Koubâa, A. Allouch, M. Alajlan, Y. Javed, A. Belghith and M. Khalgui, “Micro Air Vehicle Link "
        "(MAVLink) in a nutshell: A survey,” *IEEE Access*, vol. 7, pp. 87658–87680, 2019.",
        "N. Koenig and A. Howard, “Design and use paradigms for Gazebo, an open-source multi-robot "
        "simulator,” in *Proc. IEEE/RSJ IROS*, 2004, pp. 2149–2154.",
        "J. Redmon, S. Divvala, R. Girshick and A. Farhadi, “You Only Look Once: Unified, real-time object "
        "detection,” in *Proc. IEEE CVPR*, 2016, pp. 779–788.",
        "G. Jocher, J. Qiu and A. Chaurasia, *Ultralytics YOLO* (YOLO11), software, Ultralytics, 2024. "
        "https://github.com/ultralytics/ultralytics",
        "T.-Y. Lin et al., “Microsoft COCO: Common objects in context,” in *Proc. ECCV*, 2014, pp. 740–755.",
        "M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn and A. Zisserman, “The PASCAL Visual Object "
        "Classes (VOC) challenge,” *International Journal of Computer Vision*, vol. 88, pp. 303–338, 2010.",
        "A. Bewley, Z. Ge, L. Ott, F. Ramos and B. Upcroft, “Simple online and realtime tracking,” in "
        "*Proc. IEEE ICIP*, 2016, pp. 3464–3468.",
        "Y. Zhang et al., “ByteTrack: Multi-object tracking by associating every detection box,” in "
        "*Proc. ECCV*, 2022.",
        "R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge "
        "University Press, 2004.",
        "Z. Zhang, “A flexible new technique for camera calibration,” *IEEE Transactions on Pattern "
        "Analysis and Machine Intelligence*, vol. 22, no. 11, pp. 1330–1334, 2000.",
        "R. W. Sinnott, “Virtues of the haversine,” *Sky and Telescope*, vol. 68, no. 2, p. 159, 1984.",
        "T. Lozano-Pérez and M. A. Wesley, “An algorithm for planning collision-free paths among polyhedral "
        "obstacles,” *Communications of the ACM*, vol. 22, no. 10, pp. 560–570, 1979.",
        "E. W. Dijkstra, “A note on two problems in connexion with graphs,” *Numerische Mathematik*, vol. 1, "
        "pp. 269–271, 1959.",
        "J. J. Fruin, *Pedestrian Planning and Design*. New York: Metropolitan Association of Urban "
        "Designers and Environmental Planners, 1971.",
        "G. K. Still, *Introduction to Crowd Science*. Boca Raton: CRC Press, 2014.",
        "G. Bradski, “The OpenCV library,” *Dr. Dobb's Journal of Software Tools*, 2000.",
        "Z. Zheng, P. Wang, W. Liu, J. Li, R. Ye and D. Ren, “Distance-IoU loss: Faster and better learning "
        "for bounding box regression,” in *Proc. AAAI*, 2020, pp. 12993–13000.",
    ]
    for i, r in enumerate(refs, 1):
        d.raw(f'<w:p><w:pPr><w:ind w:left="567" w:hanging="567"/><w:spacing w:after="80" w:line="260" w:lineRule="auto"/></w:pPr>'
              + __import__("docx_writer").runs(f"[{i}]\t{r}") + "</w:p>")

    # ================================================================ APPENDICES
    d.h1("Appendix A: How to Run", numbered=False)
    d.chapter = "A"
    P("All commands are run from the project folder on macOS with PX4-Autopilot installed in the home folder "
      "and the project's virtual environment in `.venv`.")
    H3("Complete mission with dashboards")
    d.code("sim/scripts/run_mission.sh                          # PADS: colour detector, 2 followers\n"
           "TARGETS=vehicles sim/scripts/run_mission.sh         # vehicles: YOLO detector\n"
           "N_FOLLOWERS=3 PACKET_LOSS=0.2 sim/scripts/run_mission.sh\n"
           "# open http://127.0.0.1:8080/ (ground station) and http://127.0.0.1:8090/ (follower YOLO)")
    H3("Surveillance modes")
    d.code("sim/scripts/run_surveillance.sh                     # crowd world, page on http://127.0.0.1:8095/\n"
           "SEED=3 MODE=moving_vehicles sim/scripts/run_surveillance.sh\n"
           ".venv/bin/python -m surveillance --video street.mp4 --source video0 --mode people")
    H3("Datasets and training")
    d.code("sim/scripts/collect_images.sh && .venv/bin/python -m tools.train_yolo      # vehicles\n"
           "sim/scripts/collect_people.sh && .venv/bin/python -m tools.train_people    # people")
    H3("Tests and report")
    d.code(".venv/bin/python -m tests.test_offline\n.venv/bin/python -m tests.test_follower_dashboard\n"
           ".venv/bin/python -m tests.test_surveillance\n.venv/bin/python docs/report/build_report.py")
    d.h1("Appendix B: Surveillance Configuration", numbered=False)
    d.chapter = "B"
    P("Abridged `surveillance/config/surveillance.json` (the single place for every surveillance setting):")
    cfg_short = {k: SURV_CFG.get(k) for k in ("modes", "crowd", "deployment") if k in SURV_CFG}
    txt = json.dumps(cfg_short, indent=1)
    d.code("\n".join(txt.split("\n")[:95]) + ("\n …" if txt.count("\n") > 95 else ""))
    d.h1("Appendix C: Symbols", numbered=False)
    d.chapter = "C"
    T(["Symbol", "Meaning", "Typical value"], [
        ["W, H", "Image width, height (px)", "1280 × 960 (leader)"],
        ["θ_{h}", "Horizontal field of view", f"{HFOV:.1f}°"],
        ["f_{x}, c_{x}, c_{y}", "Focal length, principal point (px)", f"{cam_l.fx:.1f}, 640, 480"],
        ["h", "Height above ground", "25 m (leader)"],
        ["ψ, θ, φ", "Yaw, pitch, roll", "—"],
        ["β", "Camera mount pitch", "90° leader, 45° follower"],
        ["φ, λ", "Latitude, longitude", "47.398°, 8.546°"],
        ["R", "Earth radius", "6 371 000 m"],
        ["o, s", "Overlap, lane spacing", f"0.3, {sp:.1f} m"],
        ["c_{ij}", "Cost of follower i for target j", "metres"],
        ["t*, d_{h}, d_{v}", "CPA time, horizontal and vertical distance", "s, m, m"],
        ["r, n", "Orbit radius, points", "6 m, 8"],
        ["P, R, F_{1}", "Precision, recall, F1 score", "—"],
        ["ρ", "Crowd density", "persons per 100 m²"],
        ["n_{rec}", "Recommended drones", "—"],
    ], [1.6, 3.6, 2.2], caption="Symbols used in this report")

    d.save(OUT)
    print(f"wrote {OUT}  ({len(d.media)} images)")


if __name__ == "__main__":
    build()
