# Vehicle models (targets for the YOLO dataset)

`hatchback/`, `hatchback_blue/` and `pickup/` are Gazebo models by **Nate Koenig (Open Robotics)**,
published on Gazebo Fuel (https://app.gazebosim.org/OpenRobotics). They were copied unchanged
(thumbnails removed) from the PX4-ROS2-Gazebo-YOLOv8 reference project in this folder.
Gazebo Fuel lists Open Robotics models under Creative Commons Attribution 4.0 — check the
model's Fuel page before publishing the dataset or the models, and keep this credit.

The other vehicles (sedan, SUV, van) and every fake target (container, dumpster, car-shaped
tarp, flatbed trailer) are built from simple shapes by `sim/worlds/make_vehicles.py`.
