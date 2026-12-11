# Vision-Guided Robotic Arm Control and Obstacle Avoidance

An RGB-D vision-guided robotic manipulation simulation
using ROS 2, MoveIt 2, Gazebo, OpenCV and the Franka Panda
robotic arm.

![ROS 2](https://img.shields.io/badge/ROS_2-Lyrical-blue)
![MoveIt 2](https://img.shields.io/badge/MoveIt-2-green)
![Python](https://img.shields.io/badge/Python-3.14-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-orange)
![Platform](https://img.shields.io/badge/Ubuntu-26.04-orange)

## Overview

This project implements a simulation-based perception-to-motion
pipeline that detects a target using an RGB-D camera, estimates
its 3D position, transforms the coordinates into the robot base
frame, and generates and executes a collision-validated trajectory.

The project investigates robotic perception, inverse kinematics,
sampling-based motion planning, obstacle avoidance, and
quantitative system evaluation.

## Key Results

| Metric | Result |
|---|---:|
| End-to-end success rate after optimization | 100% (10/10) |
| Baseline end-to-end success rate | 50% (5/10) |
| Mean Cartesian positioning error | 4.98 mm |
| Maximum Cartesian positioning error | 7.65 mm |
| Target surface localization error | 1.51 mm |
| Motion planning experiments | 90 |
| Motion planning success rate | 100% (90/90) |
| Invalid sampled states in optimized execution trials | 0 |
| RRTConnect mean planning time | 14.63 ms |

## System Architecture

![System Architecture](figures/00_system_architecture.png)

The pipeline consists of:

1. Synchronized RGB-D image acquisition.
2. HSV-based target segmentation.
3. Depth filtering and 3D back-projection.
4. Camera-to-robot coordinate transformation.
5. Collision-aware inverse kinematics.
6. OMPL trajectory planning.
7. Sampled trajectory collision validation.
8. Robot trajectory execution.
9. Forward kinematics and positioning error evaluation.

## Demonstration

### RGB-D Perception

![RGB-D Capture](results/perception/rgbd_comparison.png)

### Target Detection

![Target Detection](results/perception/detection_red.png)

### Robotic Arm Demonstration Videos

| Demonstration | Video |
|---|---|
| Demo 1 | [Watch video](videos/vision_guided_demo1.mp4) |
| Demo 2 | [Watch video](videos/vision_guided_demo2.mp4) |
| Demo 3 — Two-obstacle avoidance | [Watch video](videos/vision_guided_demo3.mp4) |

The third demonstration uses a grounded obstacle and an
enlarged floating obstacle to create a constrained workspace
for collision-aware robotic arm motion.

## Experimental Evaluation

### 1. System Reliability Optimization

An intermittent perception failure was traced to measurements
matching a previous camera simulation environment.

A dedicated ROS 2 camera topic namespace was introduced to
isolate the custom workspace data.

The observed end-to-end success rate increased from 50%
to 100% across two sets of ten controlled trials.

![Reliability](figures/01_reliability_improvement.png)

### 2. Cartesian Positioning Accuracy

The optimized system achieved a mean positioning error of
approximately 4.98 mm.

All ten optimized trials satisfied the predefined 10 mm
positioning tolerance.

![Positioning Accuracy](figures/02_positioning_accuracy.png)

### 3. Motion Planning Comparison

Three OMPL motion planners were evaluated using three fixed
joint-space scenarios with ten repetitions per scenario.

Each planning request used a two-second time budget.

| Planner | Success Rate | Mean Planning Time | Mean Joint Path Length |
|---|---:|---:|---:|
| RRTConnect | 100% | 14.63 ms | 0.9288 rad |
| RRT* | 100% | 2001.06 ms | 0.9246 rad |
| PRM | 100% | 16.28 ms | 0.9314 rad |

RRTConnect provided the lowest mean planning latency under
the tested configuration. RRT* produced a slightly shorter
mean path while using approximately the full planning budget.

![Planner Latency](figures/03_planner_latency.png)

![Path Length](figures/04_planner_path_length.png)

### 4. Pipeline Performance

![Pipeline Latency](figures/05_pipeline_latency.png)

![Execution Latency](figures/06_execution_latency.png)

### 5. Obstacle Avoidance

An automated obstacle search identified a test configuration
in which an original trajectory intersected a collision object.

Replanning with the obstacle registered in the planning
scene produced a trajectory with zero invalid sampled states.

| Metric | Baseline | Obstacle-aware |
|---|---:|---:|
| Invalid sampled states | 72 | 0 |
| Total sampled states | 122 | 240 |
| Joint path length | 1.410 rad | 3.606 rad |
| Planning time | 11.57 ms | 25.15 ms |

![Obstacle Avoidance](figures/07_obstacle_avoidance.png)

### 6. Multi-Obstacle Vision-Guided Motion

The perception-to-motion pipeline was evaluated in a
constrained workspace containing two obstacles.

The robotic arm successfully reached the vision-guided
target with a Cartesian positioning error of 6.381 mm.
All 166 sampled trajectory states passed collision validation.

| Metric | Result |
|---|---:|
| Execution success | Yes |
| Cartesian positioning error | 6.381 mm |
| Target surface localization error | 1.506 mm |
| Motion planning time | 16.002 ms |
| Execution response time | 9.942 s |
| Validated trajectory states | 166 |
| Invalid sampled states | 0 |
| Joint-space path length | 3.090 rad |
| Maximum joint error | 0.00755 rad |

The final positioning error remained within the predefined
10 mm tolerance.

- [Demonstration video](videos/vision_guided_demo3.mp4)
- [Execution results](results/benchmarks/demo3_execution.json)
- [Planning scene configuration](results/benchmarks/demo3_planning_scene.json)

These results represent one successful execution in the
final two-obstacle configuration rather than a statistical
evaluation across multiple trials.

## Technologies

- ROS 2 Lyrical
- MoveIt 2
- Gazebo Sim
- RViz2
- Franka Emika Panda
- OMPL
- Python
- OpenCV
- NumPy
- Matplotlib
- Linux

## Repository Structure

```text
vision-guided-robotic-arm/
├── scripts/
│   ├── joint_control.py
│   ├── obstacle_manager.py
│   ├── camera_capture.py
│   ├── target_localization.py
│   ├── vision_guided_control.py
│   └── vision_guided_execution.py
├── experiments/
│   ├── obstacle_validation.py
│   ├── automatic_obstacle_search.py
│   ├── vision_benchmark.py
│   ├── planner_benchmark.py
│   ├── generate_figures.py
│   └── generate_architecture.py
├── worlds/
├── figures/
├── results/
├── videos/
└── README.md
```

## Environment

Developed and evaluated using:

- Ubuntu 26.04.1 LTS
- ROS 2 Lyrical
- Gazebo Sim 10.7
- Python 3.14
- OpenCV 4.10

The ROS 2 environment should be sourced before executing
the Python scripts.

```bash
source /opt/ros/lyrical/setup.bash
```

## Running the Simulation

### Terminal 1: MoveIt 2 and RViz2

```bash
source /opt/ros/lyrical/setup.bash

ros2 launch moveit_resources_panda_moveit_config demo.launch.py
```

### Terminal 2: Gazebo Workspace

```bash
cd vision-guided-robotic-arm

gz sim -r worlds/vision_workspace.sdf
```

### Terminal 3: ROS–Gazebo Bridge

```bash
source /opt/ros/lyrical/setup.bash

ros2 run ros_gz_bridge parameter_bridge \
 '/vision_workspace/rgbd_camera/image@sensor_msgs/msg/Image[gz.msgs.Image' \
 '/vision_workspace/rgbd_camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image' \
 '/vision_workspace/rgbd_camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo' \
 '/vision_workspace/rgbd_camera/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked'
```

### Terminal 4: Vision-Guided Control

```bash
source /opt/ros/lyrical/setup.bash

cd vision-guided-robotic-arm

/usr/bin/python3 scripts/obstacle_manager.py add \
    --id red_target \
    --x 0.55 --y 0.10 --z 0.40 \
    --sx 0.06 --sy 0.06 --sz 0.06

/usr/bin/python3 scripts/camera_capture.py && \
/usr/bin/python3 scripts/target_localization.py --color red && \
/usr/bin/python3 scripts/vision_guided_control.py && \
/usr/bin/python3 scripts/vision_guided_execution.py
```

## Reproducing the Experiments

```bash
/usr/bin/python3 experiments/vision_benchmark.py

/usr/bin/python3 experiments/planner_benchmark.py

/usr/bin/python3 experiments/generate_figures.py

/usr/bin/python3 experiments/generate_architecture.py
```

The original baseline and optimized benchmark datasets are
preserved in the results/benchmarks directory.

The figure-generation script uses those preserved datasets.

## Limitations

- Simulation-based system using a mock robot controller.
- Separate Gazebo perception and MoveIt robot environments.
- Fixed, known camera extrinsic calibration.
- Known target geometry and color-based object detection.
- Single-shot positioning rather than continuous visual servoing.
- Positioning accuracy estimated from joint feedback and
  forward kinematics.
- Collision validation performed using sampled trajectory states.
- Limited target configurations and obstacle scenarios.
- Experimental success rates do not guarantee general reliability.

## Future Work

- Integrated physics-based robotic manipulation.
- Deep learning-based object detection.
- TF2-based dynamic coordinate transformations.
- Continuous visual servoing.
- Dynamic obstacle avoidance and trajectory replanning.
- Evaluation on physical robotic hardware.

## Author

**Jinzhen DU**

M.Eng. student in Mechanical Engineering  
The University of Tokyo

Research interests: robotics, computer vision,
robot control and motion planning.

GitHub: https://github.com/JinzhenDU
