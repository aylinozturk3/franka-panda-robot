# Franka Panda Robot Manipulation

A simulation-based robotic manipulation project using the **Franka Emika Panda 7-DoF robotic arm**, developed with MuJoCo and Python.

The project focuses on robotic pick-and-place operations, RGB-D-based object localization, inverse kinematics, and joint-level torque control.

## Project Overview

The objective is to simulate a robotic arm that can detect an object, estimate its position, approach it, grasp it, and move it to a target location.

The simulation environment is built using MuJoCo, while Pinocchio is used for robot kinematics and inverse kinematics calculations.

## Features

- Franka Panda 7-DoF robot simulation
- MuJoCo physics-based simulation environment
- RGB-D camera-based object localization
- Point cloud generation and visualization
- Inverse kinematics using Pinocchio
- Damped Least Squares (DLS) inverse kinematics
- Joint-space PID torque control
- Gravity compensation
- Gripper control
- Pick-and-place motion sequence
- Joint tracking and torque visualization

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| MuJoCo | Physics simulation |
| Pinocchio | Robot kinematics |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| RGB-D Camera | Object localization |

## Project Structure

```text
robot-onboarding/
│
├── step_panda.py
├── add_rod.py
├── generate_parts.py
├── view_assembly.py
├── assembly_scene.xml
│
├── models/
│
├── mujoco_menagerie/
│   └── franka_emika_panda/
│
├── cube_cloud.png
├── hand_cam.png
├── joint_tracking.png
├── position_error.png
└── torque_control.png
```

## Control Architecture

The manipulation pipeline consists of the following stages:

1. **Object Localization:** RGB-D camera data is used to estimate the object's position.
2. **Inverse Kinematics:** Pinocchio computes joint configurations using a Damped Least Squares approach.
3. **Trajectory Generation:** Cartesian target positions are converted into smooth robot movements.
4. **Torque Control:** Joint-space PID control and gravity compensation are used to track desired configurations.
5. **Grasping and Placement:** The gripper performs the pick-and-place sequence.

## Results and Visualization

The project includes plots for:

- Joint position tracking
- Position error
- Commanded and applied torques

Additional simulation screenshots and demonstration videos will be added as the project develops.

## Installation

Clone the repository:

```bash
git clone https://github.com/aylinozturk3/franka-panda-robot.git
cd franka-panda-robot
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install mujoco pin numpy matplotlib
```

## Run the Simulation

```bash
python step_panda.py
```

## Future Improvements

- Improved obstacle avoidance
- More robust grasping strategies
- Trajectory optimization
- Enhanced object detection
- Performance evaluation under different control parameters

## Author

**Aylin Yoztyurk**

MSc Mechatronics, Robotics and Biomechanical Engineering  
Technical University of Munich (TUM)
