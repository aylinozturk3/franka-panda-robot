import time
import mujoco
import mujoco.viewer
import numpy as np
import matplotlib.pyplot as plt
import pinocchio as pin


# ============================================================
# 1. MODEL INITIALIZATION
# ============================================================

model = mujoco.MjModel.from_xml_path(
    "mujoco_menagerie/franka_emika_panda/scene.xml"
)

data = mujoco.MjData(model)

model.actuator_biasprm[7, 1] = -500
model.actuator_gainprm[7, 0] *= 5

key_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_KEY, "home"
)

mujoco.mj_resetDataKeyframe(model, data, key_id)
mujoco.mj_forward(model, data)


# ============================================================
# 2. PINOCCHIO MODEL
# ============================================================

_full = pin.buildModelFromUrdf("models/panda.urdf")

_q_lock = pin.neutral(_full)
_q_lock[7] = 0.04
_q_lock[8] = 0.04

_finger_ids = [
    _full.getJointId("panda_finger_joint1"),
    _full.getJointId("panda_finger_joint2"),
]

pin_model = pin.buildReducedModel(
    _full, _finger_ids, _q_lock
)

pin_data = pin_model.createData()

tcp_id = pin_model.getFrameId("panda_hand_tcp")


# ============================================================
# 3. ROBOT PARAMETERS
# ============================================================

site_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_SITE, "grasp"
)

cube_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "cube"
)

obstacle_geom_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_geom"
)

if obstacle_geom_id < 0:
    raise RuntimeError("obstacle_geom not found in scene.xml")

pin.forwardKinematics(
    pin_model, pin_data, data.qpos[:7].copy()
)

pin.updateFramePlacements(pin_model, pin_data)

home_rot = pin_data.oMf[tcp_id].rotation.copy()

q_lo = model.jnt_range[:7, 0]
q_hi = model.jnt_range[:7, 1]

OPEN = 255
CLOSE = 0


# ============================================================
# 4. PID TORQUE CONTROLLER
# ============================================================

KP = np.array([
    600.0, 600.0, 600.0, 600.0,
    200.0, 200.0, 200.0
])

KD = np.array([
    40.0, 40.0, 40.0, 40.0,
    12.0, 12.0, 12.0
])

KI = np.array([
    20.0, 20.0, 20.0, 20.0,
    8.0, 8.0, 8.0
])

TAU_LIMIT = np.array([
    87.0, 87.0, 87.0, 87.0,
    12.0, 12.0, 12.0
])

integral = np.zeros(7)


LOG = {
    "time": [],
    "desired": [],
    "actual": [],
    "error": [],
    "commanded_torque": [],
    "applied_torque": []
}


# ============================================================
# 5. CAMERA INITIALIZATION
# ============================================================

H, W = 240, 320

rgb_renderer = mujoco.Renderer(model, H, W)

depth_renderer = mujoco.Renderer(model, H, W)
depth_renderer.enable_depth_rendering()

cam_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "hand_cam"
)

fovy = np.deg2rad(float(model.cam_fovy[cam_id]))

fy = 0.5 * H / np.tan(fovy / 2.0)
fx = fy

cx = (W - 1) / 2.0
cy = (H - 1) / 2.0

SCAN_Q = np.array([
    0.0, 0.3, 0.0, -1.57079,
    0.0, 1.97079, -0.7853
])


# ============================================================
# 6. ROBOT COLLISION GEOMETRIES
# ============================================================

base_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "link0"
)

if base_id < 0:
    raise RuntimeError("Panda link0 body not found")

ROBOT_GEOM_IDS = []

for geom_id in range(model.ngeom):

    body_id = model.geom_bodyid[geom_id]
    current_id = body_id

    while current_id != 0:

        if current_id == base_id:

            if (
                model.geom_contype[geom_id] != 0
                or model.geom_conaffinity[geom_id] != 0
            ):
                ROBOT_GEOM_IDS.append(geom_id)

            break

        current_id = model.body_parentid[current_id]


print("Robot collision geometries:", len(ROBOT_GEOM_IDS))
print("Obstacle geom ID:", obstacle_geom_id)


# ============================================================
# 7. OBJECT DETECTION
# ============================================================

def find_object(cloud):

    pts = cloud[
        (cloud[:, 2] > 0.012)
        & (cloud[:, 2] < 0.10)
    ]

    if len(pts) < 30:
        raise RuntimeError("No elevated object detected")

    voxel = 0.015

    keys = np.floor(pts / voxel).astype(int)

    buckets = {}

    for i, key in enumerate(map(tuple, keys)):
        buckets.setdefault(key, []).append(i)

    seen = set()
    best = None

    for start in list(buckets):

        if start in seen:
            continue

        queue = [start]
        seen.add(start)

        idx = []

        while queue:

            key = queue.pop()
            idx.extend(buckets[key])

            for step in (
                (1, 0, 0), (-1, 0, 0),
                (0, 1, 0), (0, -1, 0),
                (0, 0, 1), (0, 0, -1)
            ):

                nxt = (
                    key[0] + step[0],
                    key[1] + step[1],
                    key[2] + step[2]
                )

                if nxt in buckets and nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)

        cluster = pts[np.array(idx)]

        if len(cluster) < 30:
            continue

        dx, dy, dz = cluster.max(0) - cluster.min(0)

        if not (
            0.02 <= dx <= 0.08
            and 0.02 <= dy <= 0.08
            and 0.015 <= dz <= 0.08
        ):
            continue

        if max(dx, dy) / min(dx, dy) > 1.8:
            continue

        score = abs(dx - dy) + abs(dz - 0.04)

        if best is None or score < best[0]:
            best = (score, cluster)

    if best is None:
        raise RuntimeError("No box-shaped object detected")

    cluster = best[1]

    target = np.array([
        np.median(cluster[:, 0]),
        np.median(cluster[:, 1]),
        np.median(cluster[:, 2]) - 0.02
    ])

    return target, cluster


# ============================================================
# 8. RGB-D CAMERA PROCESSING
# ============================================================

def cube_from_camera():

    mujoco.mj_forward(model, data)

    rgb_renderer.update_scene(data, camera="hand_cam")
    rgb = rgb_renderer.render().copy()

    depth_renderer.update_scene(data, camera="hand_cam")
    depth = depth_renderer.render().copy()

    valid = (depth > 0.05) & (depth < 1.5)

    vv, uu = np.where(valid)

    zz = depth[vv, uu]

    p_all = np.stack([
        (uu - cx) * zz / fx,
        (cy - vv) * zz / fy,
        -zz
    ], axis=1)

    R = data.cam_xmat[cam_id].reshape(3, 3)

    scene = data.cam_xpos[cam_id] + (R @ p_all.T).T

    colors = rgb[vv, uu]

    target, core = find_object(scene)

    plt.imsave("hand_cam.png", rgb)

    with open("cube_cloud.ply", "w") as f:

        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(scene)}\n")

        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")

        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")

        f.write("end_header\n")

        np.savetxt(
            f,
            np.column_stack([scene, colors]),
            fmt="%.5f %.5f %.5f %d %d %d"
        )

    fig = plt.figure()

    ax = fig.add_subplot(projection="3d")

    step = max(1, len(scene) // 5000)

    show = scene[::step]

    ax.scatter(
        show[:, 0],
        show[:, 1],
        show[:, 2],
        c=colors[::step] / 255.0,
        s=2
    )

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")

    fig.savefig("cube_cloud.png", dpi=120)
    plt.close(fig)

    print(
        f"Detected points: {len(core)} | "
        f"Target: {np.round(target, 3)}"
    )

    return target


# ============================================================
# 9. INVERSE KINEMATICS
# ============================================================

def rotvec(R):

    trace = np.clip(
        (np.trace(R) - 1.0) * 0.5,
        -1.0,
        1.0
    )

    angle = np.arccos(trace)

    if angle < 1e-8:
        return np.zeros(3)

    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1]
    ])

    return axis * (angle / (2.0 * np.sin(angle)))


def solve_ik(target_pos, q_arm):

    q = q_arm.copy()

    err_p = np.ones(3)

    for _ in range(40):

        pin.forwardKinematics(pin_model, pin_data, q)

        pin.updateFramePlacements(pin_model, pin_data)

        oM = pin_data.oMf[tcp_id]

        err_p = target_pos - oM.translation

        err_o = pin.log3(home_rot @ oM.rotation.T)

        if (
            np.linalg.norm(err_p) < 1e-3
            and np.linalg.norm(err_o) < 0.05
        ):
            break

        J = pin.computeFrameJacobian(
            pin_model,
            pin_data,
            q,
            tcp_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )

        err = np.hstack([err_p, 0.4 * err_o])

        Jt = np.vstack([
            J[:3],
            0.4 * J[3:]
        ])

        dq = Jt.T @ np.linalg.solve(
            Jt @ Jt.T + 0.05 * np.eye(6),
            err
        )

        q = np.clip(q + 0.5 * dq, q_lo, q_hi)

    return q, float(np.linalg.norm(err_p))


# ============================================================
# 10. OBSTACLE COLLISION CHECKING
# ============================================================

def check_obstacle_collision(q_arm, clearance=0.015):

    saved_qpos = data.qpos.copy()
    saved_qvel = data.qvel.copy()

    data.qpos[:7] = q_arm

    mujoco.mj_forward(model, data)

    min_distance = float("inf")

    collision = False

    fromto = np.zeros(6, dtype=np.float64)

    for geom_id in ROBOT_GEOM_IDS:

        distance = mujoco.mj_geomDistance(
            model,
            data,
            geom_id,
            obstacle_geom_id,
            1.0,
            fromto
        )

        min_distance = min(min_distance, distance)

        if distance < clearance:

            collision = True
            break

    data.qpos[:] = saved_qpos
    data.qvel[:] = saved_qvel

    mujoco.mj_forward(model, data)

    return collision, min_distance


# ============================================================
# 11. COLLISION-FREE PATH PLANNING
# ============================================================

def plan_collision_free_path(start_pos, target_pos, q_start):

    obstacle_top = 0.50

    safe_height = obstacle_top + 0.12

    midpoint = (start_pos + target_pos) / 2.0

    candidates = [

        # Candidate 0: Direct path
        [target_pos],

        # Candidate 1: Move above the obstacle
        [
            np.array([
                start_pos[0],
                start_pos[1],
                safe_height
            ]),
            np.array([
                midpoint[0],
                midpoint[1],
                safe_height
            ]),
            np.array([
                target_pos[0],
                target_pos[1],
                safe_height
            ]),
            target_pos
        ],

        # Candidate 2: Go around the left side
        [
            np.array([
                0.40,
                0.10,
                safe_height
            ]),
            np.array([
                0.40,
                0.10,
                target_pos[2]
            ]),
            target_pos
        ],

        # Candidate 3: Go around the right side
        [
            np.array([
                0.63,
                0.10,
                safe_height
            ]),
            np.array([
                0.63,
                0.10,
                target_pos[2]
            ]),
            target_pos
        ]
    ]

    for candidate_id, via_points in enumerate(candidates):

        waypoints = [start_pos] + via_points

        q = q_start.copy()

        planned_path = []

        path_valid = True

        for i in range(len(waypoints) - 1):

            p_start = waypoints[i]
            p_end = waypoints[i + 1]

            segments = 20

            for s in range(1, segments + 1):

                alpha = s / segments

                pos = (
                    (1.0 - alpha) * p_start
                    + alpha * p_end
                )

                q, err = solve_ik(pos, q)

                if err > 0.005:

                    path_valid = False
                    break

                collision, distance = check_obstacle_collision(q)

                if collision:

                    path_valid = False

                    print(
                        f"Collision detected. "
                        f"Candidate {candidate_id}, "
                        f"distance: {distance:.4f} m"
                    )

                    break

                planned_path.append(q.copy())

            if not path_valid:
                break

        if path_valid:

            print(
                f"Collision-free path found. "
                f"Candidate: {candidate_id}"
            )

            return planned_path

        print(f"Candidate {candidate_id} rejected.")

    print("ERROR: No collision-free path found!")

    return None


# ============================================================
# 12. PID TORQUE CONTROL
# ============================================================

def hold(q_target, gripper, seconds, viewer):

    global integral

    n = int(seconds / model.opt.timestep)

    dt = model.opt.timestep

    for _ in range(n):

        if viewer is not None and not viewer.is_running():
            return False

        step_start = time.time()

        err = q_target - data.qpos[:7]

        integral += err * dt

        integral = np.clip(
            integral,
            -0.15,
            0.15
        )

        g = pin.computeGeneralizedGravity(
            pin_model,
            pin_data,
            data.qpos[:7].copy()
        )

        tau = (
            KP * err
            + KI * integral
            - KD * data.qvel[:7]
            + g
        )

        tau_cmd = np.clip(
            tau,
            -TAU_LIMIT,
            TAU_LIMIT
        )

        data.ctrl[:7] = tau_cmd
        data.ctrl[7] = gripper

        mujoco.mj_step(model, data)

        LOG["time"].append(data.time)

        LOG["desired"].append(q_target.copy())
        LOG["actual"].append(data.qpos[:7].copy())

        LOG["error"].append(
            q_target - data.qpos[:7]
        )

        LOG["commanded_torque"].append(tau_cmd.copy())

        LOG["applied_torque"].append(
            data.qfrc_actuator[:7].copy()
        )

        if viewer is not None:

            viewer.sync()

            time.sleep(
                max(
                    0.0,
                    dt - (time.time() - step_start)
                )
            )

    print(
        "Torque sensor [N.m]:",
        np.round(data.sensordata[:7], 1)
    )

    return True


# ============================================================
# 13. COLLISION-AWARE CARTESIAN MOVEMENT
# ============================================================

def move_site(target_pos, gripper, seconds, viewer):
    mujoco.mj_forward(model, data)

    start = data.site_xpos[site_id].copy()
    q = data.qpos[:7].copy()

    err = 0.0
    segments = 60

    for i in range(segments):
        t = (i + 1) / segments

        # Quintic trajectory for smooth acceleration/deceleration
        s = 10*t**3 - 15*t**4 + 6*t**5

        # Cartesian interpolation
        pos = start + s * (target_pos - start)

        # Inverse kinematics
        q, err = solve_ik(pos, q)

        # Execute joint-space motion
        if not hold(q, gripper, seconds / segments, viewer):
            return False

    print(f"hedef hata {err * 1000:.1f} mm")
    return True

# ============================================================
# 14. CONTROL PERFORMANCE PLOTS
# ============================================================

def save_control_plots():

    t = np.array(LOG["time"])

    desired = np.array(LOG["desired"])
    actual = np.array(LOG["actual"])
    error = np.array(LOG["error"])

    commanded = np.array(LOG["commanded_torque"])
    applied = np.array(LOG["applied_torque"])

    if len(t) == 0:

        print("No control data recorded!")

        return

    # Joint tracking
    fig, axes = plt.subplots(
        7, 1,
        figsize=(12, 16),
        sharex=True
    )

    for i, ax in enumerate(axes):

        ax.plot(
            t,
            desired[:, i],
            label="Desired",
            linewidth=2
        )

        ax.plot(
            t,
            actual[:, i],
            label="Actual",
            linewidth=2
        )

        ax.set_ylabel(f"Joint {i+1}\n[rad]")
        ax.grid(True)

        if i == 0:
            ax.legend()

    axes[-1].set_xlabel("Time [s]")

    fig.suptitle("PID Joint Position Tracking")

    fig.tight_layout()

    fig.savefig("joint_tracking.png", dpi=150)

    plt.close(fig)

    # Position error
    fig, axes = plt.subplots(
        7, 1,
        figsize=(12, 16),
        sharex=True
    )

    for i, ax in enumerate(axes):

        ax.plot(t, error[:, i], linewidth=2)

        ax.set_ylabel(f"Joint {i+1}\n[rad]")
        ax.grid(True)

    axes[-1].set_xlabel("Time [s]")

    fig.suptitle("PID Position Tracking Error")

    fig.tight_layout()

    fig.savefig("position_error.png", dpi=150)

    plt.close(fig)

    # Torque comparison
    fig, axes = plt.subplots(
        7, 1,
        figsize=(12, 16),
        sharex=True
    )

    for i, ax in enumerate(axes):

        ax.plot(
            t,
            applied[:, i],
            label="Applied",
            linewidth=2
        )

        ax.plot(
            t,
            commanded[:, i],
            label="Commanded",
            linewidth=2,
            linestyle="--"
        )

        ax.set_ylabel(f"Joint {i+1}\n[Nm]")
        ax.grid(True)

        if i == 0:
            ax.legend()

    axes[-1].set_xlabel("Time [s]")

    fig.suptitle("Joint Torque Control")

    fig.tight_layout()

    fig.savefig("torque_control.png", dpi=150)

    plt.close(fig)

    print("Control plots saved successfully!")


# ============================================================
# 15. PICK AND PLACE
# ============================================================


def grasp(viewer):

    # 1. Move to scanning configuration
    hold(SCAN_Q, OPEN, 2.0, viewer)

    # 2. Detect cube using RGB-D camera
    target = cube_from_camera()

    print(f"Cube target: {np.round(target, 3)}")

    # 3. Define approach and lifting positions
    above = target + np.array([0.0, 0.0, 0.10])
    up = target + np.array([0.0, 0.0, 0.08])

    # 4. Approach cube
    move_site(above, OPEN, 3.0, viewer)

    # 5. Move down to cube
    move_site(target, OPEN, 2.5, viewer)

    # 6. Close gripper
    hold(data.qpos[:7].copy(), CLOSE, 1.0, viewer)

    # 7. Lift cube smoothly
    move_site(up, CLOSE, 3.0, viewer)

    print(f"Cube height after grasp: {data.xpos[cube_id, 2]:.3f} m")

    place = np.array([0.20, 0.60, 0.32])

    # 9. Move vertically upwards before travelling
    current_pos = data.site_xpos[site_id].copy()

    transit_z = 0.60

    lift_pos = np.array([
        current_pos[0],
        current_pos[1],
        transit_z
    ])

    move_site(lift_pos, CLOSE, 3.0, viewer)

    # 10. Travel horizontally above the table
    transit_pos = np.array([
        place[0],
        place[1],
        transit_z
    ])

    move_site(transit_pos, CLOSE, 4.0, viewer)

    # 11. Descend above the table
    place_above = np.array([
        place[0],
        place[1],
        0.42
    ])

    move_site(place_above, CLOSE, 2.5, viewer)

    # 12. Lower the cube onto the table
    move_site(place, CLOSE, 2.5, viewer)

    # 13. Release the cube
    hold(data.qpos[:7].copy(), OPEN, 1.0, viewer)

    # 14. Retract vertically
    move_site(place_above, OPEN, 3.0, viewer)
# ============================================================
# 16. MAIN
# ============================================================

with mujoco.viewer.launch_passive(model, data) as viewer:

    grasp(viewer)

    save_control_plots()

    q_hold = data.qpos[:7].copy()

    while viewer.is_running():

        step_start = time.time()

        err = q_hold - data.qpos[:7]

        integral += err * model.opt.timestep

        integral = np.clip(
            integral,
            -0.15,
            0.15
        )

        g = pin.computeGeneralizedGravity(
            pin_model,
            pin_data,
            data.qpos[:7].copy()
        )

        tau = (
            KP * err
            + KI * integral
            - KD * data.qvel[:7]
            + g
        )

        data.ctrl[:7] = np.clip(
            tau,
            -TAU_LIMIT,
            TAU_LIMIT
        )

        data.ctrl[7] = OPEN

        mujoco.mj_step(model, data)

        viewer.sync()

        time.sleep(
            max(
                0.0,
                model.opt.timestep - (time.time() - step_start)
            )
        )
