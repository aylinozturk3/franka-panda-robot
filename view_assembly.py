import mujoco
import mujoco.viewer
import time

model = mujoco.MjModel.from_xml_path("assembly_scene.xml")
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:

    # Camera settings
    viewer.cam.lookat[:] = [0.55, 0.0, 0.02]
    viewer.cam.distance = 0.6
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -25

    print("Assembly scene loaded.")
    print("Bodies:", model.nbody)
    print("Geometries:", model.ngeom)
    print("Meshes:", model.nmesh)

    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.01)
