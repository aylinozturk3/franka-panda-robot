import numpy as np
import trimesh
from pathlib import Path

OUT = Path("models/assembly_parts")
OUT.mkdir(parents=True, exist_ok=True)


def create_part(name, profile, segments=128):

    vertices = []

    for r, z in profile:
        for i in range(segments):
            theta = 2 * np.pi * i / segments

            vertices.append([
                r * np.cos(theta),
                r * np.sin(theta),
                z
            ])

    faces = []
    n = len(profile)

    for j in range(n):
        j2 = (j + 1) % n

        for i in range(segments):
            i2 = (i + 1) % segments

            a = j * segments + i
            b = j * segments + i2
            c = j2 * segments + i2
            d = j2 * segments + i

            faces.append([a, b, c])
            faces.append([a, c, d])

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=True
    )

    mesh.export(OUT / f"{name}.stl")
    mesh.export(OUT / f"{name}.obj")

    print(f"Created: {name}")


# PART 1: Base flange
create_part(
    "part_01_base_flange",
    [
        (8, 0),
        (42, 0),
        (42, 8),
        (30, 8),
        (30, 12),
        (20, 12),
        (20, 22),
        (8, 22)
    ]
)


# PART 2: Spacer ring
create_part(
    "part_02_spacer_ring",
    [
        (20.5, 0),
        (32, 0),
        (32, 10),
        (20.5, 10)
    ]
)


# PART 3: Top cap
create_part(
    "part_03_top_cap",
    [
        (8, 0),
        (42, 0),
        (42, 8),
        (20, 8),
        (20, 15),
        (8, 15)
    ]
)

print("\nAll assembly parts generated!")
