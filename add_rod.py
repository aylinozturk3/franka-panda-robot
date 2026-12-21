import trimesh

# Load existing base flange
base = trimesh.load(
    "models/assembly_parts/part_01_base_flange.stl"
)

# Rod dimensions in mm
rod_diameter = 8
rod_length = 60

# Existing base flange height
base_height = 22

# Create vertical cylindrical rod
rod = trimesh.creation.cylinder(
    radius=rod_diameter / 2,
    height=rod_length,
    sections=64
)

# Position rod on top of the base flange
rod.apply_translation([
    0,
    0,
    base_height + rod_length / 2
])

# Combine base and rod
combined = trimesh.util.concatenate([base, rod])

# Export updated models
combined.export(
    "models/assembly_parts/part_01_base_flange.stl"
)

combined.export(
    "models/assembly_parts/part_01_base_flange.obj"
)

print("Base flange with vertical rod created!")
print("Dimensions:", combined.extents)

