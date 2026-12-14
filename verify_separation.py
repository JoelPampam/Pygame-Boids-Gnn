import csv
import numpy as np


WORLD_WIDTH = 900
WORLD_HEIGHT = 650

SEPARATION_RADIUS = 35
SEPARATION_WEIGHT = 0.02


def verify_dataset(path):

    print()
    print("=" * 60)
    print(f"VERIFYING: {path}")
    print("=" * 60)

    frames = {}

    # Load recorded boid states
    with open(path, newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["entity_type"] != "boid":
                continue

            step = int(row["step"])
            entity_id = int(row["entity_id"])

            frames.setdefault(step, {})[entity_id] = [
                float(row["x"]),
                float(row["y"]),
                float(row["x_vel"]),
                float(row["y_vel"])
            ]

    steps = sorted(frames)

    states = np.array([
        [frames[step][i] for i in sorted(frames[step])]
        for step in steps
    ])

    positions = states[:, :, :2]
    velocities = states[:, :, 2:]

    actual_delta = velocities[1:] - velocities[:-1]

    expected_delta = np.zeros_like(actual_delta)

    active_mask = np.zeros(
        actual_delta.shape[:2],
        dtype=bool
    )

    # Calculate analytical separation
    for t in range(len(steps) - 1):

        pos = positions[t]

        # Relative position: sender - receiver
        displacement = (
            pos[None, :, :] - pos[:, None, :]
        )

        # Apply wrapped displacement
        displacement[:, :, 0] = np.where(
            displacement[:, :, 0] > WORLD_WIDTH / 2,
            displacement[:, :, 0] - WORLD_WIDTH,
            displacement[:, :, 0]
        )

        displacement[:, :, 0] = np.where(
            displacement[:, :, 0] < -WORLD_WIDTH / 2,
            displacement[:, :, 0] + WORLD_WIDTH,
            displacement[:, :, 0]
        )

        displacement[:, :, 1] = np.where(
            displacement[:, :, 1] > WORLD_HEIGHT / 2,
            displacement[:, :, 1] - WORLD_HEIGHT,
            displacement[:, :, 1]
        )

        displacement[:, :, 1] = np.where(
            displacement[:, :, 1] < -WORLD_HEIGHT / 2,
            displacement[:, :, 1] + WORLD_HEIGHT,
            displacement[:, :, 1]
        )

        distances = np.linalg.norm(
            displacement,
            axis=2
        )

        neighbors = distances < SEPARATION_RADIUS

        # Exclude self-interactions
        np.fill_diagonal(neighbors, False)

        expected_delta[t] = (
            -SEPARATION_WEIGHT
            * (
                displacement * neighbors[:, :, None]
            ).sum(axis=1)
        )

        active_mask[t] = neighbors.any(axis=1)

    # Calculate verification errors
    error = actual_delta - expected_delta

    mse = np.mean(error ** 2)
    mae = np.mean(np.abs(error))
    max_error = np.max(np.abs(error))

    active_count = np.sum(active_mask)
    inactive_count = np.sum(~active_mask)

    active_percentage = (
        100 * active_count / active_mask.size
    )

    speeds = np.linalg.norm(velocities, axis=2)

    # Print results
    print(f"Recorded timesteps: {len(steps)}")
    print(f"Graph samples:      {len(steps) - 1}")
    print(f"Boids:              {states.shape[1]}")

    print()
    print("PHYSICS VERIFICATION")
    print("-" * 60)

    print(f"MSE:                {mse:.10f}")
    print(f"MAE:                {mae:.10f}")
    print(f"Maximum error:      {max_error:.10f}")

    print()
    print("INTERACTION STATISTICS")
    print("-" * 60)

    print(f"Active samples:     {active_count}")
    print(f"Inactive samples:   {inactive_count}")
    print(f"Active percentage:  {active_percentage:.2f}%")

    if inactive_count > 0:

        inactive_delta = actual_delta[~active_mask]

        print(
            f"Inactive delta-v MSE: "
            f"{np.mean(inactive_delta ** 2):.10f}"
        )

    print()
    print("VELOCITY STATISTICS")
    print("-" * 60)

    print(f"Minimum speed:      {speeds.min():.6f}")
    print(f"Maximum speed:      {speeds.max():.6f}")
    print(f"Mean speed:         {speeds.mean():.6f}")
    print(f"Median speed:       {np.median(speeds):.6f}")


if __name__ == "__main__":

    verify_dataset(
        "Data/dataset_11/boids_log_1.csv"
    )

    verify_dataset(
        "Data/dataset_11/boids_log_2.csv"
    )

    print()
    print("=" * 60)
    print("VERIFICATION COMPLETE")
    print("=" * 60)