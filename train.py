import argparse
import torch
from torch.utils.data import Subset
import torch.nn as nn
from torch.optim import Adam

from dataset import BoidsGraphDataset
from model import BoidsGraphNet

from model_v3 import BoidsGraphNet as BoidsGraphNetV3


# ============================================================
# SETTINGS
# ============================================================

TRAIN_PATH = "Data/dataset_1/processed/boids_log_3.pt"
VAL_PATH = "Data/dataset_1/processed/boids_log_2.pt"

EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 1e-3

SMALL_SAMPLES = 3599
LARGE_SAMPLES = 10000
RANDOM_SEED = 42

ACTIVE_WEIGHT = 10.0
INACTIVE_WEIGHT = 1.0
DELTA_V_THRESHOLD = 1e-6


# ============================================================
# WEIGHTED MSE LOSS
# ============================================================

def weighted_mse_loss(prediction, target):

    # Calculate the actual velocity change magnitude
    delta_magnitude = torch.linalg.vector_norm(
        target,
        dim=1
    )

    # Identify observations with nonzero velocity changes
    active_mask = delta_magnitude > DELTA_V_THRESHOLD

    # Assign weights to each boid observation
    weights = torch.where(
        active_mask,
        ACTIVE_WEIGHT,
        INACTIVE_WEIGHT
    )

    # Calculate MSE for each boid
    squared_error = (
        (prediction - target) ** 2
    ).mean(dim=1)

    # Calculate normalized weighted MSE
    loss = (
        weights * squared_error
    ).sum() / weights.sum()

    return loss

# ============================================================
# CREATE BATCH
# ============================================================

def create_batch(dataset, start, end):
    """
    Combine multiple timestep graphs into one large
    disconnected graph.

    Example with batch size 32:

        32 * 37 = 1184 nodes
        32 * 1332 = 42624 edges

    Graphs do NOT connect to each other.
    """

    graphs = [
        dataset[i]
        for i in range(start, end)
    ]

    x_list = []
    edge_index_list = []
    edge_attr_list = []

    y_list = []
    boid_mask_list = []

    node_offset = 0

    for graph in graphs:

        x_list.append(
            graph["x"]
        )

        # Shift node indices so this graph occupies
        # its own section of the large batch graph.
        edge_index_list.append(
            graph["edge_index"] + node_offset
        )

        edge_attr_list.append(
            graph["edge_attr"]
        )

        y_list.append(
            graph["y"]
        )

        boid_mask_list.append(
            graph["boid_mask"]
        )

        node_offset += graph["x"].shape[0]

    batch = {
        "x": torch.cat(
            x_list,
            dim=0
        ),

        "edge_index": torch.cat(
            edge_index_list,
            dim=1
        ),

        "edge_attr": torch.cat(
            edge_attr_list,
            dim=0
        ),

        "y": torch.cat(
            y_list,
            dim=0
        ),

        "boid_mask": torch.cat(
            boid_mask_list,
            dim=0
        )
    }

    return batch


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_epoch(
    model,
    dataset,
    optimizer,
    loss_function
):

    model.train()

    total_loss = 0.0
    num_batches = 0

    for start in range(
        0,
        len(dataset),
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(dataset)
        )

        batch = create_batch(
            dataset,
            start,
            end
        )

        optimizer.zero_grad()

        predicted_delta_v, interactions = model(
            batch["x"],
            batch["edge_index"],
            batch["edge_attr"]
        )

        mask = batch["boid_mask"]

        prediction = predicted_delta_v[mask]
        target = batch["y"][mask]

        loss = loss_function(
            prediction,
            target
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


# ============================================================
# VALIDATION
# ============================================================

def validate(
    model,
    dataset,
    loss_function
):

    model.eval()

    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():

        for start in range(
            0,
            len(dataset),
            BATCH_SIZE
        ):

            end = min(
                start + BATCH_SIZE,
                len(dataset)
            )

            batch = create_batch(
                dataset,
                start,
                end
            )

            predicted_delta_v, interactions = model(
                batch["x"],
                batch["edge_index"],
                batch["edge_attr"]
            )

            mask = batch["boid_mask"]

            prediction = predicted_delta_v[mask]
            target = batch["y"][mask]

            loss = loss_function(
                prediction,
                target
            )

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


# ============================================================
# ZERO PREDICTION BASELINE
# ============================================================

def zero_baseline(dataset):

    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():

        for start in range(0, len(dataset), BATCH_SIZE):

            end = min(start + BATCH_SIZE, len(dataset))

            batch = create_batch(
                dataset,
                start,
                end
            )

            mask = batch["boid_mask"]

            target = batch["y"][mask]

            prediction = torch.zeros_like(target)

            loss = nn.functional.mse_loss(
                prediction,
                target
            )

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches

# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--size",
        choices=["small", "large"],
        required=True
    )

    parser.add_argument(
        "--experiment",
        choices=[
            "original",
            "separation",
            "separation_controlled",
            "separation_weighted",
            "separation_gated"
        ],
        default="original"
    )

    args = parser.parse_args()

    torch.manual_seed(RANDOM_SEED)

    num_samples = SMALL_SAMPLES if args.size == "small" else LARGE_SAMPLES

    if args.experiment == "separation_gated":
        train_path = "Data/dataset_11/processed/boids_log_1.pt"
        val_path = "Data/dataset_11/processed/boids_log_2.pt"
        model_save_path = f"boids_gnn_v3_separation_gated_{args.size}.pt"

    elif args.experiment == "separation_weighted":
        train_path = "Data/dataset_11/processed/boids_log_1.pt"
        val_path = "Data/dataset_11/processed/boids_log_2.pt"
        model_save_path = f"boids_gnn_v2_separation_weighted_{args.size}.pt"

    elif args.experiment == "separation_controlled":
        train_path = "Data/dataset_11/processed/boids_log_1.pt"
        val_path = "Data/dataset_11/processed/boids_log_2.pt"
        model_save_path = f"boids_gnn_v2_separation_controlled_{args.size}.pt"

    elif args.experiment == "separation":
        train_path = "Data/dataset_10/processed/boids_log_1.pt"
        val_path = "Data/dataset_10/processed/boids_log_2.pt"
        model_save_path = f"boids_gnn_v2_separation_{args.size}.pt"

    else:
        train_path = TRAIN_PATH
        val_path = VAL_PATH
        model_save_path = f"boids_gnn_v2_{args.size}.pt"

    print(f"Experiment: {args.experiment}")

    print("=" * 60)
    print("BOIDS GRAPHNET BATCHED TRAINING")
    print("=" * 60)

    print()
    print("Loading training data...")

    train_dataset = BoidsGraphDataset(
        train_path
    )

    if len(train_dataset) < num_samples:
        raise ValueError(f"Requested {num_samples} samples but only {len(train_dataset)} are available")
    train_dataset = Subset(train_dataset, range(num_samples))
    print(f"Training size: {args.size} ({len(train_dataset)} samples)")

    print()
    print("Loading validation data...")

    val_dataset = BoidsGraphDataset(
        val_path
    )

    print()
    print("Calculating zero-prediction baseline...")

    baseline_loss = zero_baseline(val_dataset)

    print(f"Zero baseline MSE: {baseline_loss:.8f}")

    if args.experiment == "separation_gated":
        model = BoidsGraphNetV3()
        print("Architecture: V3 (Gated)")
    else:
        model = BoidsGraphNet()
        print("Architecture: V2")

    loss_function = nn.MSELoss()

    if args.experiment == "separation_weighted":
        train_loss_function = weighted_mse_loss
    else:
        train_loss_function = loss_function

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print()
    print(f"Batch size: {BATCH_SIZE}")

    train_batches = (
        len(train_dataset)
        + BATCH_SIZE - 1
    ) // BATCH_SIZE

    print(
        f"Training batches per epoch: "
        f"{train_batches}"
    )

    print()

    # ========================================================
    # TRAIN
    # ========================================================

    best_val_loss = float("inf")

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        train_loss = train_epoch(
            model,
            train_dataset,
            optimizer,
            train_loss_function
        )

        val_loss = validate(
            model,
            val_dataset,
            loss_function
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                model_save_path
            )

            print(
                f"  -> Saved best model "
                f"(val loss = "
                f"{best_val_loss:.6f})"
            )

    print()
    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print(
        f"Best validation loss: "
        f"{best_val_loss:.6f}"
    )

    print(
        f"Best model saved to: "
        f"{model_save_path}"
    )

    if baseline_loss > 0:

        improvement = (
            (baseline_loss - best_val_loss)
            / baseline_loss
        ) * 100

    print(f"Zero baseline MSE: {baseline_loss:.8f}")
    print(f"Model validation MSE: {best_val_loss:.8f}")
    print(f"Improvement over baseline: {improvement:.2f}%")


if __name__ == "__main__":
    main()