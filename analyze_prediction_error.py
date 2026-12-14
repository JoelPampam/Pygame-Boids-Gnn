import torch

from dataset import BoidsGraphDataset
from model_v3 import BoidsGraphNet


DATA_PATH = "Data/dataset_11/processed/boids_log_2.pt"
MODEL_PATH = "boids_gnn_v3_separation_gated_large.pt"


# ============================================================
# GROUND TRUTH LOOKUP
# ============================================================

def get_rule_ids(ground_truth, timestep, entity_id, rule_name):

    frame = ground_truth[timestep]

    for entity in frame:

        if (
            entity["entity_type"] == "boid"
            and entity["entity_id"] == entity_id
        ):
            return entity.get(rule_name, [])

    return []


# ============================================================
# PRINT RESULTS
# ============================================================

def summarize(name, results):

    print()
    print(name)
    print("-" * 60)

    count = results["count"]

    print(f"Boid samples: {count}")

    if count == 0:
        return

    model_mse = results["model_error"] / count
    baseline_mse = results["baseline_error"] / count

    print(f"Model MSE:         {model_mse:.8f}")
    print(f"Zero baseline MSE: {baseline_mse:.8f}")

    if baseline_mse > 0:

        improvement = (
            (baseline_mse - model_mse)
            / baseline_mse
        ) * 100

        print(f"Improvement:       {improvement:.2f}%")

    else:

        print("Improvement: undefined (zero baseline MSE)")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SEPARATION PREDICTION ERROR ANALYSIS")
    print("=" * 60)

    dataset = BoidsGraphDataset(DATA_PATH)

    model = BoidsGraphNet()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            weights_only=True
        )
    )

    model.eval()

    ground_truth = dataset.run["ground_truth"]

    results = {

        "active": {
            "model_error": 0.0,
            "baseline_error": 0.0,
            "count": 0
        },

        "inactive": {
            "model_error": 0.0,
            "baseline_error": 0.0,
            "count": 0
        }
    }

    # ========================================================
    # ANALYZE VALIDATION TRAJECTORY
    # ========================================================

    with torch.no_grad():

        for timestep in range(len(dataset)):

            if timestep % 500 == 0:

                print(
                    f"Timestep {timestep}/{len(dataset)}"
                )

            graph = dataset[timestep]

            prediction, interactions = model(
                graph["x"],
                graph["edge_index"],
                graph["edge_attr"]
            )

            target = graph["y"]

            entity_ids = graph["entity_ids"]
            boid_mask = graph["boid_mask"]

            # ------------------------------------------------
            # Calculate MSE for each individual node
            # ------------------------------------------------

            model_errors = (
                (prediction - target) ** 2
            ).mean(dim=1)

            baseline_errors = (
                target ** 2
            ).mean(dim=1)

            # ------------------------------------------------
            # Classify each boid as active or inactive
            # ------------------------------------------------

            for node_index in range(len(entity_ids)):

                if not bool(boid_mask[node_index]):
                    continue

                entity_id = int(
                    entity_ids[node_index]
                )

                separation_ids = get_rule_ids(
                    ground_truth,
                    timestep,
                    entity_id,
                    "separation"
                )

                if len(separation_ids) > 0:

                    category = "active"

                else:

                    category = "inactive"

                results[category]["model_error"] += float(
                    model_errors[node_index]
                )

                results[category]["baseline_error"] += float(
                    baseline_errors[node_index]
                )

                results[category]["count"] += 1

    # ========================================================
    # RESULTS
    # ========================================================

    print()
    print("=" * 60)
    print("PREDICTION ERROR RESULTS")
    print("=" * 60)

    summarize(
        "ACTIVE SEPARATION",
        results["active"]
    )

    summarize(
        "INACTIVE SEPARATION",
        results["inactive"]
    )

    print()
    print("=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()