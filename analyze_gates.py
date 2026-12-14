import torch

from dataset import BoidsGraphDataset
from model_v3 import BoidsGraphNet


DATA_PATH = "Data/dataset_11/processed/boids_log_2.pt"

MODEL_PATH = "boids_gnn_v3_separation_gated_large.pt"


def get_rule_ids(
    ground_truth,
    timestep,
    entity_id,
    rule_name
):

    frame = ground_truth[timestep]

    for entity in frame:

        if (
            entity["entity_type"] == "boid"
            and entity["entity_id"] == entity_id
        ):

            return entity.get(rule_name, [])

    return []


def main():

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

    active_gates = []
    inactive_gates = []

    print("\nAnalyzing learned gates...\n")

    with torch.no_grad():

        for timestep in range(len(dataset)):

            graph = dataset[timestep]

            x = graph["x"]
            edge_index = graph["edge_index"]
            edge_attr = graph["edge_attr"]

            senders = edge_index[0]
            receivers = edge_index[1]

            gates = model.gate_model(
                x[receivers],
                x[senders],
                edge_attr
            ).squeeze(1)

            entity_ids = graph["entity_ids"]
            entity_types = graph["entity_types"]

            # Retrieve active separation neighbors
            separation_neighbors = {}

            for i in range(x.shape[0]):

                if entity_types[i].item() == 0:

                    separation_neighbors[i] = set(
                        get_rule_ids(
                            ground_truth,
                            timestep,
                            entity_ids[i].item(),
                            "separation"
                        )
                    )

            active_mask = torch.zeros(
                len(senders),
                dtype=torch.bool
            )

            for edge in range(len(senders)):

                sender = senders[edge].item()
                receiver = receivers[edge].item()

                sender_id = entity_ids[sender].item()

                if sender_id in separation_neighbors.get(
                    receiver, set()
                ):

                    active_mask[edge] = True

            active_gates.append(
                gates[active_mask]
            )

            inactive_gates.append(
                gates[~active_mask]
            )

    active = torch.cat(active_gates)
    inactive = torch.cat(inactive_gates)

    print("\n" + "=" * 60)
    print("LEARNED GATE RESULTS")
    print("=" * 60)

    for name, values in [
        ("ACTIVE SEPARATION", active),
        ("INACTIVE SEPARATION", inactive)
    ]:

        print(f"\n{name}")
        print("-" * 60)

        print(f"Samples: {len(values)}")
        print(f"Mean:   {values.mean().item():.8f}")
        print(f"Median: {values.median().item():.8f}")
        print(f"Min:    {values.min().item():.8f}")
        print(f"Max:    {values.max().item():.8f}")

        print(
            f"Gates below 0.1: "
            f"{(values < 0.1).float().mean().item() * 100:.2f}%"
        )

        print(
            f"Gates above 0.5: "
            f"{(values > 0.5).float().mean().item() * 100:.2f}%"
        )

    ratio = active.mean() / inactive.mean()

    print(f"\nActive / inactive ratio: {ratio.item():.4f}x")

    print("\nANALYSIS COMPLETE")


if __name__ == "__main__":
    main()