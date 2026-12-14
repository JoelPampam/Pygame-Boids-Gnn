import torch
import torch.nn as nn

from dataset import BoidsGraphDataset
from model_v3 import BoidsGraphNet


torch.manual_seed(42)

dataset = BoidsGraphDataset(
    "Data/dataset_11/processed/boids_log_1.pt"
)

graph = dataset[0]

model = BoidsGraphNet()

# Forward pass
prediction, interactions = model(
    graph["x"],
    graph["edge_index"],
    graph["edge_attr"]
)

print("\nFORWARD PASS")
print("=" * 60)

print("Node features:", graph["x"].shape)
print("Edge features:", graph["edge_attr"].shape)
print("Prediction:", prediction.shape)
print("Interactions:", interactions.shape)

# Calculate gate values
senders = graph["edge_index"][0]
receivers = graph["edge_index"][1]

with torch.no_grad():

    gates = model.gate_model(
        graph["x"][receivers],
        graph["x"][senders],
        graph["edge_attr"]
    )

print("\nGATE STATISTICS")
print("=" * 60)

print("Gate shape:", gates.shape)
print("Minimum:", gates.min().item())
print("Maximum:", gates.max().item())
print("Mean:", gates.mean().item())

# Calculate loss
mask = graph["boid_mask"]

loss = nn.functional.mse_loss(
    prediction[mask],
    graph["y"][mask]
)

# Backward pass
model.zero_grad()
loss.backward()

print("\nGRADIENT CHECK")
print("=" * 60)

for name, module in [
    ("EdgeModel", model.edge_model),
    ("GateModel", model.gate_model),
    ("SelfModel", model.self_model)
]:

    gradients = [
        p.grad
        for p in module.parameters()
        if p.requires_grad
    ]

    valid = all(
        g is not None and torch.isfinite(g).all().item()
        for g in gradients
    )

    nonzero = any(
        g is not None and g.abs().sum().item() > 0
        for g in gradients
    )

    print(f"{name}:")
    print(f"  Valid gradients: {valid}")
    print(f"  Nonzero gradients: {nonzero}")

print(f"\nLoss: {loss.item():.8f}")
print("\nTEST COMPLETE")