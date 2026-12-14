# pyGame-Boids-GNN

A research-oriented multi-agent learning project that combines a

configurable Pygame boids simulator with an interpretable Graph Neural

Network (GNN) pipeline.

The simulator produces reproducible multi-agent trajectories containing

flocking, leader/follower behavior, predators, obstacles, and

configurable world borders. The learning pipeline converts those

trajectories into directed graphs and trains a GNN to predict changes in

agent velocity while investigating whether the model can recover latent

interaction structure from trajectories alone.

> **Research question:** Can an interpretable GNN recover latent

> interaction rules governing an emergent multi-agent system from

> observed trajectories?

The current GNN design is inspired by the interaction-centric ideas of

DYNAMI-CAL GraphNet. The project does **not** impose Newton's third law

or other symmetric physical-force assumptions because boid interactions,

predator avoidance, and leader/follower behavior can be directional and

asymmetric.

---

## Contents

- [Separation-only research phase (December 2026)](#separation-only-research-phase-december-2026)

-   [Research objective](#research-objective)

-   [Current experiment](#current-experiment)

-   [Research methodology](#research-methodology)

-   [Data leakage prevention](#data-leakage-prevention)

-   [Preprocessing](#preprocessing)

-   [Graph construction](#graph-construction)

-   [Prediction target](#prediction-target)

-   [Model V1: baseline message-passing

    GNN](#model-v1-baseline-message-passing-gnn)

-   [Model V2: directly additive edge

    interactions](#model-v2-directly-additive-edge-interactions)

-   [Training and validation](#training-and-validation)

-   [Experimental results](#experimental-results)

-   [Interpretation of current

    results](#interpretation-of-current-results)

-   [Limitations](#limitations)

-   [Next experiments](#next-experiments)

-   [Research code layout](#research-code-layout)

-   [Simulator and dataset reference](#simulator-and-dataset-reference)

---

## Research objective

The long-term goal is to investigate emergent behavior in dynamic

multi-agent systems by learning interaction dynamics from observed

trajectories.

Rather than only asking whether a neural network can predict the next

state, this project asks whether the internal edge interactions of a

graph model can become scientifically interpretable.

For agent (i), the immediate prediction target is:

\\[ \Delta v_i(t) = v_i(t+1)-v_i(t) \\]

The model observes the current state and pairwise relationships between

agents and attempts to predict this velocity change.

The simulator already knows which agents participate in separation,

cohesion, alignment, and predator-avoidance neighborhoods. Those labels

provide an unusually useful evaluation mechanism: the GNN can be trained

**without those labels**, then its learned interactions can be compared

against them afterward.

---

## Current experiment

The latest phase is the separation-only study in datasets 10 and 11; the dataset 1 experiment below is retained as historical context. See [Separation-only research phase](#separation-only-research-phase-december-2026).

The current dataset (`Data/dataset_1`) contains three independent trajectories generated under the same simulator configuration with different random seeds.

| Trajectory | Recorded states | Graph transitions | Purpose |
|---|---:|---:|---|
| `boids_log_1` | 3,600 | 3,599 | Historical V1 and original V2 training |
| `boids_log_2` | 3,600 | 3,599 | Shared validation trajectory |
| `boids_log_3` | 10,001 | 10,000 | Current small/large V2 training |

The third trajectory was generated with seed `278419992`. The small model uses the first 3,599 transitions from run 3; the large model uses all 10,000. Both are evaluated on run 2, which is independent of the training trajectory.

Each state contains 36 boids and one predator (37 dynamic entities). The world uses wrap-around borders, so pairwise displacement uses toroidal/minimum-image geometry.

The split is by trajectory, not by randomly mixing training and validation timesteps.

---

## Research methodology

The current pipeline is:

```text
Pygame simulator
      |
      v
CSV / BIN trajectories + hidden-rule labels
      |
      v
preprocess.py
      |
      v
PyTorch trajectory tensors (.pt)
      |
      v
dataset.py
      |
      v
Directed graph at every timestep
      |
      v
BoidsGraphNet
      |
      +----> predicted delta velocity
      |
      +----> learned edge interactions
      |
      v
Post-training comparison against simulator rule labels
```

The important distinction is between **training information** and

**evaluation information**.

---

## Data leakage prevention

The simulator logs known interaction neighborhoods:

-   `separation`

-   `cohesion`

-   `alignment`

-   `predator_avoid`

-   `obstacle_avoid`

-   `obstacle_contact`

These fields are retained during preprocessing as ground truth for later

scientific analysis.

They are **not supplied as model inputs**.

The GNN therefore cannot simply read that two agents are alignment

neighbors. It must infer useful interaction structure from positions,

velocities, entity types, leader state, and pairwise relative features.

This is essential to the current rule-recovery experiment.

---

## Preprocessing

`preprocess.py` converts each raw CSV trajectory into a PyTorch `.pt`

file.

The processed representation stores:

-   positions

-   velocities

-   entity types

-   entity IDs

-   leader flags

-   target velocity changes

-   simulator ground-truth interaction lists

-   obstacle events/configuration information as needed

The target is calculated as:

\\[ \Delta v(t)=v(t+1)-v(t) \\]

### Observed preprocessing output

```text
Timesteps: 3600
Dynamic entities: 37
positions: (3600, 37, 2)
velocities: (3600, 37, 2)
delta_velocity: (3599, 37, 2)
```

There are 3,599 supervised transitions because a 3,600-state trajectory

contains 3,599 adjacent (t \rightarrow t+1) transitions.

---

## Graph construction

`dataset.py` turns each timestep into a directed graph.

### Nodes

Each dynamic entity is a node.

The current normalized node feature vector has seven values:

```text
[
    x / WORLD_WIDTH,
    y / WORLD_HEIGHT,
    vx / 5.0,
    vy / 5.0,
    is_boid,
    is_predator,
    is_leader
]
```

Entity type is represented with explicit boid/predator indicators rather

than an arbitrary scalar category.

### Edges

The graph is currently fully connected and directed, excluding

self-edges.

With 37 entities:

\\[ 37(37-1)=1332 \\]

directed edges are created per timestep.

An edge is interpreted as:

\\[ j \rightarrow i \\]

where (j) is the sender and (i) is the receiver.

The fully connected graph is intentional: using the simulator's known

behavior radii to pre-filter edges could leak information about the

hidden rules being investigated.

### Edge features

For every directed pair, the current edge features are:

```text
[
    wrapped_dx / WORLD_WIDTH,
    wrapped_dy / WORLD_HEIGHT,
    relative_vx / 5.0,
    relative_vy / 5.0,
    distance / max(WORLD_WIDTH, WORLD_HEIGHT)
]
```

The relative position uses wrap-aware minimum-image geometry.

### Observed graph-construction output

```text
Loaded 3599 graph samples.
Node features shape: torch.Size([37, 7])
Edge index shape: torch.Size([2, 1332])
Edge features shape: torch.Size([1332, 5])
Target shape: torch.Size([37, 2])
Boid mask shape: torch.Size([37])
Number of boids: 36
First node:
tensor([ 0.1435,  0.0954, -0.1010,  0.3105,  1.0000,  0.0000,  1.0000])
First 5 edges:
tensor([[1, 2, 3, 4, 5],
        [0, 0, 0, 0, 0]])
First 5 edge features:
tensor([[ 0.2804,  0.3885,  0.0164,  0.0049,  0.3967],
        [-0.4299, -0.4095,  0.2336, -0.0121,  0.5218],
        [ 0.0413,  0.4510,  0.4218, -0.2501,  0.3283],
        [ 0.2577,  0.1349, -0.7401, -0.8459,  0.2755],
        [ 0.4305, -0.2515,  0.0402, -0.7510,  0.4673]])
First target delta-v:
tensor([3.9664, 0.1371])
```

---

## Prediction target

The current model predicts:

\\[ \widehat{\Delta v_i} \\]

rather than directly predicting absolute next position.

This makes the learning problem more closely related to the

interaction-induced change in motion.

The training loss is mean squared error on boid targets. Predator nodes

are still present in the graph and can send messages to boids, but the

current primary loss is masked to boids.

---

## Model V1: baseline message-passing GNN

The first model used a conventional edge-message + node-update

structure.

For each directed edge:

\\[ m\\\\_{j\rightarrow i} =

\text{EdgeModel}(h_i,h_j,e\\\\_{ji}) \\]

Incoming messages were summed:

\\[ M_i=\sum*\\*j m\\**{j\rightarrow i} \\]

A nonlinear node network then produced the final prediction:

\\[ \widehat{\Delta v_i} = \text{NodeModel}(h_i,M_i) \\]

### V1 edge network

```text
Linear(19, 64)
ReLU
Linear(64, 64)
ReLU
Linear(64, 2)
```

The 19 input values are:

-   7 receiver-node features

-   7 sender-node features

-   5 edge features

### V1 node network

```text
Linear(9, 64)
ReLU
Linear(64, 64)
ReLU
Linear(64, 2)
```

### Initial forward-pass check

After feature normalization:

```text
Predicted delta velocity: torch.Size([37,2])
Learned edge interactions: torch.Size([1332,2])
First predicted delta-v:
tensor([-0.1191, 0.0606], grad_fn=\\\<SelectBackward0>)
Actual delta-v:
tensor([3.9664, 0.1371])
First 5 learned interactions:
tensor([[ 0.0718, -0.0679],
        [ 0.0856, -0.0889],
        [ 0.0643, -0.1141],
        [ 0.0130, -0.1090],
        [ 0.0615, -0.1397]], grad_fn=\\\<SliceBackward0>)
```

### Interpretability problem in V1

Although `EdgeModel` outputs two numbers per edge, those numbers are

passed through another nonlinear `NodeModel`.

Therefore, the V1 edge message is best interpreted as a **2-D latent

message**, not as a literal physical or behavioral (\Delta v)

contribution.

This motivated V2.

---

## Model V2: directly additive edge interactions

V2 constrains the architecture so that edge outputs contribute directly

to the final predicted velocity change.

For each edge:

\\[ m\\\\_{j\rightarrow i} =

\text{EdgeModel}(h_i,h_j,e\\\\_{ji}) \\]

The final prediction is:

\\[ \widehat{\Delta v_i} = s_i+\sum\\*j

m\\*{j\rightarrow i} \\]

where:

-   (m\\\\_{j\rightarrow i}) is the learned pairwise interaction

    contribution

-   (s_i) is a learned self/external-dynamics contribution

There is **no nonlinear NodeModel after edge aggregation**.

### Why include a self model?

Not every velocity change can be attributed to another dynamic entity.

For example:

-   leaders can wander,

-   leaders can follow waypoints,

-   external/border effects can influence motion,

-   some dynamics may not be represented by another dynamic node.

Without a self term, the model could be forced to falsely assign

autonomous/external acceleration to neighboring agents.

The decomposition is therefore:

```text
predicted delta-v
    =
self/external contribution
    +
sum of pairwise edge contributions
```

This makes the edge outputs substantially more interpretable than in V1.

---

## Training and validation

| Parameter | Small V2 | Large V2 |
|---|---|---|
| Training trajectory | `boids_log_3.pt` | `boids_log_3.pt` |
| Training samples | 3,599 | 10,000 |
| Validation trajectory | `boids_log_2.pt` | `boids_log_2.pt` |
| Validation samples | 3,599 | 3,599 |
| Epochs | 30 | 30 |
| Batch size | 32 | 32 |
| Learning rate | 0.001 | 0.001 |
| Optimizer | Adam | Adam |
| Loss | Boid-masked MSE | Boid-masked MSE |
| Batches per epoch | 113 | 313 |
| Checkpoint | `boids_gnn_v2_small.pt` | `boids_gnn_v2_large.pt` |

Both models use the same architecture and initialization seed. The best checkpoint is selected using validation MSE. Graphs are manually batched as disconnected components with offset edge indices. A full batch contains 1,184 nodes and 42,624 directed edges.

The loss averages squared prediction errors across both velocity components of all selected boids. Predator nodes participate in message passing but are excluded from the primary loss.

The original V1 and V2 experiments below used run 1 for training. The new comparison uses run 3, so the historical results are not a controlled dataset-size comparison with the new models.

---

## Experimental results

## V1 training output

```text
Epoch 01/20 | Train Loss: 0.173716 | Val Loss: 0.159290
  -> Saved best model (val loss = 0.159290)
Epoch 02/20 | Train Loss: 0.172775 | Val Loss: 0.158907
  -> Saved best model (val loss = 0.158907)
Epoch 03/20 | Train Loss: 0.171963 | Val Loss: 0.160088
Epoch 04/20 | Train Loss: 0.171054 | Val Loss: 0.158090
  -> Saved best model (val loss = 0.158090)
Epoch 05/20 | Train Loss: 0.169373 | Val Loss: 0.158048
  -> Saved best model (val loss = 0.158048)
Epoch 06/20 | Train Loss: 0.169128 | Val Loss: 0.161320
Epoch 07/20 | Train Loss: 0.168580 | Val Loss: 0.160108
Epoch 08/20 | Train Loss: 0.166705 | Val Loss: 0.153793
  -> Saved best model (val loss = 0.153793)
Epoch 09/20 | Train Loss: 0.164307 | Val Loss: 0.158033
Epoch 10/20 | Train Loss: 0.164715 | Val Loss: 0.159391
Epoch 11/20 | Train Loss: 0.166568 | Val Loss: 0.154999
Epoch 12/20 | Train Loss: 0.163971 | Val Loss: 0.162460
Epoch 13/20 | Train Loss: 0.167051 | Val Loss: 0.150297
  -> Saved best model (val loss = 0.150297)
Epoch 14/20 | Train Loss: 0.161534 | Val Loss: 0.149519
  -> Saved best model (val loss = 0.149519)
Epoch 15/20 | Train Loss: 0.160520 | Val Loss: 0.150191
Epoch 16/20 | Train Loss: 0.159778 | Val Loss: 0.149442
  -> Saved best model (val loss = 0.149442)
Epoch 17/20 | Train Loss: 0.159329 | Val Loss: 0.149158
  -> Saved best model (val loss = 0.149158)
Epoch 18/20 | Train Loss: 0.158352 | Val Loss: 0.150998
Epoch 19/20 | Train Loss: 0.158157 | Val Loss: 0.148340
  -> Saved best model (val loss = 0.148340)
Epoch 20/20 | Train Loss: 0.156881 | Val Loss: 0.149688
Best validation loss: 0.148340
Best model saved to: boids_gnn.pt
```

The best V1 checkpoint occurred at epoch 19.

---

## V1 predictive evaluation

The trained model was compared with a zero-change baseline that

predicts:

\\[ \widehat{\Delta v}=0 \\]

Observed output:

```text
\\============================================================
TRAINING TRAJECTORY
\\============================================================
GNN MSE:            0.156869
Zero-change MSE:    0.172467
MAE:                0.235893
RMSE:               0.396067
Improvement vs zero: 9.04%
\\============================================================
VALIDATION TRAJECTORY
\\============================================================
GNN MSE:            0.148019
Zero-change MSE:    0.158375
MAE:                0.226946
RMSE:               0.384733
Improvement vs zero: 6.54%
```

The model therefore learned predictive information beyond simply

assuming no velocity change.

Prediction accuracy alone, however, does not establish recovery of the

hidden interaction rules.

---

## V1 learned-interaction magnitude analysis

The magnitude of each learned edge message,

\\[ \|m\\\\_{j\rightarrow i}\|, \\]

was compared between simulator-labeled active and inactive rule edges.

Observed output:

```text
\\============================================================
LEARNED INTERACTION ANALYSIS
\\============================================================
Loading Data/dataset_1/processed/boids_log_2.pt
Loaded 3599 graph samples.
Loaded trained model.
Analyzing validation trajectory...
\\============================================================
RESULTS
\\============================================================
SEPARATION
------------------------------------------------------------
Active edges:   548844
Inactive edges: 3985896
Active mean magnitude:   0.071968
Active median magnitude: 0.062856
Inactive mean magnitude:   0.066336
Inactive median magnitude: 0.057318
Active / inactive ratio: 1.085x
COHESION
------------------------------------------------------------
Active edges:   2187022
Inactive edges: 2347718
Active mean magnitude:   0.071860
Active median magnitude: 0.062895
Inactive mean magnitude:   0.062507
Inactive median magnitude: 0.053962
Active / inactive ratio: 1.150x
ALIGNMENT
------------------------------------------------------------
Active edges:   3197144
Inactive edges: 1337596
Active mean magnitude:   0.071615
Active median magnitude: 0.062334
Inactive mean magnitude:   0.056029
Inactive median magnitude: 0.049289
Active / inactive ratio: 1.278x
PREDATOR_AVOID
------------------------------------------------------------
Active edges:   24804
Inactive edges: 104760
Active mean magnitude:   0.060814
Active median magnitude: 0.058683
Inactive mean magnitude:   0.059830
Inactive median magnitude: 0.054565
Active / inactive ratio: 1.016x
\\============================================================
ANALYSIS COMPLETE
\\============================================================
```

Alignment-active edges had the largest magnitude difference in V1, but

magnitude alone is not enough to show that a learned interaction

represents the alignment rule. Distance and other correlated features

can confound this analysis.

---

## V1 learned-interaction direction analysis

Cosine similarity was used to compare each learned edge-message

direction with a simple expected rule direction.

Expected pairwise directions:

-   separation: away from the sender

-   cohesion: toward the sender

-   alignment: toward (v_j-v_i)

-   predator avoidance: away from the predator

Cosine similarity interpretation:

```text
+1.0  same direction
 0.0  no directional relationship
-1.0  opposite direction
```

Observed V1 output:

```text
\\============================================================
LEARNED INTERACTION DIRECTION ANALYSIS
\\============================================================
Loading Data/dataset_1/processed/boids_log_2.pt
Loaded 3599 graph samples.
Analyzing learned interaction directions...
Timestep 0/3599
Timestep 500/3599
Timestep 1000/3599
Timestep 1500/3599
Timestep 2000/3599
Timestep 2500/3599
Timestep 3000/3599
Timestep 3500/3599
\\============================================================
DIRECTION RESULTS
\\============================================================
SEPARATION — expected away from neighbor
------------------------------------------------------------
Samples: 548844
Mean cosine similarity:   -0.028537
Median cosine similarity: -0.055055
Positive direction:       48.31%
Cosine > 0.5:             31.69%
COHESION — expected toward neighbor
------------------------------------------------------------
Samples: 2187022
Mean cosine similarity:   0.049915
Median cosine similarity: 0.098759
Positive direction:       53.20%
Cosine > 0.5:             35.79%
ALIGNMENT — expected toward relative velocity
------------------------------------------------------------
Samples: 3196974
Mean cosine similarity:   0.002271
Median cosine similarity: 0.061288
Positive direction:       51.57%
Cosine > 0.5:             36.36%
PREDATOR AVOIDANCE — expected away from predator
------------------------------------------------------------
Samples: 24804
Mean cosine similarity:   -0.123606
Median cosine similarity: -0.284512
Positive direction:       41.65%
Cosine > 0.5:             29.39%
\\============================================================
ANALYSIS COMPLETE
\\============================================================
```

These values showed that V1's latent edge messages were not directly

directionally interpretable.

---

## V2 training output

V2 removed the nonlinear node transformation after aggregation and made

pairwise edge outputs directly additive.

Observed training output:

```text
\\============================================================
BOIDS GRAPHNET BATCHED TRAINING
\\============================================================
Loading training data...
Loading Data/dataset_1/processed/boids_log_1.pt
Loaded 3599 graph samples.
Loading validation data...
Loading Data/dataset_1/processed/boids_log_2.pt
Loaded 3599 graph samples.
Batch size: 32
Training batches per epoch: 113
Epoch 01/30 | Train Loss: 0.623444 | Val Loss: 0.318476
  -> Saved best model (val loss = 0.318476)
Epoch 02/30 | Train Loss: 0.237553 | Val Loss: 0.199539
  -> Saved best model (val loss = 0.199539)
Epoch 03/30 | Train Loss: 0.196867 | Val Loss: 0.181010
  -> Saved best model (val loss = 0.181010)
Epoch 04/30 | Train Loss: 0.185114 | Val Loss: 0.181509
Epoch 05/30 | Train Loss: 0.179213 | Val Loss: 0.176327
  -> Saved best model (val loss = 0.176327)
Epoch 06/30 | Train Loss: 0.174430 | Val Loss: 0.174320
  -> Saved best model (val loss = 0.174320)
Epoch 07/30 | Train Loss: 0.171800 | Val Loss: 0.170218
  -> Saved best model (val loss = 0.170218)
Epoch 08/30 | Train Loss: 0.170759 | Val Loss: 0.166003
  -> Saved best model (val loss = 0.166003)
Epoch 09/30 | Train Loss: 0.170811 | Val Loss: 0.167245
Epoch 10/30 | Train Loss: 0.172023 | Val Loss: 0.167337
Epoch 11/30 | Train Loss: 0.172923 | Val Loss: 0.168831
Epoch 12/30 | Train Loss: 0.171814 | Val Loss: 0.171617
Epoch 13/30 | Train Loss: 0.170969 | Val Loss: 0.168125
Epoch 14/30 | Train Loss: 0.170216 | Val Loss: 0.165482
  -> Saved best model (val loss = 0.165482)
Epoch 15/30 | Train Loss: 0.170162 | Val Loss: 0.169334
Epoch 16/30 | Train Loss: 0.169632 | Val Loss: 0.162513
  -> Saved best model (val loss = 0.162513)
Epoch 17/30 | Train Loss: 0.170300 | Val Loss: 0.157894
  -> Saved best model (val loss = 0.157894)
Epoch 18/30 | Train Loss: 0.166960 | Val Loss: 0.158907
Epoch 19/30 | Train Loss: 0.167480 | Val Loss: 0.156517
  -> Saved best model (val loss = 0.156517)
Epoch 20/30 | Train Loss: 0.166084 | Val Loss: 0.157299
Epoch 21/30 | Train Loss: 0.166642 | Val Loss: 0.158135
Epoch 22/30 | Train Loss: 0.167463 | Val Loss: 0.162753
Epoch 23/30 | Train Loss: 0.172398 | Val Loss: 0.161651
Epoch 24/30 | Train Loss: 0.168152 | Val Loss: 0.169905
Epoch 25/30 | Train Loss: 0.166971 | Val Loss: 0.156796
Epoch 26/30 | Train Loss: 0.164412 | Val Loss: 0.159909
Epoch 27/30 | Train Loss: 0.166072 | Val Loss: 0.154012
  -> Saved best model (val loss = 0.154012)
Epoch 28/30 | Train Loss: 0.166742 | Val Loss: 0.161124
Epoch 29/30 | Train Loss: 0.161917 | Val Loss: 0.166094
Epoch 30/30 | Train Loss: 0.161831 | Val Loss: 0.169504
\\============================================================
TRAINING COMPLETE
\\============================================================
Best validation loss: 0.154012
Best model saved to: boids_gnn_v2.pt
```

V2's best validation MSE was only modestly higher than V1's best

validation MSE while imposing a substantially stronger interpretability

constraint.

  Model     Best validation MSE

**\  ------- ---------------------**

  V1                   0.148340

  V2                   0.154012

Relative increase from V1 to V2 is approximately 3.8%.

---

## V2 learned-interaction magnitude analysis

Observed output:

```text
\\============================================================
LEARNED INTERACTION ANALYSIS
\\============================================================
Loading Data/dataset_1/processed/boids_log_2.pt
Loaded 3599 graph samples.
Loaded trained model.
Analyzing validation trajectory...
\\============================================================
RESULTS
\\============================================================
SEPARATION
------------------------------------------------------------
Active edges:   548844
Inactive edges: 3985896
Active mean magnitude:   0.006114
Active median magnitude: 0.005186
Inactive mean magnitude:   0.006726
Inactive median magnitude: 0.005801
Active / inactive ratio: 0.909x
COHESION
------------------------------------------------------------
Active edges:   2187022
Inactive edges: 2347718
Active mean magnitude:   0.006218
Active median magnitude: 0.005330
Inactive mean magnitude:   0.007056
Inactive median magnitude: 0.006097
Active / inactive ratio: 0.881x
ALIGNMENT
------------------------------------------------------------
Active edges:   3197144
Inactive edges: 1337596
Active mean magnitude:   0.006373
Active median magnitude: 0.005469
Inactive mean magnitude:   0.007317
Inactive median magnitude: 0.006318
Active / inactive ratio: 0.871x
PREDATOR_AVOID
------------------------------------------------------------
Active edges:   24804
Inactive edges: 104760
Active mean magnitude:   0.027129
Active median magnitude: 0.026851
Inactive mean magnitude:   0.026549
Inactive median magnitude: 0.024708
Active / inactive ratio: 1.022x
\\============================================================
ANALYSIS COMPLETE
\\============================================================
```

Magnitude alone did not separate active boid-rule edges in V2. This

reinforces the need to inspect **direction**, not only magnitude.

---

## V2 learned-interaction direction analysis

Observed output:

```text
\\============================================================
LEARNED INTERACTION DIRECTION ANALYSIS
\\============================================================
Loading Data/dataset_1/processed/boids_log_2.pt
Loaded 3599 graph samples.
Analyzing learned interaction directions...
Timestep 0/3599
Timestep 500/3599
Timestep 1000/3599
Timestep 1500/3599
Timestep 2000/3599
Timestep 2500/3599
Timestep 3000/3599
Timestep 3500/3599
\\============================================================
DIRECTION RESULTS
\\============================================================
SEPARATION — expected away from neighbor
------------------------------------------------------------
Samples: 548844
Mean cosine similarity:   -0.009788
Median cosine similarity: -0.019197
Positive direction:       49.29%
Cosine > 0.5:             30.92%
COHESION — expected toward neighbor
------------------------------------------------------------
Samples: 2187022
Mean cosine similarity:   0.036265
Median cosine similarity: 0.069734
Positive direction:       52.24%
Cosine > 0.5:             34.55%
ALIGNMENT — expected toward relative velocity
------------------------------------------------------------
Samples: 3196974
Mean cosine similarity:   0.540992
Median cosine similarity: 0.910754
Positive direction:       79.68%
Cosine > 0.5:             72.48%
PREDATOR AVOIDANCE — expected away from predator
------------------------------------------------------------
Samples: 24804
Mean cosine similarity:   0.152166
Median cosine similarity: 0.235496
Positive direction:       60.68%
Cosine > 0.5:             36.87%
\\============================================================
ANALYSIS COMPLETE
\\============================================================
```

---

## V1 vs V2 directional comparison

**\  ------------------------------------------------------------------------**

  Rule         V1 mean cosine V2 mean cosine    V2 positive   V2 cosine \>

                                                  direction            0.5

**\  ------------ -------------- -------------- -------------- --------------**

  Separation        -0.028537      -0.009788         49.29%         30.92%

  Cohesion           0.049915       0.036265         52.24%         34.55%

  Alignment          0.002271   **0.540992**     **79.68%**     **72.48%**

  Predator          -0.123606   **0.152166**     **60.68%**         36.87%

  avoidance                                                \ 

**  ------------------------------------------------------------------------**

The largest change is alignment:

```text
V1 alignment mean cosine: 0.002271
V2 alignment mean cosine: 0.540992
V2 alignment median:      0.910754
V2 positive direction:    79.68%
V2 cosine > 0.5:          72.48%
```

This is the strongest current interpretability result.

A careful statement of the result is:

> **The directly additive V2 model learned edge interactions that are

> strongly aligned with the simulator's hidden alignment behavior,

> despite not receiving alignment-neighbor labels during training.**

This is evidence of learned latent interaction structure. It is **not

yet proof** that the model has uniquely recovered the simulator's

complete symbolic alignment rule.

Predator avoidance also changes from a negative V1 mean cosine to a

positive V2 mean cosine, but the signal is substantially weaker than

alignment.

Separation and cohesion remain close to zero and are not currently

directionally resolved.

---

## V2 dataset-size experiment: 3,599 vs 10,000 graphs

### Predictive performance

| Metric | Small V2 | Large V2 |
|---|---:|---:|
| Best validation MSE | 0.160305 | 0.141620 |

The large model achieved an **11.66% reduction in validation MSE** relative to the small model. Both models were evaluated on the same validation trajectory. The larger model also received more optimizer updates under the fixed epoch schedule.

### Learned interaction magnitude

The ratio is the mean L2 norm of active edge messages divided by the mean L2 norm of inactive edge messages for each rule. Simulator labels are used only for evaluation.

| Rule | Active edges | Inactive edges | Small active mean | Small inactive mean | Small ratio | Large active mean | Large inactive mean | Large ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Separation | 548844 | 3985896 | 0.008316 | 0.008713 | 0.954x | 0.010104 | 0.008380 | 1.206x |
| Cohesion | 2187022 | 2347718 | 0.008049 | 0.009239 | 0.871x | 0.009257 | 0.007966 | 1.162x |
| Alignment | 3197144 | 1337596 | 0.008190 | 0.009800 | 0.836x | 0.009149 | 0.007250 | 1.262x |
| Predator avoidance | 24804 | 104760 | 0.027122 | 0.021993 | 1.233x | 0.017113 | 0.014530 | 1.178x |

The large model has ratios above 1 for all four rules. This indicates greater average message magnitude on active edges, not necessarily recovery of the corresponding rule.

### Learned interaction direction

Cosine similarity compares each active edge message with the expected pairwise rule direction. Near-zero vectors are excluded.

| Rule | Model | Samples | Mean cosine | Median cosine | Positive direction | Cosine > 0.5 |
|---|---|---:|---:|---:|---:|---:|
| Separation | Small | 548844 | -0.012231 | -0.026316 | 49.22% | 33.20% |
| Separation | Large | 548844 | 0.013065 | 0.023553 | 50.80% | 32.95% |
| Cohesion | Small | 2187022 | 0.032147 | 0.066051 | 52.10% | 35.63% |
| Cohesion | Large | 2187022 | 0.011217 | 0.021692 | 50.69% | 33.79% |
| Alignment | Small | 3196973 | 0.209251 | 0.382613 | 63.59% | 43.99% |
| Alignment | Large | 3196974 | 0.477978 | 0.773197 | 78.39% | 65.64% |
| Predator avoidance | Small | 24804 | -0.047780 | -0.062535 | 47.75% | 28.68% |
| Predator avoidance | Large | 24804 | -0.244161 | -0.390900 | 33.91% | 19.38% |

Alignment shows the clearest improvement within the dataset-size experiment. Separation and cohesion remain near zero, while predator avoidance becomes more negatively aligned. The historical V2 model achieved an alignment mean cosine of 0.540992 on a different training trajectory, so the new large model is not the best directional result across all experiments.

---

## Separation-only research phase (December 2026)

**Status:** Completed initial separation ablations and V3 gate diagnostics. Separation has not been recovered. The next task is a small-subset overfitting diagnostic, not another full training run.

### Dataset design

| Dataset | Simulator | Training states / transitions | Validation states / transitions | Entities |
|---|---|---|---|---|
| 10 | Original | 10,001 / 10,000 | 3,600 / 3,599 | 36 boids |
| 11 | Controlled | 10,001 / 10,000 | 3,600 / 3,599 | 36 boids |

Both use training seed `12345`, validation seed `54321`, separation radius 35 pixels, separation weight 0.02, wrap borders, and no leaders or predators. Cohesion, alignment, leader following, wandering, waypoint and predator avoidance weights are zero. No obstacle events were observed in the original separation training run. The graph has 1,260 directed edges per state, with no self-edges. Rule labels are evaluation-only; disabled rules may still have logged neighbor lists.

### Controlled simulator implementation

`Pygame-Boids-Controlled.py` preserves the original simulator separately and changes three mechanisms: synchronous boid updates from copies of the same pre-update state, minimum-image displacement for separation and neighborhood detection, and removal of boid speed clamping. `Experiments.py --controlled` selects this simulator. Use the flag again when adding runs; simulator selection is not stored in the configuration JSON. The deep-copy implementation is computationally expensive. Other rule implementations have not yet been adapted or verified for controlled experiments.

For wrapped sender-minus-receiver displacement $d_{ji}$, the controlled separation target is

$$\Delta v_i=-0.02\sum_{j\ne i,\;\|d_{ji}\|<35}d_{ji}.$$

`verify_separation.py` independently reconstructs this equation from logged positions and compares it with observed velocity differences. This uses the known rule for verification only, not training.

| Verification metric | Training | Validation |
|---|---:|---:|
| MSE | 0.0000000002 | 0.0000000001 |
| MAE | 0.0000032626 | 0.0000025927 |
| Maximum absolute error | 0.0001000000 | 0.0001000000 |
| Active boid transitions | 35,229 | 9,965 |
| Inactive boid transitions | 324,771 | 119,599 |
| Active fraction | 9.79% | 7.69% |
| Inactive target MSE | 0 (reported precision) | 0 (reported precision) |
| Minimum speed | 0.015440 | 0.015948 |
| Maximum speed | 14.346033 | 10.094008 |
| Mean speed | 3.197378 | 2.645390 |
| Median speed | 2.777739 | 2.413557 |

Agreement is consistent with CSV rounding. The original dataset had 11,438 active boid records out of 360,036 recorded training states (3.18%); this is a state count, not an edge count. The controlled changes were made together, so their individual effects cannot be isolated.

### Weighted loss (V2)

The weighted experiment uses dataset 11 and the unchanged V2 architecture. A boid target with L2 norm greater than `1e-6` receives weight 10; all others receive weight 1. The training objective is the weighted sum of per-node component-averaged squared errors divided by the sum of weights. This uses observed velocity changes, not simulator neighbor labels. Validation and checkpoint selection remain ordinary MSE.

### Model V3: learnable interaction gate

`model_v3.py` retains the V2 EdgeModel (19 → 64 → 64 → 2) and SelfModel (7 → 32 → 32 → 2). A separate GateModel receives the same 19 edge inputs and uses 19 → 32 → 32 → 1 with ReLU hidden layers and sigmoid output.

$$g_{ji}=\sigma(\mathrm{GateMLP}(h_i,h_j,e_{ji}))$$

$$\widehat{\Delta v_i}=s_i+\sum_{j\ne i}g_{ji}m_{ji}$$

The returned edge messages are the gated vectors. No known radius, neighbor labels, or sparsity penalty is supplied. A gate can change magnitude but cannot directly rotate a message. Gate and edge networks can compensate for each other, so the decomposition is not uniquely identifiable.

`test_model_v3.py` verified shapes `[36,7]` (nodes), `[1260,5]` (edge features), `[36,2]` (prediction), `[1260,2]` (messages), `[1260,1]` (gates). All three modules had finite, nonzero gradients. Initial first-graph gate min/max/mean were 0.5093764 / 0.5369071 / 0.5255321; initial loss was 1.43858850.

### Separation prediction results

All four large experiments use 10,000 training graphs, 3,599 validation graphs, 30 epochs, batch size 32, Adam, learning rate 0.001 and seed 42. V3 adds parameters and changes initialization order. Checkpoints are selected by unweighted validation MSE.

| Experiment | Dataset | Validation MSE | Zero baseline | Improvement |
|---|---:|---:|---:|---:|
| V2 separation | 10 | 0.00841447 | 0.00749582 | -12.26% |
| V2 controlled | 11 | 0.01346875 | 0.01316324 | -2.32% |
| V2 weighted | 11 | 0.01385765 | 0.01316324 | -5.28% |
| V3 gated | 11 | 0.01317146 | 0.01316324 | -0.06% |

| Experiment | Active count | Active model MSE | Active zero MSE | Active improvement | Inactive count | Inactive model MSE | Inactive zero MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 separation | 6949 | 0.12240322 | 0.12273256 | +0.27% | 122615 | 0.00196878 | 0.00098546 |
| V2 controlled | 9965 | 0.17102504 | 0.17100110 | -0.01% | 119599 | 0.00032967 | 0 |
| V2 weighted | 9965 | 0.17108603 | 0.17100110 | -0.05% | 119599 | 0.00074572 | 0 |
| V3 gated | 9965 | 0.17092219 | 0.17100110 | +0.05% | 119599 | 0.00001546 | 0 |

Inactive percentage improvement against a zero baseline is undefined for dataset 11. V3 reduces inactive error by 95.31% relative to V2 controlled, but active error is essentially unchanged. Overall training-script MSE averages batch losses; grouped analysis averages individual boid errors, so totals need not match exactly. Raw MSE across datasets 10 and 11 is not directly comparable.

### Separation edge magnitude and direction

| Experiment | Active edges | Inactive edges | Active mean | Active median | Inactive mean | Inactive median | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 separation | 7168 | 4527572 | 0.007346 | 0.007141 | 0.007140 | 0.007060 | 1.029x |
| V2 controlled | 10222 | 4524518 | 0.008681 | 0.007881 | 0.008317 | 0.007620 | 1.044x |
| V3 gated | 10222 | 4524518 | 0.000555 | 0.000309 | 0.000351 | 0.000207 | 1.580x |

| Experiment | Samples | Mean cosine | Median cosine | Positive | Cosine > 0.5 |
|---|---:|---:|---:|---:|---:|
| V2 separation | 7168 | 0.016978 | 0.020110 | 50.77% | 35.03% |
| V2 controlled | 10222 | 0.013680 | 0.019201 | 50.50% | 33.44% |
| V3 gated | 10222 | 0.061279 | 0.137554 | 54.51% | 36.32% |

Weighted-model edge magnitude and direction analyses are **pending**. Cohesion and alignment outputs from these runs are not evidence of recovery because their forces were disabled. V3 improves the ratio but reduces active and inactive magnitudes by approximately 93.61% and 95.78%, respectively, compared with V2 controlled. Direction remains weak.

### Learned gate analysis

`analyze_gates.py` evaluates the trained V3 gate on dataset 11 validation edges.

| Metric | Active | Inactive |
|---|---:|---:|
| Samples | 10222 | 4524518 |
| Mean | 0.02973044 | 0.01864923 |
| Median | 0.02371044 | 0.01479077 |
| Minimum | 0.00106681 | 0.00057353 |
| Maximum | 0.22676377 | 0.32237363 |
| Below 0.1 | 98.30% | 99.72% |
| Above 0.5 | 0.00% | 0.00% |

Active/inactive mean gate ratio: **1.5942x**. Both groups are strongly suppressed, consistent with gate collapse. This is not proof that gating alone caused the prediction behavior: raw edge messages and self contributions may also compensate.

### Reproduction commands

The experiment used Python 3.11 with Pygame 2.6.1 for simulation and a Python 3.14 virtual environment with PyTorch for learning. The following PowerShell command creates a new dataset; its number depends on existing folders. To reproduce dataset 11 exactly, retain its saved configuration and use the controlled simulator and original seeds.

```powershell
py -3.11 Experiments.py --controlled --steps 10001 --seed 12345 `
    --set SEPARATION_WEIGHT=0.02 --set SEPARATION_RADIUS=35 `
    --set COHESION_WEIGHT=0 --set ALIGNMENT_WEIGHT=0 `
    --set NUM_LEADERS=0 --set LEADER_FOLLOW_WEIGHT=0 `
    --set LEADER_WANDER_FORCE=0 --set WAYPOINT_WEIGHT=0 `
    --set NUM_PREDATORS=0 --set PREDATOR_AVOID_WEIGHT=0 `
    --set MIN_SPEED=1 --set MAX_SPEED=4 --set BORDER_MODE=wrap
py -3.11 Experiments.py --controlled --add Data/dataset_11 --steps 3600 --seed 54321
python preprocess.py Data/dataset_11
python train.py --size large --experiment separation
python train.py --size large --experiment separation_controlled
python train.py --size large --experiment separation_weighted
python test_model_v3.py
python train.py --size large --experiment separation_gated
python analyze_prediction_error.py
python analyze_interactions.py --model large --experiment separation_gated
python analyze_directions.py --model large --experiment separation_gated
python analyze_gates.py
```

The `separation` training command requires preprocessed dataset 10 (original simulator, same explicit overrides, no `--controlled`). Do not regenerate existing runs accidentally. `verify_separation.py` and `analyze_prediction_error.py` use configured paths; verify these before running. At the stopping point the prediction-error script selects V3. The weighted edge-analysis CLI option has not been implemented. Checkpoints:

- `boids_gnn_v2_separation_large.pt`
- `boids_gnn_v2_separation_controlled_large.pt`
- `boids_gnn_v2_separation_weighted_large.pt`
- `boids_gnn_v3_separation_gated_large.pt`

### Findings, limitations and next starting point

The controlled simulator verifies the target dynamics, but none of the separation models beats its zero baseline overall. V3 is closest and reduces inactive error substantially, without meaningful active-rule recovery. Only 0.225% of dataset 11 validation edges are active (about 443 inactive per active edge). The normalized separation radius is 35/900 = 0.03889. Extreme imbalance, feature scaling, sequential training batches, and non-identifiability of self/edge/gate contributions are hypotheses requiring separate tests, not established causes. Validation trajectories are used for checkpoint selection, and results lack replicated seeds and independent test trajectories.

**Resume here:** create a separate `test_overfit.py` (not yet implemented), select 32 training graphs with nonzero observed velocity changes, repeatedly optimize V3 on those same graphs, and compare training MSE with the zero baseline and inspect active/inactive errors and edge directions. A successful fit establishes capacity on that subset, not generalization or unique rule recovery. A failed fit motivates optimization and scaling checks. Then test feature scaling and removal of SelfModel separately, keeping the existing checkpoints intact. Consider V4 only after diagnostics. Finish weighted edge analyses, replicate with matched update budgets and independent test trajectories, and verify other isolated rules before extending to mixed behaviors or Isaac Sim.

---

## Interpretation of current results

### 1. The GNN learns predictive dynamics

V1 reduced validation MSE relative to the zero-change baseline:

```text
Zero-change validation MSE: 0.158375
V1 GNN validation MSE:      0.148019
Improvement:                 6.54%
```

Therefore, the model is learning information useful for predicting

changes in motion.

### 2. Predictive performance does not automatically produce interpretable messages

V1 predicted well, but its learned edge messages had near-zero

directional agreement with the known rules.

This demonstrates an important distinction:

```text
good prediction != interpretable latent interaction
```

### 3. Architectural constraints changed the learned representation

V2 removed the nonlinear node transformation after edge aggregation.

Its prediction performance remained close to V1, but alignment

interpretability changed dramatically:

\\[ 0.002271 \rightarrow 0.540992 \\]

in mean directional cosine similarity.

This suggests that forcing edge outputs to directly contribute to

(\Delta v) can make learned interactions more

physically/behaviorally meaningful.

### 4. Alignment is currently the clearest recovered structure

Alignment naturally relates to pairwise relative velocity:

\\[ v_j-v_i \\]

which is directly represented in the edge features.

The V2 alignment result is therefore consistent with the model learning

a pairwise interaction associated with velocity matching.

### 5. Separation and cohesion are harder to identify in the mixed system

Separation and cohesion can operate on the same pair of boids while

producing opposing positional tendencies:

```text
separation -> away from neighbor
cohesion   -> toward neighbor
```

The current edge network produces one net 2-D interaction vector per

pair.

Therefore, overlapping rules may be combined into a single net

contribution rather than represented as independently identifiable

mechanisms.

This is one reason the current results should not be interpreted as

proof that separation or cohesion cannot be learned.

---

## Limitations

### Fixed epoch budget and limited replication

The large model receives 9,390 optimizer updates versus 3,390 for the small model. Dataset size and optimization budget are therefore confounded. Repeat across seeds and match optimizer updates before attributing the improvement to dataset size alone. The shared validation trajectory is also used for checkpoint selection; a separate test trajectory would provide a stronger final evaluation.

### Pairwise reference directions

Cohesion toward an individual neighbor is a proxy for the simulator's neighborhood-level behavior. Overlapping rules and the non-unique decomposition into self and edge contributions limit claims of exact rule recovery. Edge samples within a trajectory are correlated and should not be treated as independent experimental replicates.

The original multi-rule experiment is an early research result and has several

important limitations.

### Same-configuration validation

Training and validation use different random seeds but the same

simulator configuration.

This tests new-trajectory generalization, not generalization to

completely different behavior parameters.

### Limited configuration coverage

A larger study should train/evaluate across many randomized

configurations.

### Rule overlap creates an identifiability problem

Multiple behavioral rules may be active for the same pair

simultaneously. The observed trajectory contains the net effect.

### Edge messages are not symbolic rules

Even in V2, the model learns continuous vector contributions. Recovering

a symbolic equation or exact simulator coefficient requires additional

analysis.

### Self/external dynamics are grouped together

The V2 self model can absorb leader behavior, waypoint effects, border

effects, or other unmodeled dynamics. Future versions may explicitly

represent some of these external influences.

### Obstacles are not yet the main focus of the reported GNN experiment

The simulator logs obstacle behavior, but the current reported

interaction analysis focuses on boid-boid and predator-boid

interactions.

### Current world-size constants should eventually come from dataset metadata

The current graph implementation uses the known world dimensions for

wrap-aware displacement. For multi-configuration/generalized

experiments, these values should be stored/read systematically rather

than assumed.

---

## Next experiments

**Updated priority:** the separation-only ablation has been completed. Resume with the small-subset overfitting diagnostic described in the December 2026 phase above. The following earlier roadmap is retained for context and longer-term work.

Repeat the dataset-size comparison across random seeds and matched optimizer-update budgets. Include a predator-avoidance-focused ablation and evaluate on additional held-out trajectories.

The next priority is **controlled rule ablation**, not simply making the

network larger.

Suggested datasets:

```text
Experiment A: alignment only
Experiment B: separation only
Experiment C: cohesion only
Experiment D: separation + cohesion + alignment
Experiment E: full system
```

The GNN should still receive no rule-neighbor labels.

These experiments can answer:

1.  Can V2 recover alignment when alignment is isolated?

2.  Can V2 recover separation when no opposing cohesion force is

    present?

3.  Can V2 recover cohesion when isolated?

4.  Do separation/cohesion become non-identifiable only when rules

    overlap?

5.  Does predator avoidance become clearer with more predator

    interactions?

6.  How well do learned interactions generalize across simulator

    configurations?

Longer-term work includes:

-   multiple randomized configurations,

-   temporal message passing,

-   multi-step trajectory rollout,

-   explicit obstacle representations,

-   leader/waypoint modeling,

-   interaction clustering/decomposition,

-   coefficient/radius recovery,

-   comparison with additional GNN architectures,

-   integration with NVIDIA Isaac Sim for richer multi-agent

    environments.

---

## Research code layout

The research pipeline currently adds files such as:

```text
pyGame-Boids-GNN/
|
|-- Pygame-Boids-GNN.py / main.py
|-- config.py
|-- Experiments.py
|
|-- preprocess.py
|-- dataset.py
|-- model.py
|-- model_v1.py
|-- train.py
|-- evaluate.py
|-- analyze_interactions.py
|-- analyze_directions.py
|
|-- boids_gnn_v1.pt
|-- boids_gnn_v2.pt
|-- boids_gnn_v2_small.pt
|-- boids_gnn_v2_large.pt
|
`-- Data/
    `-- dataset_1/
        |-- config.json
        |-- config.txt
        |-- boids_log_1.csv
        |-- boids_log_1.bin
        |-- boids_log_2.csv
        |-- boids_log_2.bin
        `-- processed/
            |-- boids_log_1.pt
            `-- boids_log_2.pt
```

Exact simulator filename may depend on the current repository version;

`Experiments.py` should be treated as the source of truth for the

launched simulator entry point.

---

## Running the research pipeline

### 1. Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pygame torch
```

### 2. Generate trajectories

For a new dataset, generate the first two runs under the same configuration, then add the longer third run:

```powershell
python Experiments.py --steps 3600
python Experiments.py --add Data/dataset_1 --steps 3600
python Experiments.py --add Data/dataset_1 --steps 10001 --seed 278419992
```

These commands assume the first run creates `dataset_1` and the next two runs become runs 2 and 3. Do not rerun them if the required trajectories already exist. Exact reproduction requires the original configuration and seeds; a newly randomized configuration will not reproduce the reported results. Generated datasets are gitignored.

### 3. Preprocess

```powershell
python preprocess.py Data/dataset_1
```

Run 3 produces position and velocity tensors of shape `[10001, 37, 2]` and delta-velocity targets of shape `[10000, 37, 2]`.

### 4. Train both models

```powershell
python train.py --size small
python train.py --size large
```

### 5. Predictive evaluation

The training script reports best validation MSE. The historical `evaluate.py` script provides additional predictive metrics; verify its checkpoint and trajectory paths before using it for either new model.

### 6. Analyze interaction magnitude

```powershell
python analyze_interactions.py --model small
python analyze_interactions.py --model large
```

### 7. Analyze interaction direction

```powershell
python analyze_directions.py --model small
python analyze_directions.py --model large
```

---

# Simulator and dataset reference

The remainder of this README documents the simulator, controls,

configuration, experiment generator, and raw logging formats.

## What's simulated

Every boid follows the three classic flocking rules ---

\\\**\\\\**\\\**\\\\**separation\\\**\\\\**\\\**\\\\**, \\\**\\\\**\\\**\\\\**cohesion\\\**\\\\**\\\**\\\\**,

\\\**\\\\**\\\**\\\\**alignment\\\**\\\\**\\\**\\\\** --- computed against

every other boid within the relevant radius. On top of that:

-   \\\**\\\\**\\\**\\\\**Leaders & followers\\\**\\\\**\\\**\\\\** --- a subset of boids are

    designated leaders. Leaders wander and patrol a fixed list of

    `WAYPOINTS` in order (looping or holding at the last one). Followers

    steer toward whichever leader is nearest

    and within range, effectively letting the flock trace the leader's

    route without every boid needing waypoint logic.

-   \\\**\\\\**\\\**\\\\**Predators\\\**\\\\**\\\**\\\\** --- chase the nearest boid; boids flee any

    predator within their avoidance radius.

-   \\\**\\\\**\\\**\\\\**Obstacles\\\**\\\\**\\\**\\\\** --- placed live by clicking during the

    simulation (left-click to add, right-click to remove nearest,

    `X` to clear all). Boids and predators steer away from nearby

    obstacles (soft avoidance), and boids are hard-clamped

    to an obstacle's edge if they overlap it (predators have no

    collision resolution against obstacles).

-   \\\**\\\\**\\\**\\\\**World borders\\\**\\\\**\\\**\\\\** --- two modes: `wrap` (classic torus

    --- exit one edge, re-enter the opposite one) and `bounded`

    (soft steer-away near the edge, tangential-speed drag so entities

    can't glide along a wall, and a hard bounce at

    the wall itself so nothing stalls in a corner). Toggle live with

    `B`.

Every step, the full state of every boid and predator --- position,

velocity, current neighbor sets for each behavior

radius, leader/waypoint attachment, border mode --- is written to

`boids_log.csv` and `boids_log.bin`. Obstacles get a

`created`/`removed` event pair instead of a row every step, since they

don't move.

---

## Project structure

    main.py             The simulation itself (Pygame loop, Boid/Predator/Obstacle classes, logging).

    config.py            All tunable parameters. Every value can be overridden by an environment variable

                         (see Configuration below) -- this is what lets Experiments.py randomize a run

                         without editing this file.

    Experiments.py        Generates randomized configs, runs main.py headlessly, and organizes the

                         output into Data/dataset_N/ folders.

    Data/                 Generated datasets live here (gitignored -- see .gitignore).

      dataset_1/

        config.json       Machine-readable config for this dataset (used internally by --add).

        config.txt        Human-readable version of the same config, plus a log of every run.

        boids_log_1.csv

        boids_log_1.bin

        boids_log_2.csv   (etc. -- more generations under the SAME config)

        boids_log_2.bin

      dataset_2/           A different randomized config.

        ...

---

## Running the simulation directly

    python main.py

Opens a window, runs at 60 FPS, and records to `boids_log.csv` /

`boids_log.bin` next to `config.py` (this is the

original, non-experiment behavior --- nothing about `Experiments.py`

changes what happens if you just run `main.py`

with no environment variables set).

## Controls

\| Key / mouse \| Effect \|

\|----------------------\|------------------------------------------------------\|

\| `Space` \| Pause / resume \|

\| Left click \| Place an obstacle at the cursor \|

\| Right click \| Remove the nearest obstacle \|

\| `X` \| Remove all obstacles \|

\| `B` \| Toggle world border mode (`wrap` ↔ `bounded`) \|

\| `Esc` / close window \| Quit (flushes and closes the log files first)

\|

## Configuration

All tunables live in `config.py`, grouped into: boid behavior

(separation/cohesion/alignment radii & weights,

min/max speed), leader/follower (count, follow radius/weight, wander),

waypoints, predators, world border, and

logging/output paths. Each one is read like:

```python
SEPARATION_RADIUS = \**\\_env_int("BOIDS_SEPARATION_RADIUS", 35)**
```

--- i.e. it uses the `BOIDS_SEPARATION_RADIUS` environment variable if

set, otherwise falls back to the default (`35`,

unchanged from before this system existed). `Experiments.py` is the only

thing that sets these; editing `config.py`

directly still works exactly like a normal config file for manual runs.

There's also `HEADLESS_MODE` (`config.py`, or `BOIDS_HEADLESS_MODE=1`):

no window, no 60fps cap, runs physics/logging

as fast as possible and exits automatically once `RECORD_STEPS` steps

are recorded. This is what `Experiments.py`

uses for fast batch generation.

---

## Generating datasets (`Experiments.py`)

    python Experiments.py                                  # new random config -> Data/dataset_N/, run 1

    python Experiments.py --add Data/dataset_3              # same config as dataset_3, next run number, new seed

    python Experiments.py --add Data/dataset_3 --seed 12345  # exactly reproduce one specific past run

    python Experiments.py --steps 3600                      # override recorded steps (3600 = 1 minute of sim time)

    python Experiments.py --show                             # open the window and watch it run (not headless)

\\\**\\\\**\\\**\\\\**Steps ↔ time:\\\**\\\\**\\\**\\\\** the simulation logs `FPS` (60) steps per

second of **simulated** time --- so `--steps 3600` ≈ 1 minute

of simulated flocking, `--steps 37500` (the default) ≈ 10m25s. In

headless mode this finishes in well under that in

real wall-clock time, since there's no 60fps cap.

\\\**\\\\**\\\**\\\\**No `--add`\\\**\\\\**\\\**\\\\** → picks a brand-new randomized configuration

(see the ranges in `Experiments.py`'s `FLOAT_RANGES` /

`INT_RANGES` / `CHOICE_RANGES`, chosen to stay sensible ---

e.g. `separation ≤ cohesion ≤ alignment` radius,

`max_speed` clearing `min_speed` by a margin) and starts a new

`Data/dataset_N/` folder with run `boids_log_1`.

\\\**\\\\**\\\**\\\\**`--add Data/dataset_N`\\\**\\\\**\\\**\\\\** → reuses that folder's exact

stored parameters (read from its `config.json`) and adds the

next numbered run (`boids_log_2`, `boids_log_3`, ...) with a fresh

random seed, so you get another independent

sample generated under the **same** behavior settings --- useful for

building up multiple trajectories per configuration

without them being literally identical.

\\\**\\\\**\\\**\\\\**`--seed`\\\**\\\\**\\\**\\\\** → pins the RNG seed for that run. Because

`main.py` calls `random.seed(RANDOM_SEED)` before creating any

boids/predators, an identical config + identical seed reproduces a

\\\**\\\\**\\\**\\\\**byte-identical\\\**\\\\**\\\**\\\\** CSV/bin pair. Use this to

regenerate a specific past run exactly

(e.g. `--add Data/dataset_1 --seed 105881198` to remake `boids_log_1`).

---

## Dataset folder layout

    Data/dataset_1/

      config.json     {"config": {...}, "created": "...", "runs": [{"run": 1, "seed": ..., "steps": ..., "timestamp": ...}, ...]}

      config.txt      Same info, formatted for humans, e.g.:

                        Boids dataset: dataset_1

                        Created:       2026-08-06 05:58:08

                        Parameters:

                          ALIGNMENT_RADIUS             151

                          ALIGNMENT_WEIGHT             0.04859

                          ...

                        Runs:

                          boids_log_1.csv/.bin   seed=105881198   steps=37500   2026-08-06 05:58:10

                          boids_log_2.csv/.bin   seed=787773065   steps=37500   2026-08-06 06:03:44

      boids_log_1.csv

      boids_log_1.bin

      boids_log_2.csv

      boids_log_2.bin

`config.json` is what `--add` reads to know which parameters to reuse

--- don't hand-edit it unless you want to change

the config for **all future** runs added to that folder (past runs'

csv/bin files are of course unaffected).

---

## Data format

Every step, one row/record is written \\\**\\\\**\\\**\\\\**per boid\\\**\\\\**\\\**\\\\** and

\\\**\\\\**\\\**\\\\**per predator\\\**\\\\**\\\**\\\\**. Obstacles get exactly two records total

(created / removed) rather than one per step, since they're static.

### CSV schema

`boids_log.csv` columns:

\| Column \| Meaning \|

\|------------------------\|---------------------------------------------------------------------------------------------\|

\| `step` \| Simulation step number (0-indexed, only advances while

unpaused) \|

\| `entity_type` \| `boid`, `predator`, or `obstacle` \|

\| `entity_id` \| Stable id, unique within its entity type \|

\| `x`, `y` \| Position \|

\| `x_vel`, `y_vel` \| Velocity \|

\| `pre_planned` \| Reserved for future precomputed-path boids;

currently always `0` \|

\| `is_leader` \| `1` if this boid is a leader, else `0` (always `0` for

predators/obstacles) \|

\| `leader_id` \| Id of the leader this boid is currently following, or

`-1` if none / not applicable \|

\| `waypoint_id` \| For a leader: its own index into `WAYPOINTS`. For a

follower: the waypoint index of the leader it's currently attached to.

`-1` if not applicable \|

\| `separation` \| `-`-joined ids of other boids within

`SEPARATION_RADIUS` (blank for predators) \|

\| `cohesion` \| Same, within `COHESION_RADIUS` \|

\| `alignment` \| Same, within `ALIGNMENT_RADIUS` \|

\| `predator_avoid` \| Ids of predators currently within this boid's

avoidance radius (blank for predators) \|

\| `obstacle_avoid` \| Ids of obstacles currently in the soft avoidance

zone (`radius + 30`) --- populated for boids **and** predators \|

\| `obstacle_contact` \| Ids of obstacles this boid is in hard

contact/overlap with --- boids only, always blank for predators \|

\| `radius` \| Obstacle radius --- \\\**\\\\**\\\**\\\\**only populated on obstacle

rows\\\**\\\\**\\\**\\\\** \|

\| `event` \| `created` or `removed` --- \\\**\\\\**\\\**\\\\**only populated on

obstacle rows\\\**\\\\**\\\**\\\\** \|

\| `border_mode` \| `wrap` or `bounded` --- the border mode active at

this step (can change mid-run via `B`) \|

Neighbor-id columns (`separation`, `cohesion`, `alignment`,

`predator_avoid`, `obstacle_avoid`, `obstacle_contact`)

are hyphen-joined lists of ids, e.g. `13-24-31`, blank if empty.

`separation`/`cohesion`/`alignment` ids are sorted

ascending.

### Binary schema

`boids_log.bin` mirrors the CSV field-for-field but is far more compact

and faster to parse for large runs. It's a

flat sequence of variable-length records (little-endian) --- there's no

fixed record size, since neighbor-id lists

vary, so \\\**\\\\**\\\**\\\\**it must be parsed sequentially from the start\\\**\\\\**\\\**\\\\**.

Per record:

    uint32   step

    uint8    entity_type          0 = boid, 1 = predator, 2 = obstacle

    uint32   entity_id

    float32  x

    float32  y

    float32  x_vel

    float32  y_vel

    uint8    pre_planned          0 or 1

    uint8    is_leader            0 or 1 (always 0 for predators/obstacles)

    int32    leader_id            -1 if none / not a boid

    int32    waypoint_id          -1 if not applicable

    uint8    border_mode          0 = wrap, 1 = bounded

    uint16   separation_count

    uint32[] separation_ids       (separation_count entries)

    uint16   cohesion_count

    uint32[] cohesion_ids

    uint16   alignment_count

    uint32[] alignment_ids

    uint16   predator_avoid_count

    uint32[] predator_avoid_ids

    uint16   obstacle_avoid_count

    uint32[] obstacle_avoid_ids

    uint16   obstacle_contact_count

    uint32[] obstacle_contact_ids

    float32  radius                obstacle records only; 0 otherwise

    uint8    event                 0 = n/a, 1 = created, 2 = removed (obstacle records only)

A minimal reader in Python:

```python
import struct
HEADER_FMT = "\\\<IBIffffBBiiBfB"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
def read_records(path):
    with open(path, "rb") as f:
        data = f.read()
    offset = 0
    while offset < len(data):
        (step, entity_type, entity_id, x, y, x_vel, y_vel, pre_planned,
         is_leader, leader_id, waypoint_id, border_mode, radius, event) = \**\\**
            struct.unpack_from(HEADER_FMT, data, offset)
        offset += HEADER_SIZE
        neighbor_lists = {}
        for name in ("separation", "cohesion", "alignment",
                     "predator_avoid", "obstacle_avoid", "obstacle_contact"):
            (count,) = struct.unpack_from("\\\<H", data, offset)
            offset += 2
            ids = struct.unpack_from(f"<{count}I", data, offset) if count else ()
            offset += 4 \** count*
            neighbor_lists[name] = ids
        yield {
            "step": step, "entity_type": entity_type, "entity_id": entity_id,
            "x": x, "y": y, "x_vel": x_vel, "y_vel": y_vel,
            "pre_planned": bool(pre_planned), "is_leader": bool(is_leader),
            "leader_id": leader_id, "waypoint_id": waypoint_id,
            "border_mode": "wrap" if border_mode == 0 else "bounded",
            "radius": radius,
            "event": {0: None, 1: "created", 2: "removed"}[event],
            **neighbor_lists,
        }
```

### Obstacles: created/removed events

Obstacles aren't logged every step. Each one gets exactly one `created`

record when it's placed, and (if it's ever

removed) exactly one `removed` record. Obstacle ids are assigned in

creation order and never reused, so they remain

valid foreign keys even after removal.

### Reconstructing state at a given step

-   \\\**\\\\**\\\**\\\\**Boids/predators:\\\**\\\\**\\\**\\\\** filter rows/records where

    `step == N`.

-   \\\**\\\\**\\\**\\\\**Obstacles active at step N:\\\**\\\\**\\\**\\\\** for each `entity_id`,

    find its `created` record's step and (if present) its

    `removed` record's step; the obstacle is active for any `N` in

    `[created_step, removed_step)` (or

    `[created_step, ∞)` if never removed).

---

## Reproducibility

`main.py` seeds Python's `random` module (`random.seed(RANDOM_SEED)`)

before creating any boids, predators, or

obstacles, whenever `RANDOM_SEED` is set (via `BOIDS_RANDOM_SEED`, which

`Experiments.py` always sets). Combined

with identical config parameters, an identical seed produces a

byte-identical CSV and bin file --- this is what makes

`--seed` a reliable way to regenerate one specific past dataset exactly.

---

## Requirements

-   Python 3.10+

-   [`pygame`](https\\://www.pygame.org/) (`pip install pygame`)

The GNN pipeline additionally requires PyTorch. For the simulator alone, no third-party dependencies beyond Pygame --- `Experiments.py` uses only

the standard library (`argparse`, `json`,

`subprocess`, etc).
