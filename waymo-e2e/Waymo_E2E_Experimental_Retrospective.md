# From Camera Images to Ego Trajectories
## A single-GPU Waymo Open Dataset baseline

We started with a concrete question: given the current camera frame, how would we predict the ego vehicle's position 0.25 seconds later? Working through the input timing, coordinate frames, and supervision led to a model that predicts 20 candidate trajectories in one pass and scores each candidate. It has 11,641,849 trainable parameters and completed 100 epochs on one 16 GB RTX 2000 Ada. The best local validation RFS was **7.553531 at epoch 40**.

### 1. What is one training example?

All eight camera views at an instant share one ego state and one future trajectory. Camera records are spaced 0.10 seconds apart. Each record contains 16 historical ego states sampled at 4 Hz, from (t-3.75) through (t), including position, velocity, and acceleration. The prediction target contains 20 two-dimensional points from (t+0.25) through (t+5.00). The origin is the ego rear-axle center at the prediction instant, with x forward and y left. The route command is encoded as straight, left, or right, with an all-zero vector for unknown.

**Could we put everything on a 0.05-second grid?** Interleaving timestamps from 10 Hz camera records and 4 Hz trajectory history can populate more grid points. Availability still depends on when a record arrives. For example, (t-0.05) is present in the history of a record at (t+0.20), so using that record at inference time (t) leaks future observations. Comparing coordinates across records also requires transforming the points into a common ego frame. We kept the first baseline to a single observation time.

Training took every tenth original frame index with a complete future label. Validation used the human-rated frame from each eligible clip. The official submission frame is determined by the challenge's submission metadata.

### 2. How did we get from one point to 20 candidates?

**Could we predict one waypoint and feed it back to generate the next?** Yes. That would roll out future waypoints one at a time, reusing scene information and earlier predictions. We first tested direct prediction of all 20 waypoints in a single forward pass.

A single regression head could predict 40 numbers and train against squared coordinate error. That works as a baseline, though plausible behaviors can differ in when to brake or start turning. Averaging them can yield an implausible compromise. We therefore gave the model several candidate paths and let it select one using a learned score.

**What should determine the score?** We considered feeding each candidate's 40 coordinates into a scoring MLP. The candidate would already depend on the scene, so that architecture is valid. We implemented parallel score and coordinate heads on shared candidate features. The ground-truth future is used to construct supervision during training. At inference, the model selects the highest-scoring candidate using only its own outputs.

### 3. What does a template look like?

A template is a 20-by-2 array in the current vehicle's local coordinate frame. K-means sees only complete training trajectory labels. We first considered grouping two paths when every pair of corresponding waypoints fell within a threshold. That rule emphasizes the worst point. K-means instead sums squared coordinate differences across all 20 time steps and assigns each path to its nearest center.

We fit 20, 30, and 40 centers, testing three initializations per K and keeping the lowest training clustering error. The trained baseline used 20 centers. Each training example is assigned once to its nearest original center. The score head uses BCE with logits over the 20 binary targets, and the coordinate head uses MSE on the assigned candidate only. We discussed reassigning the positive based on the refined prediction, which would make labels change during training.

UniPlan starts from clustered templates, adds Gaussian perturbations, and refines full trajectories using scene information over a small number of steps. Each refinement step covers the same five-second window. Waypoint autoregression instead advances along future time. DiffusionDrive's public implementation predicts coordinates and scores and uses focal loss and L1. DiffusionLTF also uses historical ego state and combines diffusion with direct regression in its competition system. Our experiment tested one-pass direct regression.

### 4. What did we train?

| Module | Implementation | Output |
|---|---|---|
| Images | Stitch front-left, front, and front-right, resize to 1024 × 512 | B × 3 × 512 × 1024 |
| Visual backbone | ResNet18 with global average pooling | B × 512 |
| Visual neck | Linear 512 → 512, BatchNorm1d, PReLU | B × 512 |
| Ego state | Current vx, vy, ax, ay through Linear and ReLU | B × 16 |
| Navigation | Three-dimensional command through Linear and ReLU | B × 64 |
| Scene fusion | Concatenate features, project 592 → 256 | B × 256 |
| Template encoder | Flatten each template and project 40 → 64 | K × 64 |
| Candidate fusion | Pair the scene with each template, project 320 → 128 | B × K × 128 |
| Parallel heads | Predict 40 coordinates and one logit per candidate | B × K × 20 × 2 and B × K |

The visual backbone ran once per example and started from random weights. We brought the post-pooling neck over from a GLDv2 experiment. This Waymo run did not independently measure its effect. The coordinate head predicts full coordinates in the current ego frame. The four-second ego history was available in the data but the baseline used current state only.

### 5. Data preparation and I/O

The original GCS dataset was about 1.65 TB. Bucket metadata permission blocked rsync, so we used object copies. Each compact record kept the resized three-camera JPEG and a protobuf with ego state, frame identifiers, future trajectories, and human ratings. Each selected raw view measured 972 × 1079, giving 2916 × 1079 before resizing. We reread and verified each compact shard before removing the corresponding raw shard.

All 622 compact tar shards totaled about 60 GiB: 263 training, 93 validation, and 266 test. The training subset was 33.84 GiB. Copying it from network storage to the container disk took 8 minutes 21 seconds, around 69 MiB/s. The initial clustering scan had reached only shard 26 after about 15 minutes on the network filesystem. Sequential staging avoided repeated small remote reads. Three clustering processes shared one GPU.

### 6. How did single-GPU training become practical?

The initial estimate used about 410,000 frames per epoch and a measured 88.3 images/s, yielding roughly 129 hours for 100 epochs. The 1 Hz sampling rule reduced training to about 41,754 examples and 436–438 updates per epoch. The run used batch 96, BF16, four data-loader workers, and AdamW at 0.0003.

| Measurement | Result |
|---|---|
| In-memory stitch and resize | 16.6 images/s on two CPU threads, 966.1 images/s on a Colab T4 |
| Batch 4 cold start | About 695 ms forward and 332 ms backward, 603 MiB allocated |
| Batch 32 steady segment | 362 ms/step, 88.3 images/s, peak allocation about 4.12 GiB |
| Batch 64 cold start | 1.55 s for a full update, 7.98 GiB allocated, 12.55 GiB reserved |
| Batch 96 cold start | About 2.0 s for a full update, 11.9 GiB allocated, about 15 GiB device-wide |

The resize benchmark measured resident data and excluded JPEG decoding, transfers, and storage. Decoded RGB uint8 uses 1.5 MiB per image, or about 600 GiB for the full-rate training set. The training loader decoded and prefetched batches with pinned memory and non-blocking transfers. The proposed 20 GiB RAM cache was not used in the batch-32 measurement. A single observed 100% GPU utilization sample says little about the full run.

### 7. Why did the first validation crash?

The cache builder required human reference trajectories to have exactly 20 points and found only three rated frames. Most human references had 21 points and some were shorter. Inspection of the existing compact validation data recovered all 479 rated frames, each with a complete 20-point logged trajectory. We repaired the filter using the compact data. The first run saved its checkpoint after validation, so the failure lost the first epoch's weights. The revised run built the validation cache up front and wrote checkpoints before scoring.

Logged ADE averages the top-scoring candidate's Euclidean errors across all 20 waypoints and all 479 validation frames. Logged FDE uses only the final waypoint. For validation RFS, we ran the official scorer on each frame's human references, ratings, and ego speed, then averaged scores equally across frames. RFS evaluates 3- and 5-second endpoints, using longitudinal and lateral deviations and giving partial credit as deviation grows. The official test leaderboard uses a different split and aggregates by scene type, so its scores and our local validation scores use different protocols.

### 8. What did the 100 epochs show?

We resumed from epoch 50 with the model and AdamW state, retained the learning rate, and evaluated all 100 checkpoints. The latter half's best RFS came at epoch 76. It tracked the logged vehicle more closely than epoch 40 by ADE and FDE, while epoch 40 scored better against the human-rated references.

| Epoch | Validation RFS ↑ | Logged ADE ↓ | Logged FDE ↓ |
|---:|---:|---:|---:|
| **40** | **7.553531** | 2.415 m | 6.273 m |
| 48 | 7.541067 | 2.380 m | 6.238 m |
| 50 | 7.208373 | 2.595 m | 6.708 m |
| 76 | 7.514608 | 2.285 m | 6.008 m |
| 100 | 7.200034 | 2.593 m | 6.996 m |

UniPlan reported a 7.632 test RFS for its Waymo-only single-model entry. Our model selection used local validation RFS. The run did not isolate the effects of historical ego input, K=30 or K=40, or diffusion refinement.

### 9. How accurate were the first waypoints?

On the same 479 frames and epoch-40 checkpoint, we measured Euclidean error between the highest-scoring candidate and the logged vehicle at each horizon.

| Horizon | Mean | Median | 90th percentile |
|---|---:|---:|---:|
| 0.25 s | 6.8 cm | 5.6 cm | 11.7 cm |
| 1 s | 27.8 cm | 18.2 cm | 60.9 cm |
| 5 s | 6.273 m | 4.531 m | 13.543 m |

The first output arrives at 0.25 seconds, so 0.10-second error was not measured. In a closed-loop system, a planner can look several seconds ahead while recomputing much more frequently. A controller follows the near portion of the latest trajectory using the current vehicle state. The table measures offline prediction error. Closed-loop tracking and stability require a separate evaluation.

### References

- [Waymo Open Dataset](https://waymo.com/open/)
- [Waymo Open Dataset code and metrics](https://github.com/waymo-research/waymo-open-dataset)
- [DiffusionDrive implementation](https://github.com/hustvl/DiffusionDrive)

### 10. Follow-up: anchor noise and two-step DDIM

Both variants trained for 50 epochs at batch size 32 on the same data and were evaluated on the same 479 frames. Augmentation used Gaussian noise with a standard deviation of 5 m per coordinate. The diffusion variant sampled training noise levels up to 5 m and ran two decoder passes with an intervening DDIM update at inference. Both used our baseline backbone and losses.

| Inference | Min ADE (m) | Min FDE (m) | Best RFS | Epoch 50 RFS |
|---|---:|---:|---:|---:|
| Augmentation, clean anchors | 2.237 (33) | **5.692 (49)** | 7.4914 (33) | 7.3953 |
| Augmentation, noisy anchors | **2.213 (44)** | 5.758 (44) | 7.5329 (31) | 7.4457 |
| Two-step DDIM | 2.238 (45) | 5.817 (45) | **7.5729 (35)** | **7.4991** |

Parentheses indicate epochs. ADE and FDE use the per-epoch validation logs, with one seed for noisy inference. Noisy RFS is averaged over three seeds. Clean RFS uses one evaluation. Each metric selects its best epoch independently.

ADE and FDE measure similarity to logged driving. RFS scores the 3 s and 5 s endpoints against human-rated alternatives using longitudinal and lateral tolerances. A trajectory can match the logged drive more closely and score lower on RFS. Two-step DDIM improved best RFS by 0.0400 over noisy augmentation and by 0.0194 over the original noise-free baseline (7.5535).
