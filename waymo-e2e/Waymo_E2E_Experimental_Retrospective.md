# From Camera Images to Ego Trajectories

A single-GPU Waymo E2E retrospective covering trajectory anchors, Gaussian augmentation, two-step DDIM, and autoregressive GRU decoding.

## 1. Task, observations, and time alignment

We started with one question: from the current camera observations and vehicle state, can we predict where the ego vehicle will be in 0.25 seconds? The Waymo E2E task asks for 20 points at 4 Hz, from 0.25 to 5.00 seconds into the future. All points use the current ego frame, whose origin is the rear-axle center, with x forward and y left. The eight camera views in one record share one ego state and one future trajectory. We used the front-left, front, and front-right views.

| Variant | Best local validation RFS | Epoch |
|---|---:|---:|
| Clean anchors, one forward pass | 7.5535 | 40 |
| Gaussian augmentation, noisy anchors at inference | 7.5329 | 31 |
| Two-step DDIM | 7.5729 | 35 |
| Linear-weighted single-trajectory GRU | **7.6363** | 26 |

### Three sampling rates

Camera records arrive at about 10 Hz. Training uses approximately 1 Hz by taking every tenth original frame index with a complete label. Future waypoints stay at 4 Hz. Each record also contains 16 historical ego states at 4 Hz, from 3.75 seconds before the current timestamp through the current timestamp. The implemented models use only current velocity and acceleration, together with the current image and route command.

**Could we merge the timestamps into a 0.05-second grid?** Interleaving camera timestamps and the history attached to each record fills some finer intervals. But access to a timestamp and access to its containing record are separate questions. A position from 0.05 seconds ago can be present in a record that arrives 0.20 seconds in the future. Using that record would leak information. Positions from different records also require a rigid transform into a common ego frame before comparison.

Training uses complete, finite labels, leaving about 41,754 examples per epoch. The local validation set contains 479 human-rated frames and their logged trajectories. Official submissions use the designated frame keys and a separate test split.

## 2. One-pass baseline with trajectory anchors

We first considered a direct 40-coordinate regressor and a sequential rollout. A single squared-error trajectory can average distinct plausible behaviors, such as braking before a turn or rolling farther before turning. The first trained baseline instead pairs one scene embedding with multiple candidate anchors and learns which candidate to use.

### Template fitting and supervision

K-means fits complete training trajectories expressed in their own current ego frames. Each 20-by-2 sequence is flattened to 40 dimensions. Squared Euclidean distance in this space sums squared errors across corresponding time points. We tried K=20, 30, and 40 with three initializations per K, retaining the best clustering objective for each. The downstream baseline uses 20 centers.

For an example with logged trajectory Y, the positive anchor is the clean center with the lowest squared distance to Y. We considered rematching after regression, but fixed matching makes the classification target stable across training. The score head receives a one-hot target through BCE with logits. Coordinate MSE is computed on the matched candidate. At inference, the highest-scoring candidate supplies the entire trajectory.

| Component | Shape or implementation |
|---|---|
| Visual backbone | Three stitched views, ResNet18 with global average pooling |
| Visual neck | Linear 512 → 512, BatchNorm1d, PReLU |
| Ego state | Four current velocity/acceleration coordinates, Linear 4 → 16 and ReLU |
| Route command | Straight/left/right one-hot, unknown all zero, Linear 3 → 64 and ReLU |
| Scene | Concatenate 592 features, project to 256 |
| Anchors | Flatten 20 × 2, embed each from 40 to 64 |
| Candidate features | Concatenate scene and anchor, project 320 → 128 |
| Parallel heads | 128 → 40 coordinates and 128 → 1 score for each candidate |

**Why score candidates from shared features?** We also considered scoring the 40 regressed coordinates with a second MLP. Parallel heads let classification and regression access the same candidate representation without routing classification through the coordinate output. The scene is encoded once for all K candidates. The randomly initialized baseline has 11,641,849 trainable parameters. The neck design came from earlier image-model experiments and was not separately ablated here.

## 3. Data preparation and single-GPU execution

The GCS source was about 1.65 TB. Bucket metadata permissions prevented rsync, so we used object copies. Each selected camera image measured 972 × 1079. A horizontal stitch produced 2916 × 1079, which was resized to 1024 × 512 and stored as JPEG. Each record also retained the protobuf containing identifiers, ego state, logged future coordinates, and ratings. We reread each compact shard before removing its raw counterpart.

The compact data totaled about 60 GiB over 622 tar files. The train, validation, and test splits have 263, 93, and 266 shards. The train set occupied 33.84 GiB. Its initial sequential copy from network storage to the container disk took 8 minutes 21 seconds, approximately 69 MiB/s. Repeated small remote reads were much slower, so clustering and training ran from local copies. The prior cache was removed after the earlier runs, and the GRU runs staged a fresh copy.

| Performance check | Observed result |
|---|---|
| In-memory stitch and resize | 16.6 frames/s on two CPU threads, 966.1 frames/s on a T4 |
| Batch 4, cold start | 232 ms input wait, 695 ms forward, 332 ms backward |
| Batch 32, steady segment | 362 ms/step, 88.3 images/s, peak allocation about 4.12 GiB |
| Batch 64, cold start | 1.55 s/update, 7.98 GiB allocated, 12.55 GiB reserved |
| Batch 96, cold start | About 2.0 s/update, 11.9 GiB allocated, about 15 GiB device-wide |

Resize timing excludes decode, transfers, and I/O. One decoded RGB uint8 image is 1.5 MiB. The full-rate decoded set would be about 600 GiB, but the loader decodes and prefetches a few batches, using pinned memory and nonblocking GPU transfers. About 129 hours was the initial extrapolation for 100 epochs at the original frame count. Sampling training at about 1 Hz made the experiment much smaller.

All reported training uses a single 16 GB RTX 2000 Ada, BF16, and AdamW at 0.0003. The clean baseline used batch 96, four loader workers, and about 436–438 updates per epoch. Noise runs used batch 32 and two workers. GRU runs used batch 64, four workers, and about 654–655 updates per epoch. A one-batch smoke test exercised the GRU backward pass and all three validation metrics before the full runs.

## 4. Validation and the metric mismatch

The first cache builder required every human reference trajectory to have exactly 20 points. This yielded three rated frames. Inspecting the compact validation protobufs recovered all 479 rated frames with complete 20-point logged trajectories. Most human references had 21 points and some had fewer. We corrected the filter and moved checkpoint saving before validation. The first attempted run had saved only after validation, so the failed first epoch could not be resumed.

**Logged ADE and FDE.** For frame i and horizon j, compute the Euclidean error between the selected prediction and the matching logged coordinate. ADE averages these errors across all 20 horizons and all 479 frames. FDE averages the twentieth-point error. Each candidate model uses its highest-scoring path. The GRU produces one path directly.

**Rater Feedback Score.** The Waymo scorer uses human-rated alternatives at 3 and 5 seconds. For each reference and horizon, compare longitudinal and lateral errors to the respective trust thresholds. Inside both thresholds the candidate keeps that reference's rating. Outside the trust region the rating decays by a factor of 0.1 raised to the excess of the larger normalized error above one. The scorer selects the maximum across rated alternatives for each horizon, averages the 3 and 5 second scores, and applies the score floor. It consumes one predicted path and the initial ego speed along with the original reference coordinates and ratings. Our local result is the equal-frame mean of the scorer outputs.

**Why can a lower FDE come with a lower RFS?** FDE compares the five-second point with one logged endpoint. RFS also judges the three-second point and evaluates longitudinal and lateral deviation against alternatives that carry human ratings. A trajectory can follow the log more closely while receiving a lower score against the human references.

The official leaderboard uses its own test samples and scene-category aggregation. UniPlan's reported 7.632 Waymo-only single-model result and its 7.685 winning entry establish context. They are not entries in our local comparison. Validation scores used for checkpoint selection also do not estimate performance on an independent test set.

### Verifying each stage

The per-epoch runner writes the checkpoint, computes the logged metrics, and writes an epoch JSON. The offline RFS pass reloads each checkpoint and emits a result keyed by epoch. Validation predictions are represented as one trajectory per frame, with a singleton candidate axis for the scorer. The ego speed argument is the norm of the current two-dimensional velocity. The reference lists carry the original trajectory lengths and rating values. This preserves the difference between the logged path used for ADE/FDE and the human alternatives used by RFS.

A quick numerical example illustrates the trust-region calculation. A reference rated 8 gives a score of 8 if both normalized errors are at most one. If one exceeds its threshold by a factor of two, that reference contributes 0.8 before comparison with other references and final aggregation. This explains why a modest lateral discrepancy can move RFS even when the same trajectory has low average displacement error.

## 5. Clean-anchor results and short horizons

The first 50 epochs used the clean anchors throughout training and inference. We resumed the epoch-50 model and AdamW state at the same learning rate and trained through epoch 100. We ran the official RFS scorer for all 100 checkpoints. Epoch 40 remained the highest-RFS checkpoint. Epoch 76 produced lower logged ADE and FDE than epoch 40 while scoring lower on RFS.

| Epoch | RFS ↑ | Logged ADE ↓ | Logged FDE ↓ |
|---:|---:|---:|---:|
| 40 | **7.5535** | 2.415 m | 6.273 m |
| 48 | 7.5411 | 2.380 m | 6.238 m |
| 50 | 7.2084 | 2.595 m | 6.708 m |
| 76 | 7.5146 | 2.285 m | 6.008 m |
| 100 | 7.2000 | 2.593 m | 6.996 m |

### Near-term error at the RFS-selected checkpoint

| Horizon | Mean | Median | P90 |
|---:|---:|---:|---:|
| 0.25 s | 0.068 m | 0.056 m | 0.117 m |
| 1.00 s | 0.278 m | 0.182 m | 0.609 m |
| 5.00 s | 6.273 m | 4.531 m | 13.543 m |

The 2.415 m ADE averages over all 20 waypoints. The 6.273 m FDE is only the five-second endpoint. The much smaller first-waypoint error is consistent with the shorter horizon, but model output starts at 0.25 s, so we do not have a measured error at 0.10 s. A deployed controller can track the near part of a plan while the planner recomputes after obtaining new observations. This experiment measures open-loop prediction on fixed input frames. It does not measure closed-loop tracking or stability.

## 6. Gaussian anchor augmentation

**What does “the same noise on every point” mean?** Each trajectory has 40 independent Gaussian draws. All coordinates use the same standard deviation in the fixed-noise experiment, so they share a scale rather than sharing one random draw. We considered making the far end noisier and worried that independent perturbations could make adjacent waypoints jagged or make nearby anchor modes overlap. We kept the first experiment simple.

We used the previously measured mean five-second endpoint error, 6.27 m, to choose an exploratory perturbation scale. With independent x and y Gaussian perturbations of standard deviation σ, the mean radius is σ√(π/2) and its RMS is σ√2. Therefore a coordinate standard deviation of 5 m gives a mean radius of about 6.27 m and an RMS radius of about 7.07 m. The coordinate variance is 25 m². Measured model error gives a scale reference rather than an estimate of within-cluster noise.

During training, we perturb each of the 20 anchors and feed it with the scene to the original candidate architecture. Matching still uses clean anchors, BCE still supervises scoring, and MSE supervises the matched candidate's predicted coordinates against the logged future. At inference, we test both clean and newly perturbed anchors using the same trained weights. Each inference uses a single decoder pass and selects the highest-scoring trajectory.

| Item | Clean-anchor inference | Noisy-anchor inference |
|---|---|---|
| Training | Same model trained with Gaussian anchor perturbations | Same checkpoint |
| Coordinates supplied to decoder | Original cluster centers | Cluster centers plus fresh Gaussian noise |
| Decoder passes | 1 | 1 |
| Candidate ranking | Highest logit | Highest logit |
| RFS evaluation | One deterministic pass | Mean across seeds 42, 43, 44 |

This comparison isolates the choice of clean or noisy inference for the augmentation model. Its comparison with the DDIM model also changes the training noise schedule and decoder conditioning.

## 7. Anchor-conditioned two-step DDIM

Our UniPlan-style variant keeps the baseline backbone, matching rule, BCE, and MSE. Training samples a single continuous noise level per example, with coordinate standard deviation between 0.5 and 5 m. The decoder receives the noise level in addition to the perturbed trajectory and scene. Each training batch uses one decoder pass. Inference evaluates the same decoder twice, at 5 m and 2.5 m, sharing the scene encoding and decoder weights.

For clean anchor A and Gaussian ε, let zₜ = aₜA + bₜε, with bₜ = σₜ and aₜ = √(1 − (σₜ/10)²) in this implementation. The first call predicts an entire clean trajectory ŷ₁ and its confidence score. For the second call, the deterministic update computes:

> ε̂ = (zₜ − aₜŷ₁) / bₜ  
> zₛ = aₛŷ₁ + bₛε̂  
> zₛ = (bₛ/bₜ)zₜ + [aₛ − (bₛ/bₜ)aₜ]ŷ₁

**Is ε̂ the noise we originally added?** Substitution gives ε̂ = ε + (aₜ/bₜ)(A − ŷ₁). The coordinates are aligned by horizon and axis, but subtracting the prediction uses a different reference from subtracting the original anchor. The estimate includes how the model moved the anchor toward its prediction. The equivalent mixing formula makes that behavior explicit.

The update acts on all 20 waypoints together. The second decoder call refines that same five-second window and selects the best-scoring candidate. Temporal autoregression, by comparison, feeds a predicted waypoint into the next future time step. This distinction matters when deciding what kind of extra computation to test.

DiffusionDrive's published NAVSIM ablation reported PDMS of 87.9, 88.1, and 88.1 for one, two, and three denoising steps. Its 84.0 direct-regression baseline compared with the complete 88.1 system changes more than the number of updates. Our implementation similarly should be interpreted as a specific anchor-conditioned variant.

### What is shared between the two decoder calls?

The first network call receives the scene encoding, all perturbed anchors, and the initial noise-level embedding. Its trajectory prediction preserves the anchor candidate axis and the 20 waypoint indices. The update is applied pointwise to every candidate. For the specific 5 m to 2.5 m schedule, the coefficient on the old input in the mixture is exactly one half. The second call receives the updated candidate coordinates, the same scene, and its own lower noise level. Only its scores are used for the final selection. No ground-truth trajectory is used inside this inference loop.

## 8. Comparing augmentation and DDIM

Both models trained for 50 epochs. Noisy ADE and FDE in the per-epoch logs use seed 42. Noisy RFS is the mean over three seeds per checkpoint. For clean inference, the RFS is deterministic. Parentheses indicate checkpoint epochs, and each metric is minimized or maximized separately.

| Inference | Min ADE (m) ↓ | Min FDE (m) ↓ | Best RFS ↑ | Epoch 50 RFS |
|---|---:|---:|---:|---:|
| Augmentation, clean anchors | 2.237 (33) | **5.692 (49)** | 7.4914 (33) | 7.3953 |
| Augmentation, noisy anchors | **2.213 (44)** | 5.758 (44) | 7.5329 (31) | 7.4457 |
| Two-step DDIM | 2.238 (45) | 5.817 (45) | **7.5729 (35)** | **7.4991** |

| Inference at epoch 50 | ADE (m) | FDE (m) |
|---|---:|---:|
| Augmentation, clean anchors | 2.280 | 5.845 |
| Augmentation, noisy anchors | **2.225** | **5.816** |
| Two-step DDIM | 2.247 | 5.857 |

During training, epoch 34 already showed the tension between the designs. With clean inference the augmentation checkpoint reached 2.256 m ADE and 5.787 m FDE, compared with 2.279 m and 5.973 m for DDIM. At epoch 50, noisy augmentation still had the lower two logged errors. Evaluating all checkpoints against the human references changed the ordering. DDIM reached the highest RFS, up 0.0400 from noisy augmentation and 0.0194 from the original clean-anchor baseline.

**What does the improvement measure?** It measures the difference between two complete variants, not the isolated value of the second pass. To test that, compare one versus two passes for the same diffusion checkpoint, validation frames, and initial noise. Fixed-noise augmentation also changes the training noise distribution and omits noise-level conditioning. Three inference seeds reduce sensitivity to sampling at evaluation time. They do not substitute for multiple training runs.

A minimum in the table is a validation checkpoint selection, so metrics on different columns cannot be combined as if they came from one model state. Checkpoint 44 happens to give both logged minima for noisy augmentation. The clean-augmentation minima come from epochs 33 and 49. Their respective best human-feedback scores occur at epochs 31 and 33. This is why the per-epoch notebook should retain both checkpoint IDs and evaluation settings.

## 9. Single-trajectory GRU and temporal loss weights

We first considered swapping the coordinate head for a GRU while keeping every anchor and the score head. That would answer whether autoregression helps a multi-candidate model. We instead trained a simpler single-trajectory model. The image, ego state, and command branches are the same. Their fused representation goes through 592 → 256 → 128 to initialize h₀. The model does not take any anchor or candidate class as input.

> First waypoint p̂₁ = Linear(h₀).  
> For k from 1 through 19, compute hₖ = GRUCell(p̂ₖ, hₖ₋₁), then p̂ₖ₊₁ = Linear(hₖ).

The model predicts absolute positions with a shared 128 → 2 head. The first waypoint is at 0.25 s. The nineteen recurrent updates produce the remaining points through 5 s. Training and inference both feed the prediction back. Future logged coordinates supervise the result, and future velocities or accelerations are not fed into the decoder. The only observed velocity and acceleration are those at the input timestamp.

TransFuser provides a useful CARLA precedent. Its waypoint head recurrently predicts displacement and accumulates it into the next position. Its loss sums equal-weight L1 errors over four waypoints. Our model uses a longer 20-point rollout, absolute coordinates, and offline Waymo evaluation.

### Why weight time at all?

Far horizons tend to have larger coordinate errors, so even uniform MSE can be dominated by far-end residuals. A time weight asks a different question: for two errors of the same size, should the later one count more? We kept the two increasing schedules at a 2:1 endpoint-to-first-point ratio and normalized each set of weights to mean one.

| Schedule | Raw weight, with u = (k − 1)/19 | Behavior |
|---|---|---|
| Uniform | 1 | All horizons equal |
| Linear | 1 + u | Equal absolute increments |
| Log | 1 + log₂(1 + u) | Steeper rise near the start |

The coordinate loss averages the weighted squared x and y errors over the 20 points. Quadratic and exponential schedules were discussed and not run. We held the seed, data, architecture, batch size and epoch budget constant across the three runs.

## 10. GRU results and what they establish

| GRU loss | Min ADE (m) ↓ | Min FDE (m) ↓ | Best RFS ↑ |
|---|---:|---:|---:|
| Uniform | **2.1886 (22)** | 5.4759 (25) | 7.5707 (29) |
| Linear | 2.2297 (23) | 5.5954 (25) | **7.6363 (26)** |
| Log | 2.2069 (36) | **5.4377 (26)** | 7.5755 (25) |

| Same checkpoint | ADE (m) | FDE (m) | RFS |
|---|---:|---:|---:|
| Uniform, best RFS at epoch 29 | 2.2834 | 5.6207 | 7.5707 |
| Linear, best RFS at epoch 26 | 2.3136 | 5.7307 | 7.6363 |
| Log, best RFS at epoch 25 | 2.4757 | 5.7599 | 7.5755 |
| Uniform, final epoch 50 | 2.4935 | 6.2265 | 7.1141 |
| Linear, final epoch 50 | 2.4728 | 6.0735 | 7.3148 |
| Log, final epoch 50 | 2.4835 | 6.2695 | 6.9770 |

One model can vary considerably between epochs. Uniform GRU reached ADE/FDE of 3.567/8.860 m at epoch 1 and 2.772/6.445 m at epoch 2, followed by 2.914/6.718 at epoch 3 and 2.667/6.139 at epoch 4. It reached 2.253/5.646 m at epoch 18, but rose to 2.670/6.377 m at epoch 40. The Log run had an unexplained epoch-49 spike of 8.937/14.900 m before returning to 2.484/6.270 m at epoch 50. We retained those measurements.

On the same 479 validation frames, linear GRU improved best RFS by 0.0656 over uniform GRU, 0.0608 over Log, 0.0634 over two-step DDIM, and 0.0828 over clean one-pass anchors. This supports choosing the linear GRU checkpoint for this validation set. For architectural comparisons, the number of candidates, batch size, and training budgets also vary. We have not measured independent test performance, multiple training seeds, or closed-loop driving.

The RunPod experiment root is `/workspace/waymo_open`. GRU results are under `gru_time_weights/run_20261231_173531/{uniform,linear,log}`. Epoch JSON holds ADE/FDE, and `rfs.json` joins the RFS results by epoch. Saving the model and optimizer at each epoch lets us reproduce scoring from the same checkpoint.

**References.** [Waymo E2E dataset and metrics](https://arxiv.org/abs/2510.26125) · [Waymo scorer implementation](https://github.com/waymo-research/waymo-open-dataset) · [DiffusionDrive](https://openaccess.thecvf.com/content/CVPR2025/html/Liao_DiffusionDrive_Truncated_Diffusion_Model_for_End-to-End_Autonomous_Driving_CVPR_2025_paper.html) · [TransFuser](https://arxiv.org/abs/2205.15997).
