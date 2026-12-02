# Shape representations and encoders for tool geometry as RL policy input (few training shapes, unseen tools)

*Citation convention: claims marked † come from the cited paper's abstract or main result as I know it. I did not re-open them in this session, but the arXiv IDs are given so they can be checked. Unmarked claims were read in this session from the paper text, the abstract page or a search-result excerpt of the paper. Where the evidence comes only from vision benchmarks (classification or segmentation) and not from manipulation or RL, it says so. Preprints are marked "preprint".*

*Project facts used below, checked in the repo (`src/effector_geometry/geometry_encoder.py`): the current PointNet is already a "DP3-style" encoder. It has a shared per-point MLP (64, 128) with LayerNorm and ELU, then max-pooling, then a 64-D projection with LayerNorm. It has no T-Net and no BatchNorm. Points are raw `tool_mount`-frame coordinates (not centred or scaled). Augmentation draws N points per episode from a 1024-point surface bank and adds 2 mm Gaussian noise to the positions only; normals, when used, are noise-free.*

## Q1. Pretrained / self-supervised point-cloud encoders (Point-MAE, Point-BERT, ULIP, PointNeXt; frozen vs fine-tuned) in RL/manipulation: do they generalize better than end-to-end PointNet with few training shapes?

### Takeaway
Manipulation evidence does **not** show that generic pretrained 3D backbones (ShapeNet-pretrained PointNeXt, PointNet++, Point-MAE) beat a small, well-normalized end-to-end PointNet. In the most direct comparison (DP3), they are far worse. What does help is a **task-relevant** pretraining objective whose encoder is then **frozen**: in Huang et al. 2021, frozen beat fine-tuned, and fine-tuning under RL gradients erased the benefit. For this project, the promising variant is "pretrain on many procedurally generated tools with geometry or dynamics targets, then freeze". Off-the-shelf Point-MAE, Point-BERT or ULIP checkpoints are not promising.

### Cited Findings
- **DP3 encoder ablation (Ze et al., RSS 2024, arXiv 2403.03954; imitation learning, not RL)**. Average success over 6 simulated tasks:
  - DP3 encoder (small MLP, LayerNorm, max-pool): 78.3 %.
  - PointNet: 15.7 %.
  - PointNet++: 2.2 %.
  - PointNeXt: 2.3 %.
  - Point Transformer: 1.0 %.
  - Pre-trained PointNet++: 6.8 %.
  - Pre-trained PointNeXt: 8.8 %.

  Source: Table V — [Ze et al. 2024, DP3](https://arxiv.org/html/2403.03954)
- DP3: removing the **T-Net and BatchNorm** from PointNet raised it from 15.7 % to 72.3 %, close to the DP3 encoder. The authors name these two as "the main inhibitors". Removing LayerNorm from the DP3 encoder drops it to 73.0 % (Tables VI and VII). In real cluttered scenes, "DP3 w/ PointNeXt" fails the task (0 % vs 80 % for DP3) — [Ze et al. 2024](https://arxiv.org/html/2403.03954)
- **Huang, Mordatch, Abbeel, Pathak 2021 (preprint, arXiv 2111.03062), in-hand reorientation with RL on ~114 objects.** The object is a 128-point cloud **with normals**, resampled every timestep. The PointNet encoder was pretrained (object classification plus relative-rotation prediction) and then **frozen**. Success rates:

  | Encoder | Training objects | Held-out objects |
  |---|---|---|
  | Frozen | 71.88 % | 68.80 % |
  | Fine-tuned | 61.62 % | 59.84 % |

  The fine-tuned variant ≈ the vanilla multi-task policy with no shape encoder. The authors hypothesize that "the pre-trained encoder loses its useful representation early in policy training because of noisy gradients" — [Huang et al. 2021](https://arxiv.org/html/2111.03062)
- Huang et al. 2021: with 10, 40 and 85 training objects (29 held-out), generalization to unseen objects improved as the number of training objects grew. The **policy with an object representation scaled better** than the one without it. The excerpt gave no exact per-count numbers — [Huang et al. 2021](https://arxiv.org/html/2111.03062)
- **Dighe & Dantu 2026 (preprint, arXiv 2606.21788), RL in-hand reorientation.** The abstract states that "generic visual point-cloud pretraining is insufficient for current-goal comparison". The authors instead learn a rotation-aware embedding whose latent Euclidean distance is calibrated to the SO(3) geodesic error. A search excerpt of the full text says a policy with a task-agnostic **Point-MAE encoder fine-tuned on the same YCB objects "fails to learn"**. I could not verify this in the full text — [Dighe & Dantu 2026](https://arxiv.org/abs/2606.21788)
- **PointPatchRL (Gyenes, Franke, Becker, Neumann; CoRL 2024).**
  - Method: point clouds are split into overlapping patches, tokenized, and passed to a transformer trained with SAC.
  - Auxiliary loss: masked reconstruction (Chamfer distance), computed separately from the RL loss on unmasked embeddings.
  - Result: it outperforms image-based model-free and model-based baselines on tasks with deformable objects and "variations in target object geometry".
  - Note: this is **auxiliary self-supervision trained jointly**, not a frozen external checkpoint.

  Sources: [PMLR v270](https://proceedings.mlr.press/v270/gyenes25a.html); [arXiv 2410.18800](https://arxiv.org/abs/2410.18800)
- **"Point Cloud Matters" / OBSBench (Zhu et al., NeurIPS 2024 Datasets & Benchmarks), 125 tasks.** Point-cloud methods, "even those with the simplest designs", frequently outperform RGB and RGB-D, both from scratch and with pretraining. Point clouds also gave "significantly stronger generalization capabilities across various geometric and visual conditions" — [Zhu et al. 2024](https://arxiv.org/abs/2402.02500)
- Point-MAE (Pang et al., ECCV 2022) is a masked autoencoder over point patches pretrained on ShapeNet. Its claim of strong generalization is from **vision benchmarks** (ModelNet40, ScanObjectNN, real-world transfer for classification) — [Pang et al. 2022](https://arxiv.org/pdf/2203.06604)
- Other generic 3D encoders, all evaluated on **vision benchmarks only**:
  - Point-BERT (Yu et al., CVPR 2022) does BERT-style masked point modelling with a dVAE tokenizer †. [arXiv 2111.14819](https://arxiv.org/abs/2111.14819)
  - ULIP (Xue et al., CVPR 2023) aligns point-cloud features with CLIP image and text embeddings for zero-shot 3D classification †. [arXiv 2212.05171](https://arxiv.org/abs/2212.05171)
  - PointNeXt (Qian et al., NeurIPS 2022) is a re-tuned PointNet++ †. [arXiv 2206.04670](https://arxiv.org/abs/2206.04670)
- GROOT (Zhu et al., CoRL 2023, imitation) uses a Point-MAE-style tokenizer. For **new objects** it relies on SAM segmentation and DINOv2 features, not on 3D pretraining — [Zhu et al. 2023](https://arxiv.org/pdf/2310.14386)

### Inferences
- The current encoder already matches the DP3 recipe (LayerNorm, max-pool, no BatchNorm, no T-Net), so the "architecture is the bottleneck" explanation is mostly ruled out. The bottleneck is most likely the **16 distinct training shapes**. Any end-to-end encoder sees only 16 inputs, perturbed by resampling, and the PPO critic and actor gradients can at best separate those 16.
- Generic ShapeNet/CLIP pretraining (Point-MAE, Point-BERT, ULIP) encodes semantic category and global shape. The pushing policy needs metric quantities in the mount frame: where the head is, how wide it is, and the lever arm. ShapeNet has no "mount + bent support + head" procedural tools. Expect little or negative transfer, especially if fine-tuned with PPO gradients (Huang et al.; DP3).
- The useful form of pretraining here is **in-distribution and task-aligned**. The tool generator can produce thousands of tools at no cost, so an encoder can be pretrained on, e.g., 5–10 k generated tools (excluding the held-out head families). Its targets would be geometry (occupancy/SDF reconstruction) and/or task descriptors (tip position, head extents, lever arm). It would then be frozen for PPO. This copies the one design with RL evidence: Huang et al.'s frozen, task-pretrained encoder.
- **Integration cost.** The tool is rigid in the mount frame and resampled once per episode, so the embedding is constant within an episode.
  - A frozen encoder of any size runs once per reset, or can be cached per (tool, resample), so its rollout cost is ~0.
  - Fine-tuning a 12-block transformer (Point-MAE) inside PPO updates would need forward and backward passes over every minibatch sample. This can be cut to ~one pass per episode by de-duplicating clouds inside the batch.
  - Off-the-shelf Point-MAE expects 1024 points in 64 patches of 32 (standard config †), so the 64-point input would have to be replaced by a 1024-point sample.

### Gaps
- I found no RL or manipulation paper that directly compares a frozen ShapeNet-pretrained Point-MAE, Point-BERT or ULIP against an end-to-end PointNet **with ~16 training shapes** and evaluates on unseen shapes. The evidence is indirect: DP3 is imitation; Huang is RL with 10–85 objects.
- I could not retrieve OBSBench's per-encoder numbers (pretrained vs scratch, point count). Only the abstract was read.
- I could not verify the venue of Huang et al. 2021. It appears as an arXiv preprint.

## Q2. Implicit representations (SDF, occupancy, NDF) as policy inputs or for tool/object generalization

### Takeaway
Implicit fields are most useful in RL when they are **queried at task-relevant points**, giving a small "relational" observation such as the SDF of the tool surface at the disk or at the fingertips. They are less useful as a global latent shape code. A pre-computed voxel SDF lookup costs ~0.3 ms for 16,384 parallel environments. NDF-style descriptor fields solve a different problem (category-level pose and correspondence from demonstrations) and are a poor fit for a PPO policy input.

### Cited Findings
- **Mosbach & Behnke 2022 (arXiv 2211.10957; preprint, published venue not confirmed), grasping 78 YCB objects with PPO in Isaac Gym.**
  - Setup: 16,384 parallel environments on one RTX A6000.
  - Representations compared: centre of mass (COM, geometry-agnostic), bounding box (BBox), superquadric (SQ), point clouds with 32/128/512 points through a small PointNet, and an **implicit SDF observation**.
  - The SDF observation is the signed distance from each of the 5 fingertips to the object surface (a 5-D vector).
  - The SDF is pre-computed as a 200³ voxel grid over [−0.5, 0.5] m³ (5 mm resolution). Lookup for all 16,384 environments takes **0.31 ms**.

  Source: [Mosbach & Behnke 2022 PDF](https://arxiv.org/pdf/2211.10957)
- Mosbach & Behnke 2022 final lifting success over all 78 objects (Table I):

  | Representation | Success |
  |---|---|
  | COM | 0.95 ± 0.02 |
  | SDF | 0.96 ± 0.01 |
  | BBox | 0.97 ± 0.01 |
  | SQ | 0.96 ± 0.02 |
  | PC-32 | 0.92 ± 0.03 |
  | PC-128 | 0.97 ± 0.00 |
  | PC-512 | 0.95 ± 0.02 |

  SDF reached the 90 % threshold fastest (134 M steps vs 149 M for COM). PC-128 was fastest to 95 % (232 M steps). Important caveat: these are **the same objects in training and evaluation**, not unseen shapes — [Mosbach & Behnke 2022](https://arxiv.org/pdf/2211.10957)
- **Mosbach, Lenz, Behnke, CASE 2023 (arXiv 2307.16499), RL tool use with PPO in Isaac Gym** (16,384 agents, 134 M steps, < 3 h on one A6000).
  - Tool representation: a **low-dimensional latent shape vector**. The category shape space is built by Coherent Point Drift registration to a canonical tool, then PCA. For a new tool, the latent is fitted to a partial point cloud by gradient descent.
  - Data: 10 training and 3 test instances per category (drills, hammers, mugs).
  - Unseen-tool success: place mug 0.67, position drill 0.62, drive nail 0.55. Training tools: 0.96, 0.76, 0.65.
  - No point-cloud-encoder baseline was run. The authors suggest that a larger training set may close the gap.

  Sources: [arXiv HTML](https://arxiv.org/html/2307.16499); [CASE 2023 PDF](https://www.ais.uni-bonn.de/papers/CASE_2023_Mosbach.pdf)
- Search excerpts of related dexterous-RL work:
  - RobustDexGrasp (2025, preprint) uses hand-centric "dynamic distance vectors between finger joints and object surfaces" in place of a global shape and says this improves generalization to shape variations — [arXiv 2504.05287](https://arxiv.org/pdf/2504.05287)
  - A sim-to-real humanoid dexterity paper reports that training with **randomized primitive shapes** generalizes to diverse unseen objects — [arXiv 2502.20396](https://arxiv.org/pdf/2502.20396)
- NDF (Simeonov et al., ICRA 2022) uses an occupancy network with a Vector-Neuron (SE(3)-equivariant) encoder. Pick-and-place is learned from ~10 demonstrations and generalizes to **unseen instances within a category** (mugs, bowls, bottles) at arbitrary poses. At inference it optimizes pose by matching descriptors †. [arXiv 2112.05124](https://arxiv.org/abs/2112.05124)
- Equivariant Descriptor Fields (Ryu et al., ICLR 2023) extends this to SE(3)-equivariant energy-based models learned end to end from few demonstrations † — [arXiv 2206.08321](https://arxiv.org/abs/2206.08321)
- Background for latent-code shape spaces: DeepSDF (Park et al., CVPR 2019) learns a per-shape latent code and SDF decoder (auto-decoder) † — [arXiv 1901.05103](https://arxiv.org/abs/1901.05103). Occupancy Networks (Mescheder et al., CVPR 2019) † — [arXiv 1812.03828](https://arxiv.org/abs/1812.03828)
- Basis Point Sets (Prokudin, Lassner, Romero; ICCV 2019) encode a cloud as the distances from a **fixed set of basis points** to the nearest surface point. This gives a fixed-length, order-free vector usable by a plain MLP and is very cheap to compute † — [arXiv 1908.09186](https://arxiv.org/abs/1908.09186). Its evidence is from registration and shape-fitting benchmarks, not RL.

### Inferences
- For pushing with a tool, the analogue of "SDF at the fingertips" is the **tool SDF (and gradient) evaluated at points on the disk** (rim samples), or at the disk centre, expressed in the mount frame.
  - This gives the policy a contact-relevant, shape-agnostic observation: how far the tool surface is from the disk and in which direction.
  - That quantity transfers across head families in a way that a global 64-D embedding fitted to 16 tools may not.
  - Cost: one trilinear lookup per query point per environment per step. The precomputed grid would be ~1–2 cm³ voxels over the tool's bounding box, cached per tool.
- A latent-code shape space (DeepSDF or PCA, as in Mosbach et al. 2023) only generalizes within the span of its training shapes. Fitted on 16 tools it inherits the same few-shape limit. Fitted on thousands of procedurally generated tools, it becomes a reasonable frozen encoder (see Q1).
- NDF/EDF are built for SE(3) pose generalization and correspondence within a category, with demonstrations and test-time optimization. Here the tool pose is fixed and the policy is trained with PPO, so these benefits do not apply and the integration cost is high. **Not recommended.**

### Gaps
- I found no RL study that feeds SDF features to a policy and evaluates **held-out** shapes against a PointNet baseline. Mosbach & Behnke evaluate on training objects only.
- I found no direct evidence for implicit features in tool-mediated pushing.

## Q3. Equivariant or invariant encoders (SE(3)/SO(3)/SIM(3), Vector Neurons, EquiBot, equivariant diffusion/RL)

### Takeaway
Equivariant encoders give strong evidence of **pose and scale** generalization and data efficiency. They are not a mechanism for generalizing to **new shapes**: EquiBot explicitly does not handle nonlinear shape changes by construction. The tool is rigidly fixed in the mount frame and the end-effector pose is already in the state, so SE(3)/SO(3) equivariance buys almost nothing here. Discrete symmetries, such as a mirror symmetry of the tool-plus-path problem, could be exploited cheaply through augmentation.

### Cited Findings
- **EquiBot (Yang et al., CoRL 2024; imitation via diffusion).** It is a SIM(3)-equivariant policy built on a Vector-Neuron encoder. It generalizes to novel objects and unseen poses and scales, but "does not handle nonlinear changes in object shapes or dynamics by construction" — [Yang et al. 2024](https://arxiv.org/html/2407.01479)
- Vector Neurons (Deng et al., ICCV 2021) lift neurons to 3D vectors, making PointNet or DGCNN SO(3)-equivariant. Evidence is from **vision benchmarks** (classification and segmentation under rotation) † — [arXiv 2104.12229](https://arxiv.org/abs/2104.12229)
- Canonical Policy (2025, preprint) uses a VN encoder to canonicalize the input cloud's rotation. The authors claim generalization to unseen in-plane rotations, which is a **pose result, not a shape result** — [arXiv 2505.18474](https://arxiv.org/pdf/2505.18474)
- EquivAct (Yang et al., ICRA 2024) learns SIM(3)-equivariant visuomotor policies from a single source scenario and generalizes zero-shot to scenarios with different scale, position and orientation — [arXiv 2310.16050](https://arxiv.org/pdf/2310.16050)
- HEPi, "Geometry-aware RL for Manipulation of Varying Shapes and Deformable Objects" (OpenReview; I believe ICLR 2025, but OpenReview blocked the fetch).
  - Method: a graph policy with SE(3)-equivariant message passing trained with RL.
  - Search excerpt: gains in returns, sample efficiency and "generalization to unseen objects".
  - I could not read the full text or numbers.

  Source: [OpenReview PDF](https://openreview.net/pdf/053245440a679cf995106c5f750d5905389d2ee8.pdf)
- SO(2)-Equivariant RL (Wang, Walters, Zhu, Platt; ICLR 2022) shows large **sample-efficiency** gains for equivariant DQN/SAC in manipulation with top-down images † — [arXiv 2203.04439](https://arxiv.org/abs/2203.04439). Equivariant Diffusion Policy (Wang et al., CoRL 2024) is similar, for imitation † — [arXiv 2407.01812](https://arxiv.org/abs/2407.01812)
- NDF uses VN equivariance to generalize across **poses** of category instances † — [arXiv 2112.05124](https://arxiv.org/abs/2112.05124)

### Inferences
- In this setup, the frame in which the tool is expressed (mount frame) never changes relative to the tool. The varying part is the **intrinsic shape** (head family, support bend, length), which is exactly the "nonlinear shape change" that EquiBot excludes. SE(3) equivariance of the tool encoder therefore does not address the observed failures (long-lever tools, unseen head families).
- The policy does have a pose-variance problem in a different place: tool–disk relative geometry varies along the path. The cheap way to exploit that is a better **observation frame** (see Q5, Frame Mining), not an equivariant network.
- Possible cheap symmetry: if the task and the tool generator are mirror-symmetric about the mount's sagittal plane, then reflecting the tool cloud, the path, and the lateral action components doubles the effective number of training tool shapes (16 → 32). This is just augmentation and needs no new architecture.
- Cost: VN layers roughly triple the channel memory of a PointNet (3-vector features). This is affordable but buys nothing here. **Not recommended** as a primary direction.

### Gaps
- I found no RL paper that uses equivariant encoders and isolates **shape** (not pose) generalization with few training shapes.
- I could not retrieve HEPi's numbers.

## Q4. Keypoint / affordance representations and contrastive or metric-learned (dynamics-aware) shape embeddings

### Takeaway
For tool use, the strongest generalization evidence comes from **sparse, functional keypoints**: grasp point, function or contact point, and effect point (KETO, GIFT, TOG). These were trained on procedurally generated tools and tested on novel ones, including **pushing, sweeping, hooking and reaching**. Keypoints compress the tool into exactly the quantities the dynamics depend on, so they extrapolate better than a 64-D embedding fitted to 16 shapes. Metric or contrastive embeddings aligned to a task metric (e.g. Dighe & Dantu's SO(3)-calibrated latent, or contrastive rollout embeddings) are promising but have thin evidence. I found no paper that does "dynamically similar tools are close" for RL tool use.

### Cited Findings
- **GIFT (Turpin, Wang, Tsogkas, Dickinson, Garg; RSS 2021).**
  - Training tools were **procedurally generated** from convex meshes (T, X and L shapes).
  - A task-independent detector predicts sparse keypoints; a GNN chooses grasp and interaction keypoint pairs and is trained with REINFORCE from interaction outcomes.
  - Results on novel tools: hooking 60.1 % vs 55.1 % for the best baseline; reaching 61.3 % vs 55.0 %.
  - It matches a human oracle on 2 of 3 tasks.

  Sources: [arXiv 2106.14973](https://arxiv.org/abs/2106.14973); [RSS 2021](https://roboticsproceedings.org/rss17/p060.html)
- KETO (Qin, Fang, Zhu, Fei-Fei, Savarese; ICRA 2020) uses keypoints (grasp, function, effect) predicted from tool point clouds and learned with self-supervision in simulation. Constrained optimization turns them into actions. It generalizes to novel tools for **hammering, pushing and reaching** † — [arXiv 1910.11977](https://arxiv.org/abs/1910.11977)
- Task-Oriented Grasping (Fang et al., RSS 2018 / IJRR) jointly learns task-oriented grasps and manipulation policies from simulated self-supervision on **procedurally generated tool objects**. It generalizes to novel objects in sweeping and hammering † — [arXiv 1806.09266](https://arxiv.org/abs/1806.09266)
- kPAM (Manuelli, Gao, Florence, Tedrake; ISRR 2019) uses semantic 3D keypoints as a category-level object representation. It is robust to large intra-category shape variation where pose-based representations fail † — [arXiv 1903.06684](https://arxiv.org/abs/1903.06684)
- **ToolGen (Qi, Shetty, Lin, Held; arXiv 2310.00156; NSF PAR lists a published version)** argues that prior "data-driven ... latent representations for tools ... cannot generalize because of the lack of compositionality and interpretability". Its alternative is generated tool point-cloud trajectories. Trained with one tool per task, it generalizes to various novel tools and significantly outperforms baselines. These are deformable-object tasks with imitation, not RL — [arXiv 2310.00156](https://arxiv.org/abs/2310.00156); [NSF PAR](https://par.nsf.gov/biblio/10573305-learning-generalizable-tool-use-skills-through-trajectory-generation)
- GeT-USE (late-2025 preprint) first explores "embodiment extensions" (built end-effectors) in simulation to find useful tool geometry, then transfers to visuomotor policies. It reports 30–60 % higher success on three bimanual tool-use tasks — [arXiv 2510.25754](https://arxiv.org/html/2510.25754)
- **Metric-learned embedding aligned with the task metric:** Dighe & Dantu 2026 (preprint) train a point-cloud embedding whose Euclidean latent distance is **calibrated to the SO(3) geodesic error**. Used as RL input, it matches privileged-state and distillation baselines, where generic pretraining was insufficient — [arXiv 2606.21788](https://arxiv.org/abs/2606.21788)
- **Contrastive dynamics-aware embedding:** Physical Reasoning Using Dynamics-Aware Models (Ahmed et al. 2021, preprint) adds a contrastive loss that matches a scene–action pair to the embedding of its simulated rollout, so actions with physically similar outcomes are close. It improves over a DQN baseline on PHYRE — [arXiv 2102.10336](https://arxiv.org/pdf/2102.10336)
- DensePhysNet (Xu et al., RSS 2019) learns dense object representations of physical properties from active interactions (sliding, collisions) that transfer to novel objects † — [arXiv 1906.03853](https://arxiv.org/abs/1906.03853)
- RMA (Kumar et al., RSS 2021) learns a latent "extrinsics" vector from privileged parameters, then regresses it from history. The project already uses this † — [arXiv 2107.04034](https://arxiv.org/abs/2107.04034)

### Inferences
- **Keypoints for this project do not need to be learned.** The generator knows the mount, support and head geometry, so analytic "functional keypoints" are free:
  - head contact-face centre, its outward normal, and its width/extent;
  - tip position (point farthest from the mount along the support);
  - support length and bend angle;
  - lever arm (mount-to-contact-centre vector).

  A 10–20-D descriptor vector, added to or replacing the PointNet embedding, is the cheapest high-prior experiment. Its quantities are physically meaningful and vary continuously, so an MLP fed with them is more likely to interpolate and extrapolate than a 64-D code fitted to 16 shapes. This is the KETO/GIFT argument, and ToolGen's "compositionality and interpretability" argument.
- A **dynamics-aware metric** can be built cheaply with the simulator:
  1. Generate a large pool of procedural tools.
  2. Run a fixed battery of scripted probe pushes per tool in parallel worlds, recording disk displacement and rotation.
  3. Define tool similarity from probe outcomes.
  4. Train the point-cloud encoder with InfoNCE or triplet loss (or simply regress the probe-outcome vector), then freeze it.

  This turns the 16-shape problem into a pretraining problem over thousands of shapes. It also targets exactly what the policy needs: what the tool does to the disk, not what it looks like.
- A simpler version that may get most of the gain: an **auxiliary regression head** on the existing PointNet embedding that predicts the analytic descriptors (or the RMA privileged vector), trained jointly with PPO. This is like PointPatchRL's auxiliary loss, but with geometric targets.

### Gaps
- I found no paper that trains a tool-shape embedding contrastively on **dynamic similarity** and uses it as RL policy input. The closest are Ahmed et al. 2021 (actions, not tools) and Dighe & Dantu 2026 (orientation metric, not dynamics).
- KETO, GIFT and TOG use keypoints with planners or optimizers, not end-to-end PPO. Evidence that keypoint **inputs** to a PPO policy extrapolate to long-lever tools is inferred, not shown.

## Q5. Simple geometric descriptors (bounding boxes, principal axes, tip location, lever arm, distance fields from the tip) as alternatives or additions

### Takeaway
In the only massively parallel PPO comparison I found, a **bounding box matched a 128-point PointNet** (0.97 vs 0.97 success) and beat 32- and 512-point clouds. Geometry-aware inputs mattered mainly for **irregular objects**, such as thin, flat or small ones. Low-dimensional descriptors are cheap and sample-efficient. Paired with the point cloud, they are the most direct fix for "long/long-lever tools fail". The point-cloud frame also matters (Frame Mining).

### Cited Findings
- Mosbach & Behnke 2022 (16,384 environments, PPO):
  - Success: BBox 0.97 ± 0.01, PC-128 0.97 ± 0.00, SQ 0.96, SDF 0.96, PC-512 0.95, COM 0.95, PC-32 0.92.
  - BBox needed 274 M steps (127 min) to reach 95 %, against 232 M (65 min) for PC-128.
  - Geometry awareness gave "significant improvements" for **irregular objects** (dice, plate, knife, fork; up to ~+30 % per object), and little to none for cubic or spherical ones.
  - Superquadrics can mislead for shapes outside their family.

  Source: [Mosbach & Behnke 2022](https://arxiv.org/pdf/2211.10957)
- Mosbach et al. CASE 2023: a **low-dimensional latent shape vector** plus a generalized demonstration suffices for PPO tool use on unseen tools (success 0.55–0.67) — [arXiv 2307.16499](https://arxiv.org/html/2307.16499)
- Hora (Qi et al., CoRL 2022) trains in-hand rotation in simulation with only low-dimensional privileged object properties (position, scale, mass, CoM, friction), estimated online with RMA. It generalizes to a range of real objects of different shapes † — [arXiv 2210.04887](https://arxiv.org/abs/2210.04887)
- Frame Mining (Liu et al., CoRL 2022) shows that the **coordinate frame** in which a point cloud is expressed strongly affects point-cloud RL (ManiSkill). Fusing several candidate frames (e.g. end-effector and target frames) improves sample efficiency and performance † — [arXiv 2210.07442](https://arxiv.org/abs/2210.07442)
- Point-MAE normalizes each local patch relative to its centre point and encodes the centres separately as positional embeddings. This separates local shape from global position † — [arXiv 2203.06604](https://arxiv.org/pdf/2203.06604)

### Inferences
- **Why long or long-lever tools likely fail:** the encoder sees raw mount-frame coordinates (checked in the repo). Long tools put head points at coordinates outside the training range, and ReLU/ELU MLPs extrapolate poorly beyond the support of their inputs. Max-pooling makes the global feature depend on the extreme points, which are exactly the out-of-range head points. With 16 tools, the range of lever lengths seen is tiny.
- Two cheap fixes:
  1. Add the descriptor scalars (lever length, tip/head-centre position, head extent, principal axis) **and** train on a continuous range of lengths.
  2. **Factorize** the cloud: the head centroid or tip (global position, a few explicit numbers) plus head points relative to that centroid (local shape). This is the Point-MAE patch idea, applied to the head.
- A "distance field from the tip" observation is cheap to compute at every step: the vector from the tool tip or contact centre to the disk centre and to the path tangent, in the mount frame. It is probably more useful to the policy than any static shape code, because pushing outcomes depend mainly on contact location relative to the disk.
- Frame choice: next to mount-frame tool points, add the tool's head centroid and contact normal expressed in a **disk-centred or path-tangent frame**. This is Frame Mining's lesson applied to a static cloud.

### Gaps
- Mosbach & Behnke compare descriptors on **training objects only**. I found no study comparing bounding box vs PointNet on held-out shapes under PPO.
- I found no study of tool lever-arm descriptors for RL pushing specifically.

## Q6. Why might surface normals hurt and point count not matter? Literature on point-cloud input noise and augmentation (dropout, jitter, partial views)

### Takeaway
Both findings fit the literature.
- **Point count:** PointNet-style max-pooling depends on a small "critical set" of points, and several RL and imitation studies find that ~128–1024 points are enough. Beyond that, more points add nothing and can slow learning.
- **Normals:** in the vision literature they help a little on clean meshes. In policy learning with few training shapes, extra per-point channels behave like DP3's colour channel. They are a nuisance or identity cue that helps memorization and hurts transfer. Here the normals are noise-free while the positions are jittered, so they offer a clean shortcut around the augmentation.
- **Augmentation:** point-cloud RL papers commonly use resampling, jitter, block masking and imagined points. No clean RL ablation of dropout vs jitter for unseen shapes exists. Geometric diversity in the training tools (more shapes) has the clearest evidence.

### Cited Findings
- **Point count:**
  - Mosbach & Behnke 2022: 128 points was the best trade-off. 32 points gave unstable training and worse performance than COM (0.92 vs 0.95). 512 points converged more slowly (0.95 final) — [Mosbach & Behnke 2022](https://arxiv.org/pdf/2211.10957)
  - DP3 ran no point-count ablation and states that downsampling to 512 or 1024 points with FPS is sufficient for all tasks — [Ze et al. 2024](https://arxiv.org/html/2403.03954)
  - PointNet (Qi et al., CVPR 2017): the max-pooled global feature is determined by a sparse **critical point set**, so the network is robust to missing points (only a few percent accuracy drop with 50 % of points removed on ModelNet40). This is **vision-benchmark** evidence † — [arXiv 1612.00593](https://arxiv.org/abs/1612.00593)
- **Extra per-point features:**
  - DP3: adding RGB colour to points reduced average success from 78.3 % to 72.0 %. In the real world, "DP3 w/ color" matched DP3 on the training cube colour but **failed on other colours and objects** — [Ze et al. 2024](https://arxiv.org/html/2403.03954)
  - Normals help on clean-mesh classification: PointNet++ (Qi et al., NeurIPS 2017) reports ModelNet40 accuracy of 90.7 % with xyz and 91.9 % with normals. This is a **vision benchmark** † — [arXiv 1706.02413](https://arxiv.org/abs/1706.02413)
  - Counter-example in RL: Huang et al. 2021 used points **with normals** successfully, but with 85 training objects and a frozen, pretrained encoder — [Huang et al. 2021](https://arxiv.org/html/2111.03062)
  - OBSBench: "adding appearance and coordinate information can improve point cloud methods" (abstract), so extra channels are not harmful in general. The effect depends on the setting — [Zhu et al. 2024](https://arxiv.org/abs/2402.02500)
- **Augmentation and noise in point-cloud policies:**
  - DexPoint (Qin et al., CoRL 2022): PPO on point clouds. It adds **imagined hand points** as augmented input and contact-based rewards, and transfers to unseen objects sim-to-real — [arXiv 2211.09423](https://arxiv.org/abs/2211.09423); [PMLR](https://proceedings.mlr.press/v205/qin23a/qin23a.pdf)
  - PartManip (Geng et al., CVPR 2023): **point-cloud jittering** (distance 0.1) plus strong colour randomization per episode during state-to-vision distillation, for cross-category part manipulation — [arXiv 2303.16958](https://arxiv.org/pdf/2303.16958)
  - ManiVID-3D (2025, preprint): masks **contiguous blocks of points** (occlusion-style dropout) during training for view-invariant RL — [arXiv 2509.11125](https://arxiv.org/html/2509.11125)
  - Huang et al. 2021 **resample the cloud every timestep**. Their encoder pretraining randomly samples surface points and applies random rotations — [Huang et al. 2021](https://arxiv.org/html/2111.03062)
  - Image-RL analogue: RAD (Laskin et al., NeurIPS 2020) and DrQ (Kostrikov et al., ICLR 2021) show that simple input augmentations (crops, shifts) improve sample efficiency and generalization in pixel-based RL † — [arXiv 2004.14990](https://arxiv.org/abs/2004.14990); [arXiv 2004.13649](https://arxiv.org/abs/2004.13649)
- **Shape diversity:**
  - Huang et al. 2021: generalization improved from 10 → 40 → 85 training objects, and a shape-aware policy scales better — [Huang et al. 2021](https://arxiv.org/html/2111.03062)
  - Mosbach et al. 2023 attribute their train/test gap to the 10-instance training set — [arXiv 2307.16499](https://arxiv.org/html/2307.16499)
  - A humanoid dexterity paper reports that randomized primitive shapes yield strong generalization to unseen objects — [arXiv 2502.20396](https://arxiv.org/pdf/2502.20396)

### Inferences
- **Normals in this project.** The repo adds 2 mm noise to positions only, so normals are an exact, noise-free channel. On procedurally generated box and cylinder parts, normals are nearly piecewise constant and encode which face of which part a point lies on. Combined with positions, that is a near-perfect fingerprint of each of the 16 tools. It lets the encoder and the LSTM memorize tool identity and look up a per-tool strategy instead of learning a geometric mapping. This is the same mechanism as DP3's colour channel. A 6-D input also gives the shared point-MLP more capacity per point for this lookup. The observed −12 points is consistent with that.
- The test for this mechanism: add normal noise (angular jitter) or replace exact normals with normals estimated from the jittered points. If the harm disappears, the shortcut explanation is supported.
- **Point count.** 64 vs 128 points gives the same max-pooled features when the tool is small and smooth: the critical set is covered either way. The information limit is the 16 shapes, not the sampling density. More points would only matter for very thin features of the head.
- **Augmentations likely to help, in order of expected value:**
  1. **Geometry-level diversity**: more procedural tools, or continuous length and bend randomization of the 16 base tools, applied to the physical tool and not just the observation.
  2. **Mirror augmentation**, if the task is symmetric.
  3. **Per-step resampling** instead of per-episode. The LSTM can average it, and it prevents slot-level memorization.
  4. Random point dropout to 32–64 of the bank points (pad by duplication) and larger jitter (2 → 5 mm).
  5. Block masking (partial views), mainly relevant for a sim-to-real perception pipeline.

  Observation-only scale augmentation is **harmful** here, because scale changes the dynamics (lever arm). It must be paired with a physically scaled tool.

### Gaps
- I found no point-cloud RL paper that ablates surface normals against held-out shapes. The normals explanation is an inference from DP3's colour result and from this project's augmentation code.
- I found no clean RL ablation comparing jitter, dropout and partial-view augmentation on unseen-shape generalization.

## Q7. Per-method synthesis: evidence for unseen-shape generalization, integration cost with PPO and 16,384 worlds, and one concrete experiment each

### Takeaway
Prioritize, cheapest and highest-prior first:
1. Analytic functional descriptors and keypoints, plus an auxiliary descriptor-prediction loss.
2. Training-shape diversity (procedural length, bend and mirror augmentation) and normal-free or noisy-normal inputs.
3. A frozen encoder pretrained on thousands of procedural tools with geometry or dynamics targets.
4. Relational SDF or tip-distance features to the disk.

Off-the-shelf Point-MAE, Point-BERT or ULIP, equivariant encoders, NDF/EDF, and more points are unlikely to help (reasons below).

### Cited Findings
Each row repeats the key evidence from Q1–Q6, so it carries its citations inline.

| Method | Evidence for unseen-shape generalization (setting) | Integration cost with PPO and 16,384 worlds | Concrete experiment here |
|---|---|---|---|
| End-to-end DP3-style PointNet (current) | Simple encoder ≫ PointNet++/PointNeXt/pretrained in imitation ([DP3](https://arxiv.org/html/2403.03954)); point clouds generalize better than RGB(D) ([OBSBench](https://arxiv.org/abs/2402.02500)) | Already integrated; per-sample MLP on 64×3 | Baseline. Re-run with per-step resampling and 5 mm jitter |
| Off-the-shelf pretrained (Point-MAE, Point-BERT, ULIP, PointNeXt) | Pretrained PointNeXt/PointNet++ 8.8 / 6.8 % vs 78.3 % ([DP3](https://arxiv.org/html/2403.03954)); fine-tuned Point-MAE "fails to learn" in RL reorientation ([Dighe & Dantu 2026, preprint](https://arxiv.org/abs/2606.21788)); generalization claims are from vision benchmarks ([Point-MAE](https://arxiv.org/pdf/2203.06604)) | Frozen: embed once per reset, needs 1024-pt input. Fine-tuned: transformer backward per sample (de-duplicate per episode) | Negative control: frozen Point-MAE ShapeNet checkpoint (1024 pts) → linear → LSTM vs current. Expect ≤ current |
| Task-pretrained frozen encoder | Frozen 68.8 % vs fine-tuned 59.8 % on held-out objects; fine-tuned ≈ no encoder ([Huang et al. 2021](https://arxiv.org/html/2111.03062)) | Offline pretraining; ~0 rollout cost; encoder excluded from PPO update | Pretrain PointNet on 5–10 k generated tools (exclude test head families) to predict occupancy and descriptors; freeze; compare vs end-to-end and vs "freeze then fine-tune at 0.1× LR" |
| Auxiliary self-supervised loss (joint) | Masked reconstruction improves point-cloud RL incl. geometry variation ([PointPatchRL, CoRL 2024](https://proceedings.mlr.press/v270/gyenes25a.html)) | One extra head and loss in the PPO update | Aux MSE head on the 64-D embedding predicting analytic descriptors (lever arm, tip, head extents); weight sweep {0.01, 0.1, 1} |
| Implicit SDF (relational query) | 5-D fingertip SDF learned fastest to 90 % (training objects only) ([Mosbach & Behnke 2022](https://arxiv.org/pdf/2211.10957)) | Voxel SDF per tool; 0.31 ms lookup for 16,384 envs | Tool SDF value and gradient at 8 disk-rim points (mount frame) added to obs; ablate with and without PointNet |
| Latent shape code (DeepSDF/PCA) | Unseen-tool success 0.55–0.67 with PPO, 10 train tools per category ([Mosbach et al. CASE 2023](https://arxiv.org/html/2307.16499)) | Offline fit; tiny obs | Only worthwhile if fitted on thousands of generated tools; otherwise same limit as current |
| BPS (fixed basis-point distances) | Vision/registration only ([Prokudin et al. ICCV 2019](https://arxiv.org/abs/1908.09186)) † | Precompute per tool; zero runtime | 128 fixed basis points in the mount-frame box → distance vector → MLP; compare to PointNet on unseen families |
| SE(3)/SIM(3)-equivariant (VN, EquiBot) | Pose and scale generalization; "does not handle nonlinear changes in object shapes" ([EquiBot](https://arxiv.org/html/2407.01479)) | VN layers ~3× channel memory | Low priority. Use mirror augmentation instead (16 → 32 shapes) |
| NDF/EDF | Category-level, demonstration-based, pose generalization ([NDF](https://arxiv.org/abs/2112.05124)) † | Test-time optimization; poor PPO fit | Not recommended |
| Functional keypoints / descriptors | Keypoint tool use generalizes to novel tools for pushing, hooking, reaching ([KETO](https://arxiv.org/abs/1910.11977) †; [GIFT](https://arxiv.org/abs/2106.14973)); BBox = PC-128 under PPO ([Mosbach & Behnke](https://arxiv.org/pdf/2211.10957)) | Analytic from generator; ~10–20 floats | (a) PointNet + descriptors, (b) descriptors only, (c) factorized head-centroid + local head cloud. Evaluate on long-lever and unseen-family splits |
| Dynamics-aware contrastive embedding | Contrastive rollout-similarity loss helps DQN on PHYRE ([Ahmed et al. 2021, preprint](https://arxiv.org/pdf/2102.10336)); task-metric-calibrated latent works for RL ([Dighe & Dantu 2026, preprint](https://arxiv.org/abs/2606.21788)) | Offline probe rollouts in parallel worlds and encoder pretraining; frozen at RL time | Run 8 scripted probe pushes per tool on 5 k tools; InfoNCE between cloud embedding and probe-outcome vector; freeze; compare |
| Augmentation / shape diversity | 10→40→85 objects improves held-out ([Huang et al. 2021](https://arxiv.org/html/2111.03062)); resampling, jitter and masking are used in [DexPoint](https://arxiv.org/abs/2211.09423), [PartManip](https://arxiv.org/pdf/2303.16958), [ManiVID-3D](https://arxiv.org/html/2509.11125) | Free (observation) to moderate (physical tool variants per world) | Training-tool sweep 16 → 64 → 256 (same families) as an upper bound; plus continuous length and bend randomization of the 16 tools |

### Inferences
- **What is likely NOT to help, and why:**
  1. **Off-the-shelf generic pretrained transformers (Point-MAE, Point-BERT, ULIP, PointNeXt)**, frozen or fine-tuned.
     - Their features encode semantic category, not mount-frame metric quantities.
     - ShapeNet contains no procedural mount-support-head tools.
     - PPO gradients destroy pretrained features when fine-tuning (Huang).
     - Larger backbones did worse in DP3.
  2. **SE(3)/SIM(3) equivariance.** The tool pose is canonical by construction, and the variation is non-rigid shape change, which equivariance does not cover (EquiBot).
  3. **NDF/EDF.** They solve category-level pose and correspondence from demonstrations with test-time optimization.
  4. **More points, or richer per-point features** (normals, curvature). Point count is already saturated, and extra exact channels act as identity shortcuts with 16 shapes.
  5. **A bigger or deeper end-to-end encoder.** With 16 distinct inputs, more capacity means more memorization.
- **Most likely to help:**
  1. **Explicit, continuous, physically meaningful descriptors** of the tool (lever arm, tip and head position, head width and normal), as input and/or auxiliary targets.
  2. **Pretraining or regularizing the shape encoder over the generator's full distribution** of tools, not just the 16 used for RL.
  3. **Relational features** between the tool and the disk (SDF or tip-to-disk vectors).
  4. **Training-time diversity** in the physical tools.
- The long-lever failure is most plausibly an **extrapolation** problem: raw coordinates out of range, plus only a few lever lengths in training. Better embeddings cannot fully fix it. Descriptors plus continuous length randomization in training are the targeted remedies.
- **Compute.** The tool embedding is constant within an episode, so every option except fine-tuning a large transformer adds negligible cost at 16,384 worlds.
  - SDF voxel lookups were measured at 0.31 ms per step for 16,384 environments ([Mosbach & Behnke 2022](https://arxiv.org/pdf/2211.10957)).
  - PPO tool use with a low-dimensional shape latent trained in < 3 h on one A6000 at 16,384 agents ([Mosbach et al. 2023](https://arxiv.org/html/2307.16499)).

### Gaps
- None of the cited works match this exact setting: PPO, rigid tool-mediated **pushing**, 16 procedural tools, unseen head families. Every recommendation above transfers evidence from neighbouring settings: grasping, in-hand reorientation, tool use with planners, and imitation.
- I could not verify quantitative held-out-shape results for OBSBench, HEPi or PointPatchRL beyond the abstracts and excerpts.
- I found no published data on how many procedural training tools are needed for PPO tool-use policies to saturate held-out generalization. The 16 → 64 → 256 sweep would be new evidence.
