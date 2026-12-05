# Training-distribution design for unseen-tool generalization (object/morphology count, procedural generation, geometric DR, UED/curricula)

Project frame used for the relevance calls below: Franka pushes a disk with procedurally generated rigid tools in mjlab / MuJoCo Warp, PPO (RSL-RL), 16,384 worlds split evenly over 16 fixed training tools, 1,000 iterations. Results so far: 72 % on held-out tools, 56 % on unseen head families, and every policy fails on tools outside the training range (30 cm, large lever arm) and on some hooks and hammers.

Citation convention: authors (short), year, venue. "Preprint" means arXiv-only, or that the fetched page named no venue. I mark facts that come only from a search-result snippet rather than a fetched page as "(snippet)".

---

## Q1. How does zero-shot generalization scale with the number of training objects or morphologies, and are there diminishing returns?

### Takeaway
Every study I found shows held-out performance rising with the number of distinct training objects or bodies. In robotics, more distinct instances help more than more data per instance. Reported saturation points are far above 16: about 100 bodies per morphology class in legged locomotion, and none reached in random-object grasping. CoinRun agents still overfit at 16,000 levels. A bank of 16 tools is almost certainly on the steep part of the curve.

### Cited Findings
- **Embodiment scaling (Ai, Dai, Bohlinger, … Peters, Su, 2025, CoRL 2025).** GenBot-1K has 1,012 procedurally generated robots (348 humanoids, 332 quadrupeds, 332 hexapods). They vary link and body scale, the number of knee joints per leg and the joint limits, and 20 % are held out. Within a class, going from 5 % to 100 % of the training embodiments "can double the cumulative reward" on unseen bodies. Quadrupeds and hexapods saturate around 100 training embodiments, while humanoids keep improving. A policy trained on all three classes rises from a reward of about 18 to nearly 30, and the best cross-class policy gets 2–5× the reward of single-class policies on the mixed test set. — [arXiv 2505.05753](https://arxiv.org/html/2505.05753v2); [PMLR v305](https://proceedings.mlr.press/v305/ai25a.html)
- **Same paper, embodiments versus data.** With 5 % of the embodiments, raising the number of trajectories per embodiment saturates at about 4× the base data, and further gains are negligible. The authors conclude that it is "ineffective to only increase data volume on a small set of embodiments" and that "Embodiment scaling is essential." — [arXiv 2505.05753](https://arxiv.org/html/2505.05753v2)
- **Same paper, setup and diversity.** Training used one PPO expert per embodiment in Isaac Lab with 4,096 environments each (about 5 days on 160 GPUs), then behaviour-cloning distillation into a single URMA student. Training subsets were random draws; no sampling strategy or curriculum over embodiments was studied. The weaker transfer to the H1 humanoid was read as "highlighting the need for potentially even more diverse humanoid robots in the training set." — [arXiv 2505.05753](https://arxiv.org/html/2505.05753v2)
- **Data scaling laws in imitation learning (Lin, Hu, Sheng, Wen, You, Gao, 2024, ICLR 2025).** Generalization to new objects and environments follows a roughly power-law relation with the number of training environments and objects. With environments and objects fixed, the number of demonstrations shows no clear power law, so object diversity matters more than demonstration count. They extrapolate that a 0.99 normalized score on Mouse Arrangement would need 1,191 environment-object pairs, which they did not verify. The data came from more than 40k demonstrations and more than 15k real rollouts. — [arXiv 2410.18647](https://arxiv.org/abs/2410.18647); [ICLR 2025](https://iclr.cc/virtual/2025/poster/28305)
- **Random procedurally generated objects (Tobin et al., 2017, arXiv; IROS 2018 per my recollection, the fetched page lists no venue).** Each training object is 1–15 convex primitives (V-HACD parts of ShapeNet meshes), each scaled to 1–15 cm and placed so that it intersects an earlier one. Training on 1M random objects reaches 0.92 grasp success on held-out YCB objects in simulation, against 0.93 for 1M ShapeNet objects. With smaller training sets the realistic objects do "significantly better". On the number of unique objects, "performance does not appear to have saturated yet." — [arXiv 1710.06425](https://ar5iv.labs.arxiv.org/html/1710.06425)
- **Levels in procedurally generated games (Cobbe, Klimov, Hesse, Kim, Schulman, 2019, ICML 2019).** Agents trained on 100 to 16,000 CoinRun levels overfit substantially below about 4,000 levels, and overfitting is still visible at 16,000. — [PMLR v97](https://proceedings.mlr.press/v97/cobbe19a.html); [OpenAI blog](https://openai.com/index/quantifying-generalization-in-reinforcement-learning)
- **MetaMorph (Gupta, Fan, Ganguli, Fei-Fei, 2022, ICLR 2022).** Trained on 100 UNIMAL morphologies, tested on 100 different ones, and shows zero-shot generalization. Training used no dynamics randomization, yet the policy still generalized to dynamics and kinematics variations at test time. The fetched text has no ablation over the number of training morphologies. — [ar5iv 2203.11931](https://ar5iv.labs.arxiv.org/html/2203.11931)
- **AnyMorph (Trabucco, Phielipp, Berseth, 2022, ICML 2022).** Trains on up to 32 morphologies at once and reports an 82 % lead in training and 32 % in zero-shot generalization on the benchmark with the most morphologies. It learns morphology tokens and needs no hand-written description. — [PMLR v162](https://proceedings.mlr.press/v162/trabucco22b.html)
- **General in-hand reorientation (Chen, Xu, Agrawal, 2021, CoRL 2021 oral).** Reorients "over 2000 geometrically different objects" and reports strong zero-shot transfer to new objects. The abstract gives no curve against object count. — [arXiv 2111.03043](https://arxiv.org/abs/2111.03043)
- **Visual Dexterity (Chen, Tippur, Wu, Kumar, Adelson, Agrawal, 2023, Science Robotics 8(84)).** An RL policy trained in simulation is tested in the real world on shapes not used in training. The unseen duck object was dropped in 56 % of trials; when not dropped, it was within 0.4 rad of the target 75 % of the time. — [arXiv 2211.11744](https://arxiv.org/abs/2211.11744)
- **UniDexGrasp++ (Wan, Geng, Liu, Shan, Yang, Yi, Wang, 2023; arXiv; ICCV 2023 per my recollection, the fetched page lists no venue).** Trains on the UniDexGrasp set of 3,165 object instances in 133 categories. Plain PPO without a curriculum reaches only 30.5 % train and 23.4 % test, so with thousands of objects the curriculum and specialist scheme carries much of the result (Q4). — [ar5iv 2304.00464](https://ar5iv.labs.arxiv.org/html/2304.00464)

### Inferences
- With 16 tools, each tool gets 1,024 worlds. The Ai et al. result says the compute would buy more generalization if spread over more distinct tools than spent sampling the same 16 many times. The 72 % (held-out) vs 56 % (unseen head family) gap fits a diversity limit on head geometry; 12 head shapes is a very small "class" count.
- The pattern across domains is a roughly log-linear or power-law rise that flattens in the hundreds for state-based policies with a structured generator (legged bodies), and keeps rising into the thousands for open-ended geometry (grasping, games). A 30-parameter tool generator sits between the two. A reasonable expectation is clear gains from 16 → 64 → 256 and smaller ones beyond 256–1,000. That is an extrapolation, not a reported number.
- More tools do not fix extrapolation. All the scaling results are interpolation within the generator's support. The 30 cm and large-lever-arm failures need wider generator ranges (Q2, Q3), not only a larger bank.
- UniDexGrasp++'s 30 % no-curriculum baseline is a warning: going to hundreds of hard tools can hurt PPO optimization unless easy tools stay in the mix or a curriculum is used.

### Gaps
- I found no study that scales the number of tools in tool-use RL and plots held-out success against it. The closest analogues are objects in grasping and bodies in locomotion.
- I did not fetch UniDexGrasp (Xu et al., CVPR 2023), DexPoint (Qin et al., CoRL 2022) or One Policy to Control Them All (Huang, Mordatch, Pathak, ICML 2020, arXiv 2007.04976). I do not report their object counts or scaling results.
- MetaMorph's training-set-size ablation (if any) and Procgen's level-count curves (Cobbe et al., ICML 2020) were not in the fetched text.

---

## Q2. What do procedural generation and geometric domain randomization offer, and how can shapes vary per episode when assets cannot change per episode?

### Takeaway
Procedurally generated, deliberately unrealistic shapes can match realistic training shapes once there are enough of them (Tobin et al.). Tool-use work has used procedural tool generators since 2018. In mjlab, mesh assets are fixed per world for the whole run, but the size, position and orientation of primitive geoms (box, capsule, cylinder, sphere, ellipsoid) can be randomized per world at every reset. A tool built from a fixed chain of primitives can therefore change shape every episode without recompiling.

### Cited Findings
- Tobin et al.'s random objects from 1–15 convex primitives reach 0.92 grasp success on held-out YCB, against 0.93 for ShapeNet. Realism matters only at small dataset sizes. — [arXiv 1710.06425](https://ar5iv.labs.arxiv.org/html/1710.06425)
- **Task-oriented grasping for tool use (Fang, Zhu, Garg, Kurenkov, Mehta, Fei-Fei, Savarese, 2018, RSS 2018).** Trained with "large-scale simulated self-supervision with procedurally generated tool objects" for sweeping (71.1 % task success) and hammering (80.0 %), in simulation and on a real robot. — [arXiv 1806.09266](https://arxiv.org/abs/1806.09266)
- **KETO (Qin, Fang, Zhu, Fei-Fei, Savarese, 2019, arXiv; ICRA 2020 per my recollection).** Keypoint representations for tool manipulation, learned from self-supervised interaction, aimed at "novel objects as tools". The abstract does not state the tool-set size. — [arXiv 1910.11977](https://arxiv.org/abs/1910.11977)
- **GET-USE (2025, preprint) (snippet).** Notes that several prior works used "procedurally generated tools based on engineered shape primitives" and argues that learning from those alone needs much more diverse data. — [arXiv 2510.25754](https://www.arxiv.org/pdf/2510.25754)
- **ToolGen (Qi et al., 2023, preprint) (snippet).** Trained on one demonstration tool per task, it generalizes to unseen tools through trajectory generation plus pose optimization; it is not RL. — [arXiv 2310.00156](https://arxiv.org/html/2310.00156v5)
- **mjlab heterogeneous worlds.** "Variant assignment is fixed at `Simulation` initialization and does not resample on episode reset"; "World W's mesh asset is whatever it was assigned at init for the lifetime of the simulation." Variants must share the body tree, joint topology, primitive (non-mesh) geoms and actuators/sensors. They may differ in mesh assets, the number of mesh geoms per body and role, and per-mesh-geom friction and mass. Variants must be floating-base, with a freejoint at the root. — [mjlab: Heterogeneous Worlds](https://mujocolab.github.io/mjlab/main/source/entity/per_world_mesh.html)
- **mjlab DR.** Available functions are `dr.geom_size`, `geom_pos`, `geom_quat`, `geom_friction`, `body_pos`, `body_quat`, `pseudo_inertia` and others. They run in `startup`, `reset` or `interval` mode. "`dr.geom_size()` only supports primitive geom types (sphere, capsule, ellipsoid, cylinder, box)", and a mesh geom raises a `ValueError`. Mesh fields "lack the per-world dimension, so per-world variation is not possible", so there is no per-world mesh scale. After a `geom_size` change, `set_const` (FIXED) recomputes `geom_rbound` and `geom_aabb`, and the EventManager calls it automatically. MuJoCo Warp "uses BVH only for rendering, not collision." — [mjlab: Domain Randomization](https://mujocolab.github.io/mjlab/main/source/randomization.html)
- **Isaac Lab, for comparison.** `MultiAssetSpawnerCfg` / `MultiUsdFileCfg` spawn a different asset per environment at scene creation (`random_choice=True`). This requires turning physics replication off, and the choice is fixed for the run. — [Isaac Lab: Spawning Multiple Assets](https://isaac-sim.github.io/IsaacLab/main/source/how-to/multi_asset_spawning.html)

### Inferences
- **A concrete per-episode scheme for mjlab: two tool families in one run.**
  - (a) *Mesh bank.* The existing generator produces many mesh variants with fixed per-world assignment, and keeps the head families that need curved or complex geometry.
  - (b) *Primitive skeleton.* One fixed entity is a chain of K capsules or boxes: mount, up to 4 support segments, and a 2–4-box head that can form T, L, hook, hammer or rake shapes. `dr.geom_size` / `geom_pos` / `geom_quat` in `reset` mode give a new continuous shape every episode, with length and lever arm able to cover 3.5–35 cm. Unused segments can be shrunk and hidden inside a neighbour.
  - The two families must be separate entities or separate variant sets, because primitive geoms must match across variants.
  - The PointNet embedding then needs a point cloud for the per-episode geometry. Sampling points on boxes and capsules analytically on the GPU is cheap. This is untested here: check that the contact behaviour of capsule and box tools matches the mesh tools well enough.
- `body_mass` / `pseudo_inertia` DR on the tool should follow geometry DR, otherwise a long lever arm keeps the inertia of a short tool.
- Per Tobin et al., realism of the generated shapes is not the main concern. Diversity and count are, and so is support coverage: generator ranges must include the 30 cm and large-lever cases if they are to be solved.

### Gaps
- I found no paper that reports RL pushing with procedurally generated tools and a held-out-tool scaling curve. The tool-use papers above (RSS 2018, KETO) give successes but, in the fetched abstracts, no generalization curves against the number of tools.
- I did not verify whether MuJoCo Warp's capsule/box collision path is faster or slower than mesh-mesh collision for this scene.
- I did not fetch GenSim (Wang et al., ICLR 2024) or RoboGen (Wang et al., ICML 2024). From general knowledge, both generate tasks and assets with LLMs; I report no specifics.

---

## Q3. What do unsupervised environment design and automatic curricula (PAIRED, PLR, Robust PLR, ACCEL, POET, ADR) offer, and how do they apply when a "level" is a tool that needs recompiling?

### Takeaway
Replay-based UED (PLR, Robust PLR) and SFL work by curating levels from a random generator. That fits a bank-plus-generator setup if prioritization happens at phase boundaries, with the sim rebuilt and new world-assignment weights. Adversarial generators (PAIRED) and editing-based methods (ACCEL, POET) need fast, in-loop level creation and are a poor fit. ADR-style range expansion is the natural tool for pushing length and lever-arm ranges outward. The most recent evidence (Rutherford et al., NeurIPS 2024) finds that the usual regret proxies track success rate, and that a simple learnability score p(1−p) works better.

### Cited Findings
- **PLR (Jiang, Grefenstette, Rocktäschel, 2020, arXiv 2010.03934; ICML 2021 per my recollection).**
  - Scoring: each level is scored by the L1 value loss (GAE magnitude), which was "a highly effective scoring function", better than entropy and TD-error scores.
  - Sampling: rank prioritization h = 1/rank with temperature β = 0.1, mixed with a staleness distribution by ρ = 0.1 (Procgen) or 0.3 (MiniGrid). Gains appeared only with score and staleness together. The replay probability equals the fraction of training levels already seen.
  - Results: on 200 Procgen training levels it significantly improved test return on 10 of 16 games. Combined with prior methods it gave "over 76 % improvement in test return relative to standard RL baselines."
  - — [arXiv 2010.03934](https://arxiv.org/abs/2010.03934); [ar5iv](https://ar5iv.labs.arxiv.org/html/2010.03934)
- **Robust PLR / PLR⊥ (Jiang, Dennis, Parker-Holder, Foerster, Grefenstette, Rocktäschel, 2021, NeurIPS 2021).** Does not update the policy on uncurated (random) levels, only on replayed ones. This gives a robustness guarantee at Nash equilibria and better zero-shot OOD transfer, despite training on less data. — [arXiv 2110.02439](https://arxiv.org/abs/2110.02439)
- **ACCEL (Parker-Holder, Jiang, Dennis, Samvelyan, Foerster, Grefenstette, Rocktäschel, 2022, arXiv 2203.01302; ICML 2022 per my recollection).** A regret-based curriculum that edits replayed levels so that complexity compounds "at the frontier of the agent's capabilities". — [arXiv 2203.01302](https://arxiv.org/abs/2203.01302)
- **PAIRED (Dennis et al., 2020, NeurIPS 2020).** An adversarial teacher generates levels to maximize regret between a protagonist and an antagonist agent. Later work (PLR family) was motivated partly by its shortcomings. — [arXiv 2012.02096](https://arxiv.org/pdf/2012.02096) (snippet via [search summary](https://arxiv.org/html/2411.01775v1))
- **No Regrets / SFL (Rutherford, Beukman, Willi, Lacerda, Hawes, Foerster, 2024, NeurIPS 2024).**
  - Regret proxies: MaxMC and positive value loss correlate with success rate, not with regret or learnability. Buffer levels chosen by PLR(PVL) have mean learnability 0.01 at 0.85 success, and ACCEL(MaxMC) 0.01 at 0.97 success. SFL's buffer has 0.22 at 0.59 success.
  - SFL algorithm: sample N random levels, roll out the current policy, score each by p(1−p), keep the top K, then train T PPO iterations on a ρ mix of buffer levels and fresh random levels. Defaults are T = 50, ρ = 0.5, N = 5,000, K = 1,000, N_L = 256.
  - Results: on multi-agent JaxNav (a 2D differential-drive robot navigation task with continuous actions), the latest UED methods "fail to outperform Domain Randomisation". SFL beats DR, PLR and ACCEL on single-agent JaxNav and XLand-Minigrid.
  - Scope: SFL is stated for deterministic, binary-outcome settings. Tuning took about 60 runs for SFL against 90 for PLR and 270 for ACCEL.
  - — [arXiv 2408.15099](https://arxiv.org/html/2408.15099v3); [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1d0ed12c3fda52f2c241a0cebcf739a6-Abstract.html)
- **ADR (OpenAI, Akkaya et al., 2019, preprint).**
  - Mechanism: each parameter starts as a single value. With probability p_b one parameter is pinned to a random boundary and evaluated, and the scores are buffered. When the buffer reaches m scores, the boundary moves out by Δ if the mean is ≥ t_H and in by Δ if ≤ t_L, separately for lower and upper bounds.
  - Results: higher ADR entropy went with better transfer. Block policies went from 1.4 mean real successes (ADR Small, −0.881 nats per dimension) to 32.0 (ADR XXL, 0.393). Fixed-randomization runs trained from scratch learned more slowly as entropy grew, and the paper suggests very high fixed entropy might stop learning altogether.
  - — [ar5iv 1910.07113](https://ar5iv.labs.arxiv.org/html/1910.07113)
- **ALP-GMM (Portelas, Colas, Hofmann, Oudeyer, 2019, CoRL 2019).** A teacher samples procedural-generation parameters to maximize absolute learning progress, modelled with Gaussian mixtures. It is studied on parameterized BipedalWalker, including different embodiments, robustness to unlearnable regions and high-dimensional parameter spaces. — [arXiv 1910.07224](https://arxiv.org/abs/1910.07224)
- **Robotics UED examples (snippets).** Eurekaverse uses LLM-based environment design for quadruped obstacle courses with sim-to-real transfer. Active Task Randomization samples tasks for diversity and feasibility, with real-world generalization to unseen object shapes. — [Eurekaverse, arXiv 2411.01775](https://arxiv.org/html/2411.01775v1); [Active Task Randomization, arXiv 2211.06134](https://ar5iv.labs.arxiv.org/html/2211.06134)
- **Greedy Shape Curriculum (Zhang, Clegg, Ha, Turk, Ye, 2023, Eurographics 2023).** Morphs intermediate shapes from a source object to a target, with a greedy curriculum search, because naive progressive morphing "often falls short". — [arXiv 2303.12726](https://arxiv.org/abs/2303.12726)

### Inferences
- **Map to mjlab.** A tool is a "level", but world assignment is fixed at sim build. Every UED method therefore has to run at phase granularity: train P iterations, evaluate, choose the next bank or its weights, rebuild, resume from checkpoint. The `VariantEntityCfg.assignment` dict of weights (Q5) turns a PLR/SFL sampling distribution directly into worlds per tool. Paths, unlike tools, can be curated per episode.
- **SFL is the best fit:**
  - Pushing success is binary.
  - Simulation is deterministic given the path.
  - The learnability score needs only success rates from an evaluation pass.
  - It has the fewest hyperparameters and the strongest recent evidence against DR.
  - "Fresh random levels" maps onto newly generated tools in each phase.
- **PLR-style value-loss scores** are cheap to log from PPO rollouts, grouped by tool ID. SFL's analysis says they mostly track success rate, so use success-based learnability as the main score and value loss only as a diagnostic.
- **Not worth it here:**
  - *PAIRED:* an RL-trained adversary has to emit tool designs, mesh compile and rebuild sit in the loop, a second antagonist policy doubles the cost, and the UED literature itself reports its weaknesses.
  - *POET:* a population of agents multiplies compute.
  - *Full ACCEL:* in-loop edits of levels every few updates are impossible with recompile-at-rebuild, though a phase-level "mutate the most learnable tools" variant is cheap to try (Q6).
  - *LLM-driven task or environment generators* (Eurekaverse, GenSim, RoboGen): the task is fixed, only geometry varies, and a parametric generator already exists.
  - *Shape-morph curricula:* they target one source-to-target pair, not a distribution.
- **ADR fits the specific extrapolation failure.** Its "start narrow, widen when the boundary is solved" rule maps onto generator ranges: total length, lever arm (head offset from the support axis), bend count, head size. The OpenAI finding that very wide fixed ranges slow learning is the argument for ADR over jumping straight to 3.5–35 cm. In mjlab, the boundary evaluation can be per-episode for primitive-skeleton tools (Q2), or per-phase for mesh tools.

### Gaps
- I found no paper that applies PLR, ACCEL or SFL to a bank of robot tools or object meshes. All UED evidence is from 2D/grid/navigation or BipedalWalker-type domains.
- I did not fetch POET (Wang, Lehman, Clune, Stanley, 2019, arXiv 1901.01753), Enhanced POET, Active Domain Randomization (Mehta et al., CoRL 2019) or DRED (Garcin et al., 2024); I report no specifics.
- I did not get numeric ADR thresholds (m, Δ, t_L, t_H, p_b) from the fetched part of the paper.

---

## Q4. Curriculum on tool or path difficulty, and prioritized sampling within a fixed tool bank

### Takeaway
Three proven patterns transfer directly:
- **Per-agent level curriculum (Rudin et al.):** cheap and per-episode. Here it applies to path difficulty.
- **Performance-balanced sampling across morphologies (MetaMorph):** it fights "rich get richer". Here it applies to tools at phase level, through assignment weights.
- **Geometry-clustered curricula and specialists (UniDexGrasp++):** large gains when there are thousands of objects, but costly.

### Cited Findings
- **Terrain curriculum (Rudin, Hoeller, Reist, Hutter, 2021, CoRL 2021).**
  - Setup: 5 terrain types with rising difficulty (steps 5→20 cm, slopes 0→25°), 4,096 robots.
  - Rules: "If a robot manages to walk past the borders of its terrain, its level is increased"; if "it moved by less than half of the distance required by its target velocity, its level is reduced"; "Robots solving the highest level are looped back to a randomly selected level" to keep diversity and avoid forgetting.
  - Rationale: with thousands of robots, "their current progress in the curriculum" serves as the performance distribution, at near-zero cost and with no tuning.
  - — [ar5iv 2109.11978](https://ar5iv.labs.arxiv.org/html/2109.11978)
- **MetaMorph dynamic balancing.** Robots are sampled uniformly during warm-up, then with probability based on an EMA of episode length (metric 1000/E_k), so harder robots with shorter episodes are sampled more. This counters a "rich gets richer" dynamic in multi-morphology PPO. — [ar5iv 2203.11931](https://ar5iv.labs.arxiv.org/html/2203.11931)
- **UniDexGrasp++ GeoCurriculum and GiGSL.**
  - *GeoCurriculum:* object point clouds are embedded with a frozen autoencoder. Training starts from the single task nearest the feature-space centre, then adds the tasks nearest the sub-cluster centres in stages of 1 → 300 → 900 → all tasks.
  - *GiGSL:* K-means (K = 20) on geometry features gives 20 PPO specialists, which are distilled into one generalist by DAgger with a critic. The loop repeats until the gain is below 0.5 %.
  - State-based ablation (train/test/unseen objects): object curriculum 79.4/74.3/70.8; + GeoCurriculum 82.7/76.8/74.2; + specialist fine-tuning 84.0/77.9/74.8; + geometry clustering 87.9/84.3/83.1.
  - Clustering choice (vision, train/test): by geometry 85.4/79.6, by category labels 79.7/73.9, random 77.0/71.9. Cluster count: 10 → 80.3/74.9, 20 → 85.4/79.6, 50 → 77.2/71.2.
  - Without a curriculum: 30.5/23.4.
  - — [ar5iv 2304.00464](https://ar5iv.labs.arxiv.org/html/2304.00464)
- **SFL learnability.** p(1−p) peaks at p = 0.5 and is the Bernoulli variance. It reliably finds levels the agent "solves sometimes, but not always". — [arXiv 2408.15099](https://arxiv.org/html/2408.15099v3)
- **ALP-GMM** prioritizes by absolute learning progress, which tolerates unlearnable regions of parameter space. — [arXiv 1910.07224](https://arxiv.org/abs/1910.07224)

### Inferences
- **Path-difficulty curriculum, per episode and per world (cheapest win).** Give each world a level over path curvature, length, number of turns and disk-tool contact requirements.
  - Promote when the episode succeeds with tracking error below a threshold.
  - Demote when the disk covers less than half the path.
  - Loop worlds at the top level back to a random level, as Rudin et al. do.
  - Works with fixed tool assignment because a path is sampled per reset. It also gives a per-tool difficulty readout for free: the mean level reached by worlds with tool i.
- **Tool prioritization within a fixed bank (phase-level).** Every P = 100–250 iterations, compute per-tool success p_i from training rollouts (cheap, from episode logs by `env.sim.world_to_variant`). Set assignment weights w_i ∝ (p_i(1−p_i) + ε) (SFL), or use the MetaMorph-style failure rate (1 − p_i) with an EMA. Then rebuild and resume. Keep a floor ε so mastered tools are not forgotten; PLR's staleness term and Rudin's loop-back serve the same purpose.
- **Learnability over failure rate.** For tools that fail under every policy (some hooks or hammers at p ≈ 0), failure-rate weighting spends worlds on unlearnable tools, while learnability weighting would starve them. One option is to put those tools under an ADR-style schedule: start them with easy paths, or move them toward the training-range centre.
- **Geometry-clustered specialists (UniDexGrasp++ style).** Clustering the bank by PointNet-embedding K-means and training specialists for the weak clusters (hooks, hammers, long levers), then distilling, is the strongest reported recipe for very large object sets. It costs K extra PPO runs plus a distillation pipeline, so it is a later step and not a first experiment. The 10 vs 20 vs 50 cluster result shows K matters.
- **Avoid the cold start on a large bank.** UniDexGrasp++'s 23 % test score without a curriculum suggests it is safer to start a 256–1,024-tool run with a bank skewed toward easy, short-lever tools, or with easy paths, than with a uniform hard bank.

### Gaps
- I found no published curriculum specifically over tool difficulty for RL tool use.
- Whether per-tool loss reweighting inside PPO (as an alternative to rebuilding with new assignments) helps or hurts is not covered by any source I found.

---

## Q5. Practical constraints: compile cost, memory per mesh variant, refreshing the tool bank, and large asset banks with periodic resampling

### Takeaway
mjlab's own documentation puts variant compile cost at about 1–2 ms per variant (about 2 s for 1,000) and says per-step cost does not depend on the number of variants. Memory scales with the total mesh vertices and faces across variants. The limit of 16 (or 32–64) tools is therefore probably not set by compile time, and is worth re-measuring. Refreshing the bank needs a sim rebuild in mjlab, which equals a checkpoint-resume phase boundary. ManiSkill3 builds periodic object reloading into the environment (`reconfiguration_freq`) and recommends it for RL.

### Cited Findings
- **mjlab variant cost.** Construction runs 1 + k compiles for k variants, about 1–2 ms each on CPU: "100 variants cost a few hundred milliseconds and 1000 cost about two seconds." "Memory at scene-build time scales with the total mesh vertex / face count across all variants." "Per-step cost is unaffected by variant count." No hard maximum is documented. — [mjlab: Heterogeneous Worlds](https://mujocolab.github.io/mjlab/main/source/entity/per_world_mesh.html)
- **mjlab assignment.** `VariantEntityCfg.assignment` accepts `None` (uniform), a dict of weights, or a callable; the dict and `None` cases use a deterministic largest-remainder split. Assignment is fixed at `Simulation` init, and changing it requires rebuilding. Partition boundaries move with `num_envs` unless a callable is used. `env.sim.world_to_variant` exposes the mapping. — [mjlab: Heterogeneous Worlds](https://mujocolab.github.io/mjlab/main/source/entity/per_world_mesh.html)
- **ManiSkill3 (Tao et al., 2024, preprint, arXiv 2410.00425).** Supports heterogeneous simulation with different geometries and articulations per parallel environment. `reconfiguration_freq` = k reloads objects every k resets (the default 0 never does). The docs suggest about 10 for RL "when there are way more object variants than number of parallel environments", to diversify the data "while keeping simulation fast by reconfiguring infrequently." — [ManiSkill docs: Loading Actors and Articulations](https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/custom_tasks/loading_objects.html); [arXiv 2410.00425](https://arxiv.org/abs/2410.00425)
- **Isaac Lab.** Multi-asset spawning is fixed at scene creation, requires `replicate_physics=False`, and there is one forum report (unconfirmed) of a duplicate asset per environment. — [Isaac Lab docs](https://isaac-sim.github.io/IsaacLab/main/source/how-to/multi_asset_spawning.html); [NVIDIA forum](https://forums.developer.nvidia.com/t/multi-asset-spawning-duplicates-objects-per-env/350968)
- **Large-bank training is common practice:**
  - UniDexGrasp++: 3,165 objects, about 270,000 sampled tasks for clustering. — [ar5iv 2304.00464](https://ar5iv.labs.arxiv.org/html/2304.00464)
  - In-hand reorientation: more than 2,000 objects. — [arXiv 2111.03043](https://arxiv.org/abs/2111.03043)
  - GenBot-1K: 1,012 bodies, but one expert per body, which is about 5 days on 160 GPUs. — [arXiv 2505.05753](https://arxiv.org/html/2505.05753v2)

### Inferences
- **Worlds per tool at 16,384 worlds:** 16 tools → 1,024; 64 → 256; 256 → 64; 1,024 → 16; 2,048 → 8. Even 1,024 tools leaves 16 worlds per tool per rollout, about 384 transitions per tool per iteration at 24 steps per environment. That is enough for PPO, since the gradient pools all tools. Per-tool success statistics for prioritization become noisy below roughly 16 worlds per tool, so use EMAs across iterations.
- **Measure before assuming 32–64 is the ceiling.** If the generator's meshes are small (a few hundred vertices, a few convex pieces per tool), mjlab's documented cost suggests 256–1,024 variants fit easily. A quick check: build cost and GPU memory at 64, 256 and 1,024 variants. Any real bottleneck is more likely the external work (mesh generation, convex decomposition) or point-cloud precompute for PointNet than the MuJoCo compile.
- **Bank refresh in mjlab equals a phase boundary.** Save the RSL-RL checkpoint (policy, critic, optimizer, observation normalizer), regenerate or reselect tools, rebuild the env with the new `VariantEntityCfg`, and resume. With 1,000 iterations, a refresh every 250 iterations gives 4 banks, so 4 × 256 = 1,024 unique tools seen with a 256-tool memory footprint. Carry over about 50 % of the previous bank (SFL's ρ = 0.5 mix, and Rudin's loop-back logic) to limit forgetting.
- **Seeding and reproducibility.** Use a callable assignment keyed on tool ID so a world's tool does not shift when `num_envs` changes.

### Gaps
- No public measurement of mjlab or MuJoCo Warp GPU memory per mesh variant was found, only the qualitative scaling statement.
- I found no paper that reports the effect of periodic bank refresh (ManiSkill `reconfiguration_freq`) on generalization versus a fixed bank of the same total size. The ManiSkill recommendation is a practice note, not an ablation.

---

## Q6. Method-by-method recommendation: evidence, integration cost with PPO + mjlab, and one concrete experiment each

### Takeaway
In priority order:
1. Scale the number of tools: 16 → 64 → 256 → 1,024, which is cheap in mjlab.
2. Widen generator ranges (length, lever arm) with a staged, ADR-like schedule.
3. Add a per-world path-difficulty curriculum.
4. Add phase-level SFL prioritization or refresh over a larger generated pool.

Geometry-clustered specialists are a later, costlier step. PAIRED, POET, full ACCEL and LLM-based generators are not worth it here.

### Cited Findings
Evidence per method is cited in Q1–Q5:
- tool/object count scaling: [Ai et al. 2025](https://arxiv.org/html/2505.05753v2), [Lin et al. 2025](https://arxiv.org/abs/2410.18647), [Tobin et al. 2017](https://ar5iv.labs.arxiv.org/html/1710.06425), [Cobbe et al. 2019](https://proceedings.mlr.press/v97/cobbe19a.html)
- ADR: [OpenAI 2019](https://ar5iv.labs.arxiv.org/html/1910.07113)
- per-agent level curriculum: [Rudin et al. 2021](https://ar5iv.labs.arxiv.org/html/2109.11978)
- performance-balanced sampling: [MetaMorph 2022](https://ar5iv.labs.arxiv.org/html/2203.11931)
- SFL / PLR: [Rutherford et al. 2024](https://arxiv.org/html/2408.15099v3), [Jiang et al. 2020/21](https://ar5iv.labs.arxiv.org/html/2010.03934), [Jiang et al. 2021](https://arxiv.org/abs/2110.02439)
- geometry clustering and specialists: [UniDexGrasp++ 2023](https://ar5iv.labs.arxiv.org/html/2304.00464)
- mjlab constraints: [per-world mesh](https://mujocolab.github.io/mjlab/main/source/entity/per_world_mesh.html), [DR](https://mujocolab.github.io/mjlab/main/source/randomization.html)
- bank refresh practice: [ManiSkill](https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/custom_tasks/loading_objects.html)

### Inferences (synthesis table; the experiments are proposals, not reported results)

| Method | Evidence for unseen-object/morphology generalization | Integration cost (PPO + mjlab) | Concrete experiment here |
|---|---|---|---|
| **More training tools (uniform DR over generator)** | Strong and consistent: Ai et al. 2025 (reward roughly doubles from 5 %→100 % of bodies; saturates at about 100 per class for quadrupeds and hexapods), Lin et al. 2025 (power law in objects), Tobin et al. (not saturated) | Very low: change the number of `VariantEntityCfg` variants; compile about 1–2 ms per variant | **E1:** 16 / 64 / 256 / 1,024 tools, same ranges, 1,000 iterations, 3 seeds; eval on a fixed held-out set + unseen head families + the 30 cm set. Plot success against log(#tools) and fit a power law to the gap (1 − success) as in Lin et al. |
| **Wider generator ranges (DR)** | Coverage is necessary for the 30 cm and lever-arm cases (all scaling evidence is interpolation); OpenAI found wide fixed ranges slow learning | Low: generator config change | **E2a:** lengths 3.5–35 cm and a wider lever-arm range, fixed, 256 tools, compared with E1 at 256. |
| **ADR-style staged range expansion** | OpenAI 2019: entropy rises together with real-world success; avoids slow learning from wide fixed ranges | Medium: phase-level rebuild per expansion for mesh tools, or per-episode with a primitive skeleton | **E2b:** start at 3.5–25 cm and widen the upper length and lever bounds by Δ each phase (P = 200 iterations) when boundary-tool success ≥ t_H (for example 0.7); compare with E2a. |
| **Per-world path-difficulty curriculum (Rudin-style)** | Proven for massively parallel PPO (4,096 robots); near-zero cost | Low: per-world level buffer and path-sampler argument; no rebuild | **E3:** add levels over path curvature and length with promote/demote/loop-back rules, on top of the best of E1/E2. |
| **Primitive-skeleton tools with per-reset `geom_size` DR** | Indirect: Tobin et al. show primitive-composed random shapes can match realistic shapes at scale; mjlab supports per-reset primitive size/pose DR | Medium: a new tool entity built from capsules and boxes, plus GPU point-cloud sampling for PointNet; separate from the mesh variants | **E4:** a mix with 50 % of worlds on a primitive skeleton (new shape every episode) and 50 % on a 256-mesh bank, compared with a 256-mesh bank alone. |
| **Bank refresh (ManiSkill-style reconfiguration)** | Common practice (ManiSkill recommendation); no ablation found | Low–medium: checkpoint/resume loop around a bank rebuild | **E5:** 256 tools refreshed every 250 iterations with 50 % carry-over (about 640 unique tools) against a fixed 256 bank and a fixed 1,024 bank. |
| **SFL learnability prioritization (phase-level)** | Best recent UED evidence (NeurIPS 2024): beats DR, PLR and ACCEL on JaxNav and XLand-Minigrid; matches binary success | Medium: evaluation pass over the candidate pool each phase, then assignment weights and rebuild | **E6:** a pool of 2,048 generated tools. Each phase: run 16,384 worlds × a few episodes on the pool (8 worlds per tool), score p(1−p), and train on the top 256 + 256 fresh random tools. Compare with uniform 512 per phase. |
| **PLR (value-loss score, staleness)** | Procgen: test-return gains on 10 of 16 games at 200 levels; but scores track success (SFL) | Low to log; medium to act on (phase-level reweighting) | Log the per-tool L1 value loss as a diagnostic in E6 rather than run it as a separate arm. |
| **MetaMorph-style failure-rate balancing** | Used in a successful 100-morphology transformer policy; no isolated ablation in the fetched text | Low: per-tool EMA of success, then assignment weights at phase boundaries | Use as an alternative weighting in E6 (w ∝ 1 − p with a floor) against SFL weighting. |
| **Geometry-clustered specialists + distillation (GiGSL)** | Large gains on 3k objects (unseen-object 74.8 → 83.1 with geometry clustering); geometry clustering beats category labels | High: K specialist PPO runs + DAgger distillation pipeline | Later: K-means on PointNet embeddings, K ≈ 5–10, specialists for the hook/hammer/long-lever clusters, then distil. |
| **ACCEL (level editing)** | Regret-based; SFL shows its MaxMC score mostly picks solved levels | Full version is incompatible with fixed per-world meshes; a phase-level mutation variant is cheap | Optional: in E6, refill half of the fresh tools by mutating the generator parameters of the most learnable tools (one bend angle, length or head parameter). |
| **PAIRED** | Weaker than replay-based UED in follow-up work | High: an adversary RL policy that outputs tool designs + antagonist agent + rebuild in the loop | **Not worth it.** |
| **POET / population methods** | Not fetched | Very high: a population of agents | **Not worth it.** |
| **LLM task/asset generation (GenSim, RoboGen, Eurekaverse)** | Task-level diversity; not a geometry-distribution method | High, slow; a parametric generator already exists | **Not worth it** for this question. |

- **Minimal plan.** Run E1 first. It tests the cheapest and best-supported lever and calibrates how much headroom there is. Then run E2a/E2b for the 30 cm and lever-arm failures, then E3 (free). E5 and E6 only pay off if E1 shows a saturating curve.
- **Metrics.** Report held-out success separately for in-range tools, unseen head families and out-of-range length/lever tools, so that diversity effects (E1, E4) can be told apart from coverage effects (E2).

### Gaps
- None of the UED and curriculum methods has a published evaluation on a robot tool or object bank. The expected gains here are extrapolated from 2D/navigation and legged-locomotion results.
- Values for t_H, P, ε and Δ above are suggestions, not sourced values.
