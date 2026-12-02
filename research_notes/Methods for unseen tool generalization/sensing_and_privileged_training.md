# Sensing modalities and privileged-information training for unseen-tool pushing

Evidence tags used below: **[real]** = validated on a physical robot, **[sim]** = simulation only. **(fetched)** = the source was read in this session. **(not re-fetched)** = cited from the paper's abstract/known content, with the arXiv link given so the writer can check it. Project facts come from the repository (paths given) and are marked **[repo]**.

Project facts that shape every section **[repo]**:
- Actor and critic currently receive the same observation terms: `"critic": ObservationGroupCfg(terms=observations)` in `src/effector_geometry/pushing_task.py:939`; the RSL-RL obs-group mapping is `{"actor": ["actor"], "critic": ["critic"]}` (`tests/test_geometry_encoder.py:70`).
- No MuJoCo sensors (force, torque, touch, contact) are defined anywhere in `src/` (grep for `sensor|ContactSensor|cfrc|contact_force` finds only a comment in `fixed_variants.py:97`).
- Sim settings: `timestep=0.005`, `impratio=10`, `decimation=4` (`pushing_task.py:957-958`), so the policy runs at 50 Hz with 4 physics substeps per action.
- The disk is a 3 cm radius cylinder of mass 0.1 kg with sliding friction 0.6 (`src/effector_geometry/mjlab_scene.py:180-185`). Coulomb sliding friction is therefore about 0.6 x 0.1 kg x 9.81 m/s^2 = 0.59 N. This number recurs in the signal-to-noise arguments below.

## 1. Wrist force/torque (F/T) sensing for contact-rich manipulation and pushing

### Takeaway
F/T input has real-robot evidence of benefit in insertion/assembly, especially for tasks where contact state is ambiguous (Lee et al. 2019; FORGE 2025). No paper found combines 6-axis wrist F/T with RL for non-prehensile pushing of unseen objects or tools. Here the pushing force on a 0.1 kg disk is about 0.6 N. That is below the noise level used to model the Panda's F/T estimate (1 N plus a 0-5 N dead-zone in FORGE). So a realistic wrist wrench is likely a weak signal for this task. A simulated tool-disk contact wrench (ContactSensor) is cheaper and cleaner, but it is privileged.

### Cited Findings
- **Lee, Zhu, et al. 2019 (ICRA 2019), "Making Sense of Vision and Touch"** [sim + real] (fetched). Setup: Kuka LBR iiwa (7-DoF, torque-controlled), peg insertion with 5 peg shapes at about 2 mm clearance. The real robot has an OptoForce 6-axis F/T sensor between the last joint and the peg. The last 32 F/T readings (32x6) pass through 5 causal-conv layers (stride 2) to a 64-d feature. F/T runs at 1 kHz, the policy at 20 Hz and torque commands at 200 Hz. Self-supervised objectives: action-conditioned optical flow, next-step binary contact prediction (labels from F/T heuristics) and time-alignment of the streams. Results:
  - Sim, square peg: the full model reaches "nearly 80%" completion, and all baselines (no-vision, no-haptics, neither) are below 5%. The no-haptics baseline localized the hole and attempted insertion about half the time, but rarely completed it.
  - Real: a policy and representation trained on the triangular peg get "over 60%" success on the hexagonal and square pegs without retraining. Retraining only the policy on the frozen representation adds 19% (hexagonal) and 30% (square).
  - [ar5iv 1810.10191](https://ar5iv.labs.arxiv.org/html/1810.10191)
- **Noseworthy et al. 2025 (RA-L), FORGE** [sim-trained, real Franka Panda] (fetched).
  - Observations: noisy EE pose and velocity, an estimated EE contact force F̂ ∈ R^3, a noisy fixed-part pose, and the previous action. On the real robot the force comes from the Panda's joint-torque sensing projected to an EE-frame force. In simulation it is the external contact force on the EE.
  - Force noise is 1 N. Applied force gets a randomized per-axis dead-zone of 0-5 N to mimic joint friction.
  - Training uses asymmetric actor-critic with recurrent PPO.
  - Real-robot success with force vs. without: 8 mm peg 0.84 vs 0.82, medium gear 0.98 vs 0.93, M16 nut 0.69 vs 0.40. Success-prediction (early-termination) precision is 1.00/0.95/0.74 with force vs 0.59/0.60/0.33 without. No simulation-side force ablation is reported.
  - [arXiv 2408.04587](https://arxiv.org/html/2408.04587v2); venue: [NVIDIA SRL page](https://research.nvidia.com/labs/srl/publication/noseworthy-2025-forge)
- **Frontiers in Neurobotics 2023 pushing paper** [sim only] (search snippet only; authors not captured). It uses pusher-object contact force to design the *reward*, not the observation. A policy trained on one object "demonstrated good generalization" to unseen objects in simulation. [Frontiers 10.3389/fnbot.2023.1271607](https://www.frontiersin.org/articles/10.3389/fnbot.2023.1271607)
- A targeted search found no paper using 6-axis wrist F/T as an RL observation for non-prehensile pushing of unseen objects. The closest analogues are tactile pushing (Section 2) and point-cloud pushing (HACMan, CORN). [search summary of arXiv 2307.14272 / 2305.03942](https://arxiv.org/pdf/2307.14272)
- **MuJoCo F/T computation** (MuJoCo docs, not re-fetched):
  - The `force` and `torque` sensors return the interaction wrench between the sensor site's body and its parent, in the site frame. They include all forces in the system (contacts, gravity/inertia of the child subtree, perturbations), so they usually need the measured part to be a separate body welded to its parent. [XML reference: sensor/force](https://mujoco.readthedocs.io/en/stable/XMLreference.html#sensor-force)
  - These sensors are evaluated from `cfrc_int`, which `mj_rnePostConstraint` computes together with `cfrc_ext` (the external/contact wrench on each body). [mj_rnePostConstraint](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-rnepostconstraint)
  - `mj_contactForce` returns the 6-D force of a single contact in the contact frame. [mj_contactForce](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-contactforce)
- **mjlab** wraps MuJoCo's native sensors as `BuiltinSensor`. The "Site" category includes `force` and `torque` (and accelerometer, gyro, etc.). [mjlab sensors docs](https://mujocolab.github.io/mjlab/main/source/sensors/index.html) (fetched)
- **MuJoCo Warp caveats** (fetched, v3.10 docs):
  - MJWarp uses float32 instead of double, and "collision detection and solver results may be sensitive" to this.
  - GPU runs are not deterministic ("ordering or small numerical differences").
  - `njmax` strictly limits constraints per world, and overflow gives warnings.
  - Per-collider contact counts differ from MuJoCo C: PLANE<>MESH gives 4 contacts vs 3, and box-box uses GJK/EPA by default.
  - [MJWarp docs (3.10 source)](https://mujoco.readthedocs.io/en/3.10.0/_sources/mjwarp/index.rst.txt)
  - The v3.7 docs (via search snippet) list GEOMDIST, GEOMNORMAL and GEOMFROMTO as unsupported sensor types. Force and torque are not listed as unsupported. [MJWarp 3.7 docs](https://mujoco.readthedocs.io/en/3.7.0/mjwarp/)

### Inferences
- **Signal-to-noise is the main risk here.** Pushing a 0.1 kg disk with friction 0.6 needs about 0.6 N tangential force [repo]. That is below FORGE's 1 N noise and far inside its 0-5 N dead-zone for the Panda's torque-based estimate. A flange F/T reading would also contain the tool's own gravity and inertial wrench, which differ per procedurally generated tool (`descriptors.py` computes tool mass).
  - Without tool gravity/inertia compensation, the contact component is a small residual on a tool-dependent offset.
  - A real dedicated 6-axis sensor (as in Lee 2019) could resolve 0.6 N, but the Panda's built-in estimate likely could not.
  - Wrist F/T is therefore unlikely to help a sim-to-real version of this task unless the disk is made heavier or higher-friction.
- **What F/T could still carry in simulation.** For a single point contact, the wrench (F, τ) fixes the contact's line of action: r⊥ = F × τ / |F|^2 (standard rigid-body statics). For long-lever tools and hammers it therefore encodes the lever arm directly, which the LSTM currently has to infer from interaction history. This is the mechanism by which F/T could help the hardest tool groups.
- **Integration cost (mjlab, 16k worlds).**
  - Cheap path: one `ContactSensor` (primary = tool subtree, secondary = disk geom, `reduce="netforce"`, fields `force`, `torque`, `found`) gives the tool-disk contact wrench directly. There is no gravity confound and no welded-body requirement. Add `history_length=4` (= decimation) and feed the mean or max over substeps.
  - Wrist path: a `BuiltinSensor` force+torque at a site on the tool body. This needs the tool to be a child body welded to the flange, and it triggers the RNE post-constraint pass every substep. That pass is likely modest next to collision cost, but has not been measured here.
  - Either path is about 6-12 extra observation dims and a few hours of config work.
- **Simulator-contact risk.** Some tools already show >1 cm disk-position differences between MJWarp and native MuJoCo [repo context]. Contact forces are more sensitive than positions: solver forces for multi-point mesh contacts are not unique, and float32 adds noise. Expect spiky, tool-dependent wrench signals. Add Gaussian noise (about 1 N, matching FORGE), a per-episode bias, and substep averaging. Also log the wrench in the existing native-vs-Warp check to see whether the "unreliable" tools also have inconsistent wrenches.
- **Unlikely to fix near-misses.** The remaining failures are near-misses on a 2.5 cm tracking limit. The disk pose and velocity are already observed exactly, so F/T adds no information about tracking error itself. It can only help by identifying the lever arm and contact earlier in the episode.
- **Concrete experiment.** Add the tool-disk contact wrench (ContactSensor `netforce`, 6 dims, 1 N / 0.05 Nm noise, substep mean) to the actor and critic of the best `pointnet64_xyz` + LSTM policy. Arms: (a) baseline, (b) +wrench, (c) +wrench with noise x3, (d) +wrist `BuiltinSensor` wrench including tool gravity. Use seeds 1-10 on all 32 tools and report per-category success (long/long-lever, hooks, hammers) and the near-miss rate.
  - Probe: zero the wrench at test time. If success barely drops, the signal is unused and the arm can be dropped.

### Gaps
- No paper found on wrist F/T as an RL observation for non-prehensile pushing of unseen objects or tools, so the benefit here is unestablished.
- I could not confirm from MJWarp docs whether `cfrc_ext`/`cfrc_int` and `mj_contactForce`-equivalents are exposed in `mujoco_warp` Data. The API page fetch was truncated. mjlab exposing `force`/`torque` BuiltinSensors implies MJWarp computes them, but this is inference.
- No quantitative report found of MuJoCo/MJWarp contact-force noise or variance compared with real F/T sensors.

## 2. Contact and tactile features (binary contact, contact location on the tool, contact normal) as inputs or auxiliary targets

### Takeaway
Contact-level features have the strongest evidence for generalization across object shapes. Examples are contact pose in tactile pushing, binary touch in in-hand rotation, and contact-based point-cloud pretraining (CORN) for nonprehensile manipulation of unseen objects. Several of these were shown on real robots. In this project the tool is rigidly mounted on the flange, so there is no realistic tactile sensor at the tool-disk interface. Contact location and normal are therefore privileged quantities in simulation. They are best used as critic inputs, auxiliary targets or teacher inputs. Binary contact is the one feature an actor could realistically get on a real robot.

### Cited Findings
- **mjlab ContactSensor** (fetched):
  - Configuration: `primary` (what is measured) and `secondary` (what it may touch), matched by `"geom"`, `"body"` or `"subtree"` with a regex pattern.
  - Reduce modes: `none` (fast, non-deterministic), `mindist` (deepest), `maxforce` (strongest), and `netforce` ("Sum all contacts into a single net wrench at the force-weighted centroid").
  - `num_slots` is "a ceiling ... not a guarantee". Fields are `found`, `force`, `torque`, `dist`, `pos`, `normal`, `tangent`, and only requested fields are allocated.
  - `history_length` should equal decimation so brief contacts within a policy step are caught. The sensor "builds on MuJoCo's native contact sensor".
  - mjlab also has a `TactileSensor` that "places taxels on a collision geom and reports contact depth and slip as images".
  - [mjlab sensors](https://mujocolab.github.io/mjlab/main/source/sensors/index.html)
  - The v1.1.1 API page gives `torque` as [B, N, 3] in the contact frame (global if `reduce="netforce"` or `global_frame=True`). One older API page has a docstring mix-up. [mjlab sensor API v1.1.1](https://mujocolab.github.io/mjlab/v1.1.1/source/api/sensor.html)
- **MJWarp contact sensors** (fetched): they "report the correct information for contacts affecting the physics". One contact is reported per unique geom pair contributing to a collision sensor, even when that pair is not in collision. `Option.contact_sensor_max_match` caps matched contacts per sensor, and excess contacts "will be ignored" with a warning. [MJWarp docs](https://mujoco.readthedocs.io/en/3.10.0/_sources/mjwarp/index.rst.txt)
- **Yang, Lin, Church, Lloyd, Zhang, Barton, Lepora 2023, tactile pushing** [sim-trained, real zero-shot] (fetched; arXiv preprint, venue not confirmed on the fetched page).
  - Setup: Tactile Gym / PyBullet. Observations are either the tactile image or the "object contact pose relative to pusher" plus object-to-goal pose. Training uses a single object with no domain randomisation. Sim-to-real uses a real-to-sim GAN for images or a PoseNet for contact pose (±0.05 mm, ±0.6°).
  - SAC needs 3.2M samples (image) vs 2.8M (pose) to get within 10% of best reward. Model-based PETS with pose needs 25k samples.
  - Generalization: 10 unseen objects in sim (e.g. 0.94-0.99 success on a Rubik's cube). On the real robot, all four irregular unseen objects were completed by the pose-based agents.
  - The image agent failed at a −20° initial contact offset where the pose agents succeeded. There is no ablation that removes contact features entirely.
  - [ar5iv 2307.14272](https://ar5iv.labs.arxiv.org/html/2307.14272)
- **Cho, Han, Cho, Kim 2024 (ICLR 2024), CORN** [sim-trained, real zero-shot] (abstract-level via search). It is a contact-based object representation and pretraining pipeline built on the idea that "recognizing where the robot's hand contacts the object" is central to nonprehensile manipulation. A patch-based transformer point-cloud encoder lets training run across "thousands of parallel environments". Learning is faster and more data-efficient than from scratch or with other shape-representation baselines, and the policy transfers zero-shot to novel real objects. [arXiv 2403.10760](https://arxiv.org/pdf/2403.10760); [ICLR page](https://iclr.cc/virtual/2024/poster/18901)
- **Zhou et al. 2023 (CoRL 2023), HACMan** [sim + real]. RL for 6-D non-prehensile manipulation with point-cloud observations on unseen objects. Its action selects a contact location on the object point cloud plus motion parameters (not re-fetched beyond the search snippet). [arXiv 2305.03942](https://arxiv.org/abs/2305.03942)
- **Dong, Jha, Romeres, Kim, Nikovski, Rodriguez 2021 (ICRA 2021), "Tactile-RL for Insertion: Generalization to Objects of Unknown Geometry"** [real]. RL with GelSight tactile feedback at the fingers generalizes insertion to unseen object geometries (not re-fetched). [arXiv 2104.01167](https://arxiv.org/abs/2104.01167)
- **Yin et al. 2023 (RSS 2023), "Rotating without Seeing"** [sim-to-real]. Binary touch signals over the hand suffice for in-hand rotation without vision (not re-fetched). [arXiv 2303.10880](https://arxiv.org/abs/2303.10880)
- **Qi et al. 2023 (CoRL 2023), RotateIt** [sim-to-real]. A teacher with privileged shape and physical properties is distilled into a visuotactile student for in-hand rotation (not re-fetched). [arXiv 2309.09979](https://arxiv.org/abs/2309.09979)
- **Akinola et al., TacSL** (T-RO 2025; arXiv 2024). GPU visuotactile sensor simulation and learning library for Isaac (not re-fetched). [arXiv 2408.06506](https://arxiv.org/abs/2408.06506)

### Inferences
- **Tactile skins are unlikely to help here.** All the tactile successes above sense contact at a gripper-object or finger-object interface. The procedurally generated tool is bolted to the flange, and the relevant contact is tool-disk. A taxel array on every generated tool (mjlab `TactileSensor` on the tool geom) is simulable but has no real-robot counterpart. Treat it as an upper-bound oracle, not a deployable modality.
- **Most promising contact features:**
  - `found` (binary). It can be estimated on a real robot from disk motion or an F/T threshold.
  - Contact `pos` transformed into the flange frame, i.e. where on the tool the disk is touching.
  - Contact `normal` in the flange or world frame.
  - Contact pos in the flange frame gives the lever arm directly. That is the information the LSTM currently reconstructs from history: clearing memory drops success to about 15%.
- **Integration cost.** Use one ContactSensor with primary `subtree` = tool body and secondary `geom` = `disk_geom`. Set `reduce="maxforce"` or `"netforce"`, `num_slots=1`, and fields `found`, `pos`, `normal`, `dist`. Transform `pos` into the flange frame on GPU (one batched quaternion rotate). That is about 8 dims and trivial compute. Set `contact_sensor_max_match` high enough for multi-part mesh tools, or matched contacts are silently dropped (the docs warn on overflow).
- **Risk: simulator-specific contact geometry.** The tools with >1 cm Warp-vs-native discrepancies will likely also have jittery contact `pos`/`normal`. MJWarp generates different contact counts than MuJoCo C for mesh colliders, so a policy could learn MJWarp-specific contact patterns. Mitigations: position noise (about 5 mm), random dropout of the contact block, and using it only in the critic or as an auxiliary target.
- **Concrete experiment.** Three arms on the best policy:
  - (a) actor+critic get [found, contact pos in flange frame, normal] with 5 mm noise and 10% per-step dropout;
  - (b) critic only;
  - (c) neither (baseline).
  - If (a) beats (c) strongly on long-lever tools and hooks but (b) does not, the information is useful but must reach the actor. That argues for distillation or auxiliary losses (Sections 4-5), not deployment of the raw feature.

### Gaps
- No paper found on contact-location features for *tool* use, where contact is between a held tool and an object, in RL with unseen tools. The evidence is all object-in-hand or object-on-pusher.
- CORN's exact pretraining target (per-patch contact prediction given the gripper pose) and its numbers could not be verified: the PDF exceeded fetch limits.
- No source quantifies how stable MJWarp contact positions and normals are for mesh-mesh or mesh-cylinder contacts compared with MuJoCo C.

## 3. Asymmetric actor-critic and privileged critics in PPO

### Takeaway
Giving the critic privileged state is a standard, nearly free addition with real-robot precedent: Pinto 2018, OpenAI in-hand 2018, FORGE 2025. Theory says a state-only critic is biased under partial observability, but a critic conditioned on history plus privileged state is unbiased (Baisero & Amato 2022). The project's recurrent critic satisfies this if privileged terms are simply appended to the critic group. Expected gains here are modest, because the actor already sees most of the Markov state. Benefits should concentrate on value accuracy for hard tools and on information the actor cannot see, such as future path beyond 8 lookahead points and contact geometry.

### Cited Findings
- **Pinto, Andrychowicz, Welinder, Zaremba, Abbeel 2018 (RSS 2018), "Asymmetric Actor Critic for Image-Based Robot Learning"** [sim-trained, real Fetch]. The critic gets full simulator state while the actor gets RGBD images. Combined with domain randomization, policies transfer to a real robot without real-world training data (not re-fetched). [arXiv 1710.06542](https://arxiv.org/abs/1710.06542)
- **OpenAI et al. 2018 (IJRR 2020), "Learning Dexterous In-Hand Manipulation"** [real Shadow hand]. An LSTM policy and an LSTM value network are trained with PPO. The value network receives privileged information that is unavailable on the real system (asymmetric actor-critic) (not re-fetched). [arXiv 1808.00177](https://arxiv.org/abs/1808.00177)
- **Baisero & Amato 2022 (AAMAS 2022)** [sim benchmarks] (fetched abstract-level). For most environments the state value function V(s) used by state-based critics is "either ill-defined, or ... well-defined but causes learning bias". They propose an unbiased asymmetric actor-critic that uses state information while keeping the policy gradient theorem valid. It "converges to better policies and/or faster than symmetric and biased asymmetric baselines". The analysis uses A2C and is stated to extend to other critic-based methods. The unbiased variant conditions the critic on history *and* state. [arXiv 2105.11674](https://arxiv.org/abs/2105.11674)
- **Ebi, Lambrechts, Ernst, Böhm 2025, "Informed Asymmetric Actor-Critic"** (preprint) [sim]. The critic is conditioned on any state-dependent privileged signal, not necessarily the full state. Informative signals "can match or beat full-state baselines while using less state information". Choosing the signal is framed as the central open problem. [arXiv 2509.26000](https://arxiv.org/abs/2509.26000)
- **Cai et al. 2024, "Provable Partially Observable RL with Privileged Information"** (venue not confirmed here) [theory]. Vanilla asymmetric actor-critic has an inefficiency, and a belief-weighted variant attains polynomial sample complexity. [NSF PAR copy](https://par.nsf.gov//servlets/purl/10572202)
- **Hu, Springer, Rybkin, Jayaraman 2024 (ICLR 2024 spotlight), Scaffolder** [sim]. Privileged training-time sensors are used in critics, world models, reward estimators and other training-only components. Scaffolder outperforms prior baselines on a 10-task S3 suite and "frequently performs comparably" to policies with test-time privileged sensors. A secondary summary states it closes 79% of the gap; this figure was not verified in the primary text. [arXiv 2405.14853](https://www.arxiv.org/pdf/2405.14853); [ICLR page](https://iclr.cc/virtual/2024/poster/19090)
- **FORGE** uses "asymmetric actor-critic" with recurrent PPO on a real Panda but does not specify the critic inputs. [arXiv 2408.04587](https://arxiv.org/html/2408.04587v2) (fetched)
- **legged_gym** exposes `num_privileged_obs` as "critic obs for asymmetric training" (not re-fetched). [legged_gym config](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)
- In RSL-RL with mjlab, the actor and critic read separate observation groups. This project already has a separate `critic` group that currently copies the actor terms [repo: `pushing_task.py:939`, `tests/test_geometry_encoder.py:70`].

### Inferences
- **Bias is handled by the current architecture.** RSL-RL's recurrent critic integrates history. Appending privileged terms to the `critic` group gives V(h, s_priv), the unbiased form in Baisero & Amato. Do not replace the recurrent critic with a feedforward critic on privileged state only.
- **Privileged critic signals, ranked by expected informativeness about return** (following Ebi et al.'s framing):
  1. **Longer future path.** For example 32-64 lookahead points, or the remaining curvature and length. Tracking error, and so near-misses at 2.5 cm, depends on upcoming path shape that the actor sees only 8 values of. This is the most direct lever on the near-miss failure mode.
  2. **Tool-disk contact state.** `found`, contact pos in the flange and disk frames, normal, and signed distance (`dist` with `mindist` reduce), all from one ContactSensor.
  3. **Analytic tool descriptors.** Tip or pushing-surface position, lever-arm length, mass and inertia. The repo already computes descriptors (`src/effector_geometry/descriptors.py`).
  4. **Noiseless copies of any noisy actor terms**, if actor noise is added later.
  5. **A denser critic-only point cloud** (e.g. 256 points). This is cheaper than it looks because the critic is not deployed, but it adds compute at 16k worlds.
- Avoid tool identity or per-tool difficulty flags in the critic. They encourage memorization of the training-tool set, which hurts the unseen-tool objective.
- **Where it is unlikely to help much.** The actor already receives joint, mount, disk and goal states, disk velocity, the previous action and a shape embedding, which is close to full observability apart from contact details and the far path. The actor-critic information gap is therefore small. Pinto/OpenAI-scale gains came when the actor saw images or noisy proxies. Expect faster learning and better value fits (higher explained variance) on hard tools, not a large jump in unseen-tool success.
- **Cost.** Configuration only: add terms to the critic group. Each term is a GPU tensor already available or computed from one ContactSensor. There is no deployment risk, since the critic is discarded at test time.
- **Concrete experiment.** Same PPO settings as the follow-up study, seeds 1-10, all 32 tools.
  - Arms: (a) symmetric (current); (b) critic + 32-point lookahead; (c) critic + contact block + tool descriptors; (d) critic + all of (b) and (c).
  - Metrics: iterations to reach the baseline's final training success, value explained variance, held-out per-category success, and near-miss count (tracking error between 2.5 and 3.5 cm at failure).

### Gaps
- No manipulation paper found that ablates privileged critic vs symmetric critic specifically in PPO with a recurrent policy and already near-full observations. The size of the benefit in this regime is unknown.
- The 79% gap-closure figure for Scaffolder comes from a secondary summary and was not verified in the paper text.

## 4. Privileged teacher → student distillation alternatives to RMA

### Takeaway
DAgger-style action distillation from a privileged teacher into a history-based student has strong real-robot results: ANYmal (Lee 2020), Visual Dexterity (Chen 2023), and driving in simulation (Learning by Cheating). It differs from RMA in supervising actions on the student's own state distribution instead of regressing a latent. Concurrent and one-stage schemes such as CTS, where the student also gets PPO gradients, report smaller teacher-student gaps than two-stage methods. The main documented failure is the "imitation gap": the teacher relies on information the student cannot infer. For this project, distillation is worth doing only if a privileged teacher clearly beats the current LSTM+PointNet policy on the hard unseen tools. Check that first, because the student cannot exceed the teacher.

### Cited Findings
- **Lee, Hwangbo, Wellhausen, Koltun, Hutter 2020 (Science Robotics), "Learning Quadrupedal Locomotion over Challenging Terrain"** [sim-trained, real ANYmal]. A teacher with privileged terrain and contact information is distilled into a proprioceptive-history student (temporal convolutional network) by imitation on student rollouts. The student transfers zero-shot to diverse natural terrain (not re-fetched). [arXiv 2010.11251](https://arxiv.org/abs/2010.11251)
- **Chen, Zhou, Koltun, Krähenbühl 2019 (CoRL 2019), "Learning by Cheating"** [sim, CARLA]. A privileged agent with ground-truth layout supervises a vision-based student on-policy (not re-fetched). [arXiv 1912.12294](https://arxiv.org/abs/1912.12294)
- **Chen, Xu, Agrawal 2021 (CoRL 2021), "A System for General In-Hand Object Re-Orientation"** [sim]. A full-state teacher trained with RL is distilled into a point-cloud student with DAgger for reorienting many unseen object shapes (not re-fetched). [arXiv 2111.03043](https://arxiv.org/abs/2111.03043)
- **Chen et al. 2023 (Science Robotics), "Visual Dexterity"** [real]. Teacher-student training for in-hand reorientation of novel, complex shapes from depth input (not re-fetched). [arXiv 2211.11744](https://arxiv.org/abs/2211.11744)
- **Kumar, Fu, Pathak, Malik 2021 (RSS 2021), RMA**, and **Qi et al. 2022 (CoRL 2022), "In-Hand Object Rotation via Rapid Motor Adaptation"** [real]. An adaptation module regresses the teacher's privileged-extrinsics latent from proprioceptive history. This is the approach the project already uses (commit 2d63656, "RMA from the pointnet64_xyz teacher") (not re-fetched). [arXiv 2107.04034](https://arxiv.org/abs/2107.04034); [arXiv 2210.04887](https://arxiv.org/abs/2210.04887)
- **Wang, Luo, Zhang, Chen 2024, CTS: Concurrent Teacher-Student RL** [sim + real quadruped and point-foot biped] (fetched abstract-level; venue not confirmed here). Teacher and student are trained concurrently with a modified PPO that uses samples from both. The student is guided by RL objectives "instead of merely imitating the teacher". It reports up to 20% lower velocity-tracking error than two-stage teacher-student in simulation. [arXiv 2405.10830](https://arxiv.org/abs/2405.10830)
- **Follow-up (RA-L 2025, Georgia Tech).** It describes CTS as sharing the policy and differing only in the observation encoder. It proposes sample mixing to alleviate "the imitation gap between the teacher and student", which it says traditional privileged learning cannot address. [RAL_L2T_2025.pdf](https://lab-idar.gatech.edu/wp-content/uploads/2025/03/RAL_L2T_2025.pdf)
- **Weihs et al. 2021 (NeurIPS 2021), "Bridging the Imitation Gap by Adaptive Insubordination"** [sim]. Imitating a teacher with privileged information can yield poor students when the student cannot infer that information. ADVISOR adaptively mixes imitation and RL losses (not re-fetched). [arXiv 2007.12173](https://arxiv.org/abs/2007.12173)
- **Scaffolder** (ICLR 2024) shows privileged information can also be exploited without distilling a teacher policy, through training-only critics and world models. [arXiv 2405.14853](https://www.arxiv.org/pdf/2405.14853)

### Inferences
- **RMA vs DAgger here.** RMA regresses a latent of privileged parameters, which works when the privileged information is a compact physical parameter vector. The privileged information that matters here (contact location, lever arm, effective tool geometry at the contact) is state-dependent and changes within an episode. Action-level DAgger on student rollouts, as in Lee 2020 and Chen 2021, avoids the need for a well-shaped latent and corrects covariate shift.
- **Imitation-gap risk is specific.** A teacher given the far future path, or exact solver contact impulses, will exploit information the student can never infer, producing an "impossibly good" teacher. Give the teacher only quantities that are in principle inferable from history plus shape: contact point, lever arm, tool tip, disk friction if randomized. Keep the far-future path in the critic only.
- **The precondition matters most.** The current student-style policy (LSTM + PointNet) is trained directly with PPO and already uses history heavily. Distillation helps only if (i) a privileged teacher reaches clearly higher success on the hard unseen tools, and (ii) PPO alone struggles to discover that behaviour from the student observations. If the privileged teacher is not better on held-out long-lever tools and hooks, skip distillation.
- **Cost.** Training the teacher is the same cost as a PPO run with extra actor terms. DAgger needs a student-rollout loop with teacher action labels (MSE on action means) and a recurrent student. RSL-RL has included a `Distillation` algorithm with student-teacher (incl. recurrent) modules in recent 2.x/3.x releases; availability and API in RSL-RL 5 was not verified. A CTS-style variant (shared PPO, separate encoders, mixed teacher/student rollouts) needs a custom runner.
- **Concrete experiment.**
  - Step 1: train a teacher = current best + actor access to [contact block, lever arm, tool tip, true disk friction if randomized], seeds 1-3. Compare held-out success per category with the current best.
  - Step 2: only if the teacher wins by a clear margin, train (a) a DAgger student with the current observation set and LSTM, (b) a DAgger + PPO loss (ADVISOR/CTS-style mixing), and (c) the existing RMA student.
  - Report the teacher-student gap per tool category and on the "unreliable-contact" tools separately.

### Gaps
- I did not retrieve quantitative teacher vs student success numbers for Lee 2020, Chen 2021/2023 or HORA in this session, so the typical size of the student gap in manipulation is not quantified here.
- RSL-RL 5's distillation API was not checked.
- No source found on teacher-student distillation for tool use with procedurally generated tools.

## 5. Auxiliary prediction tasks with privileged labels to shape the recurrent state

### Takeaway
Auxiliary prediction losses are well established for shaping recurrent RL state: UNREAL and Mirowski et al. in simulation, concurrent state estimators for real legged robots, and contact prediction in Lee 2019 and CORN pretraining. They target exactly this project's bottleneck, a policy whose success depends on what its LSTM has inferred about the tool-disk interaction. Prefer geometric labels (contact point in the flange frame, lever arm, near-future disk motion) over solver-dependent labels (contact force), because some tools have unreliable contacts in MJWarp.

### Cited Findings
- **Jaderberg et al. 2017 (ICLR 2017), UNREAL** [sim]. Auxiliary control and reward-prediction tasks added to A3C give "a mean speedup in learning of 10x" on Labyrinth and higher Atari scores (not re-fetched). [arXiv 1611.05397](https://arxiv.org/abs/1611.05397)
- **Mirowski et al. 2017 (ICLR 2017), "Learning to Navigate in Complex Environments"** [sim]. Auxiliary depth prediction and loop-closure classification on an LSTM agent improve data efficiency and performance (not re-fetched). [arXiv 1611.03673](https://arxiv.org/abs/1611.03673)
- **Ji, Mun, Kim, Hwangbo 2022 (RA-L 2022), "Concurrent Training of a Control Policy and a State Estimator"** [real]. A state-estimator network is trained concurrently with the policy, supervised with privileged simulator states (e.g. body velocity, contact-related quantities). Its estimates feed the policy, which transfers to a real quadruped (not re-fetched). [arXiv 2202.05481](https://arxiv.org/abs/2202.05481)
- **Lee et al. 2019** uses next-step binary contact prediction (labels from F/T heuristics) as one self-supervised objective for the multimodal representation that enabled cross-peg generalization on a real robot. [ar5iv 1810.10191](https://ar5iv.labs.arxiv.org/html/1810.10191) (fetched)
- **CORN (ICLR 2024)** pretrains the point-cloud encoder on contact (where the hand touches the object). This improves data efficiency and zero-shot unseen-object transfer for nonprehensile manipulation. [arXiv 2403.10760](https://arxiv.org/pdf/2403.10760)
- **Ebi et al. 2025 (preprint)** and **Scaffolder (ICLR 2024)** both argue that privileged signals help most when used in training-only components and chosen for informativeness. [arXiv 2509.26000](https://arxiv.org/abs/2509.26000); [arXiv 2405.14853](https://www.arxiv.org/pdf/2405.14853)
- **FORGE** trains its policy to also predict episode success. This is used for early termination and threshold tuning, and its precision is much higher with force input (1.00/0.95/0.74 vs 0.59/0.60/0.33). [arXiv 2408.04587](https://arxiv.org/html/2408.04587v2) (fetched)

### Inferences
- **Why auxiliary losses suit this project.** The memory-clearing probe (success falls to about 15%) shows the LSTM state carries the critical tool-interaction information. Today it learns that only through the PPO signal. An auxiliary head on the LSTM output that predicts contact point and lever arm makes that state explicit and is deployable: labels are needed only during training. It also matches the CORN finding that contact-centric representations help unseen-shape generalization.
- **Candidate targets, in order of robustness to simulator-contact artifacts:**
  1. Disk displacement over the next k = 3-5 policy steps. This is self-supervised and needs no privileged label, so it is also available from real data.
  2. Geometric contact point on the tool in the flange frame: the closest tool point to the disk, from geometry or ContactSensor `pos`.
  3. Lever arm, i.e. the distance from the flange axis to the contact point.
  4. Binary contact next step (as in Lee 2019).
  5. Contact force, the least robust.
  6. Tool tip position: static per tool and likely already decodable from the PointNet embedding, so it adds little.
- **Cost.** RSL-RL PPO has no generic auxiliary-loss hook, but the project already has custom actor/critic model classes (`PointNetModel`, `src/effector_geometry/policies.py`). Add an auxiliary head, put the labels in a separate observation group that neither network consumes, and add a weighted MSE/BCE term in a small PPO subclass. Compute overhead is negligible. Tune the loss weight (0.1-1.0) so auxiliary gradients do not swamp the policy loss through the shared LSTM.
- **Risks.**
  - Labels taken from MJWarp contacts on the unreliable tools are noisy. Mask those tools, or use geometric closest-point labels.
  - The auxiliary task may be learned without improving control. Check this with the existing probes (memory clearing, shape-input zeroing) and with linear probes of the LSTM state.
- **Unlikely to help** if failures are dominated by control precision on the 2.5 cm limit rather than tool understanding. The per-category near-miss breakdown should decide this. If near-misses are spread evenly across tool categories, auxiliary tool/contact prediction will not move them. A longer critic path lookahead, or reward/termination shaping, is more relevant in that case.
- **Concrete experiment.** Add an auxiliary head on the actor LSTM predicting [contact flag, contact point in the flange frame (3), disk displacement at +3 steps (2)]. Sweep the weight over {0.1, 0.3, 1.0} with seeds 1-10.
  - Compare against the baseline and against the privileged critic from Section 3. The two are complementary and can be combined.
  - Metrics: held-out per-category success, linear-probe R^2 of contact point from the LSTM state, and the drop in success when memory is cleared mid-episode. If the auxiliary task makes the policy depend on a better-structured memory, the drop may change.

### Gaps
- No paper found that applies auxiliary contact-point or lever-arm prediction to tool-use RL with unseen tools. The evidence comes from locomotion, navigation, insertion and nonprehensile manipulation of objects.
- Quantitative effect sizes for auxiliary losses in PPO with LSTM for manipulation were not found in this session.
