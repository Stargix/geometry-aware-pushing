# Tool use with unseen tools, morphology-agnostic control, and learned pushing: prior work and what transfers

Scope note: these notes cover only the robot-learning literature on (a) tool use with varied or unseen tools, (b) morphology- or embodiment-agnostic policies, and (c) learned non-prehensile and planar pushing. The project context, used here only to judge relevance: a Franka Panda in MuJoCo Warp via mjlab, trained with PPO (RSL-RL 5) in 16,384 parallel worlds, pushes a disk along straight and curved paths. Each procedurally generated rigid tool is fixed to the flange. The best policy (LSTM plus a PointNet embedding of 64 tool points) reaches 72 % on held-out tools and 56 % on unseen families (hammer, hook, fork), after training on 16 tools. Long or long-lever tools fail for every policy.

Two corrections to the brief, from verification:
- **"Learning to use tools via cooperative and interactive..." is not a robotics paper.** It is an LLM-agent paper (ConAgents, Shi et al., arXiv 2403.03031, 2024) and is irrelevant here — [arXiv](https://arxiv.org/abs/2403.03031v1).
- **ToolFlowNet is by Seita et al., not Lin et al.** Its authors are Seita, Wang, Shetty, Li, Erickson and Held — [PMLR](https://proceedings.mlr.press/v205/seita23a.html). The "Lin et al." tool papers are DiffSkill (ICLR 2022) and ToolGen (Qi, Shetty, Lin, Held).

Citations whose venue I could not confirm in this session are marked "(venue unverified)". Preprints are marked "(preprint)".

---

## Q1. Learned tool use with unseen tools: methods and reported generalization

### Takeaway
Most "unseen tool" work comes in two kinds.
- **Grasp-then-execute with short primitives:** the policy chooses a grasp on the tool and then runs a short, often open-loop primitive (TOG-Net, KETO, GIFT, Mosbach & Behnke).
- **Imitation or deformable-object pipelines:** ToolFlowNet, ToolGen, DiffSkill, RoboCook and Tool-as-Interface.

The closest match in setup is ATLA (Ren et al., CoRL 2022). It also uses a simulated Franka Panda with 27 training and 9 test tools, including a pushing task. Like this project, it gives the policy a description of the tool (language rather than geometry), but it adapts to a new tool through test-time gradient updates (meta-RL), not through in-context interaction history.

Prior work trains on far more tools than 16: 600 for KETO, 18,000 for TOG-Net.

### Cited Findings

**Grasp plus affordance methods (shape given as input)**
- **TOG-Net** (Fang, Zhu, Garg, Kurenkov, Mehta, Fei-Fei, Savarese; RSS 2018, journal version in IJRR) learns a task-oriented grasp and the manipulation policy jointly, from simulated self-supervision — [RSS page](https://rpl.cs.utexas.edu/publications/2018/06/26/fang-rss18-learning/), [IJRR page](https://rpl.cs.utexas.edu/publications/2019/08/29/fang-ijrr19-learning/).
  - **Training tools:** 18,000 procedurally generated objects (9,000 PG-Primitive and 9,000 PG-Complex). Each is two convex parts joined in a T, L or X shape. Testing used 3,000 instances of each type plus 55 realistic objects — [ar5iv](https://ar5iv.labs.arxiv.org/html/1806.09266).
  - **Inputs and actions:** a depth image as input; a 4-DoF grasp perpendicular to the table; fixed motion primitives (a 40 cm straight sweep, and a 90° rotation of the last joint for hammering) — [ar5iv](https://ar5iv.labs.arxiv.org/html/1806.09266).
  - **Real-world results:** 9 unseen objects, 270 trials. Sweeping succeeds 71.1 % with TOG-Net vs 24.4 % (antipodal grasp + trained policy) and 23.6 % (task-agnostic grasp + trained policy). Hammering succeeds 80.0 % vs 33.3 % and 44.4 % — [ar5iv](https://ar5iv.labs.arxiv.org/html/1806.09266).
  - **Stated limitations:** open-loop motion primitives; grasps restricted to perpendicular; weaker on complex and realistic meshes — [ar5iv](https://ar5iv.labs.arxiv.org/html/1806.09266).
- **KETO** (Qin, Fang, Zhu, Fei-Fei, Savarese; ICRA 2020) predicts task-specific keypoints (grasp, function, effect) from the tool's point cloud. The keypoints are learned from self-supervised interaction — [RPL page](https://rpl.cs.utexas.edu/publications/2020/05/31/qin-icra20-keto/), [arXiv 1910.11977](https://arxiv.org/abs/1910.11977v2).
  - **Tools:** 600 training and 600 test tools, procedurally generated from convex parts and split evenly between hammers and non-hammers — [ar5iv](https://ar5iv.labs.arxiv.org/html/1910.11977).
  - **Tasks and setup:** hammering, pushing and reaching, on a Sawyer with a top-down grasp and planar tool motion — [ar5iv](https://ar5iv.labs.arxiv.org/html/1910.11977).
  - **Results:** KETO "consistently outperforms" three baselines: an end-to-end network (TOG-Net adapted to point clouds), nearest-neighbour template keypoints, and heuristic keypoints. The numbers are only in a figure — [ar5iv](https://ar5iv.labs.arxiv.org/html/1910.11977).
  - **Limitations:** evaluated mostly in simulation, with single-step motions rather than multi-step trajectories — [ar5iv](https://ar5iv.labs.arxiv.org/html/1910.11977).
- **GIFT** (Turpin, Wang, Tsogkas, Dickinson, Garg; RSS 2021) has two phases — [arXiv](https://arxiv.org/abs/2106.14973), [RSS](https://roboticsconference.org/2021/program/papers/060/index.html).
  - First it discovers affordances through goal-directed interaction with procedurally generated tools. Each affordance is a tuple (task ID, grasp keypoint, interaction keypoint).
  - Then it trains a model to predict those affordances on new tools.
  - Tasks are hooking, reaching and hammering. GIFT beats the baselines on all tasks and matches a human oracle on two of the three tasks with novel tools.
- **Mosbach & Behnke** (IEEE CASE 2023, best conference paper) — [arXiv 2307.16499](https://arxiv.org/abs/2307.16499v2), [project](https://maltemosbach.github.io/generalizable_tool_use).
  - Method: a single canonical grasp demonstration is transferred to new tool instances by non-rigid point-set registration (coherent point drift). The registered grasp then guides RL through pre-grasp starts and a shaped reward.
  - Result: on three simulated tool-use tasks, the policies generalize to unseen tools.

**Language or meta-learning (shape described, then adaptation)**
- **ATLA** (Ren, Govil, Yang, Narasimhan, Majumdar; CoRL 2022, PMLR 205) — [PMLR](https://proceedings.mlr.press/v205/ren23a.html), [arXiv 2206.13074](https://arxiv.org/abs/2206.13074).
  - **Setup:** a 7-DoF Franka Panda in PyBullet. The policy sees 128×128 RGB images and outputs a 4-DoF Cartesian velocity at 5 Hz; a heuristic closes the gripper.
  - **Tools:** 36 tools from open sources, split 27 for training and 9 for test. Tools with similar geometry or affordances, such as hammer and mallet, are placed in different sets.
  - **Tasks:** pushing (the tool to a fixed location), lifting, sweeping a cylinder, and hammering.
  - **Language input:** GPT-3 generates descriptions of each tool's shape, geometry, common use and purpose. These are embedded with a frozen BERT model.
  - **Adaptation:** the base learner is SAC with Reptile-style meta-training. At test time the policy adapts by further gradient updates on the new tool.
  - **Results:** language plus meta-learning beats the same method without language (AT and AT-XL) on most test tools. The gap is largest for sweeping and hammering.
  - **Ablation:** replacing the crowbar descriptions with "A crowbar is a long and thin bar" slows adaptation.
  - **Long tools:** the authors note that a hammer was worse at pushing "due to the small inertia along the long bar causing instability."
  - **Limitations:** no real-robot experiments; image-to-velocity policies struggle with exploration — [PMLR PDF via arXiv](https://arxiv.org/pdf/2206.13074).

**Model-based, foresight, demonstration and deformable-object pipelines**
- **Xie, Ebert, Levine, Finn** (RSS 2019, "Improvisation through Physical Understanding") — [arXiv 1904.05538](https://arxiv.org/abs/1904.05538), [RSS](https://roboticsproceedings.org/rss15/p01.html).
  - Method: "guided visual foresight" combines diverse demonstrations, self-supervised interaction data, a video-prediction model and a sampling-based planner.
  - Result: from raw pixels it uses novel objects (for example, water bottles) as tools, and outperforms imitation alone and self-supervision alone.
- **Toussaint, Allen, Smith, Tenenbaum** (RSS 2018) — [RSS](https://www.roboticsproceedings.org/rss14/p44.html).
  - Logic-geometric programming: task and motion planning with primitives that impose stable kinematic constraints or differentiable dynamics and impulse-exchange constraints.
  - It plans tool use, hitting and throwing with known models.
- **Holladay, Lozano-Pérez, Rodriguez** (IROS 2019) — [MIT DSpace](https://dspace.mit.edu/handle/1721.1/137604.2).
  - Tool use is planned as constrained choice of grasp and joint trajectory under kinematic and force limits, with known tool models.
- **ToolFlowNet** (Seita, Wang, Shetty, Li, Erickson, Held; CoRL 2022) — [PMLR](https://proceedings.mlr.press/v205/seita23a.html), [arXiv 2211.09006](https://arxiv.org/abs/2211.09006v1).
  - Method: imitation learning of per-point "tool flow" from a segmented point cloud with a PointNet++ backbone; an SVD step turns the flow into a rigid transform.
  - Result: 82 % scooping success in 50 physical trials.
- **DiffSkill** (Lin, Huang, Li, Tenenbaum, Held, Gan; ICLR 2022) — [arXiv 2203.17275](https://arxiv.org/abs/2203.17275v1), [ICLR](https://iclr.cc/virtual/2022/poster/6554).
  - Method: differentiable-physics trajectory optimization produces short-horizon tool skills, which are distilled into a skill abstractor for dough manipulation.
  - Limitation: it generalizes worse far from the training data.
- **ToolGen** (Qi, Shetty, Lin, Held; arXiv 2310.00156; IROS 2024, venue unverified) — [arXiv](https://arxiv.org/abs/2310.00156v4).
  - Method: generates a point cloud of a tool in the desired initial pose and a trajectory for that generated tool, then aligns the real tool to it.
  - Training: one model is trained on four deformable-object tasks, with demonstrations from one tool per task.
  - Result: it outperforms the baselines and generalizes to many novel tools.
- **CALAMARI** (Wi, Van der Merwe, Florence, Zeng, Fazeli; CoRL 2023) — [PMLR](https://proceedings.mlr.press/v229/wi23a.html).
  - Method: contact-aware, language-conditioned spatial action maps that predict where a grasped, compliant tool should contact a surface.
  - Result: it generalizes to unseen objects with varying elasticity, geometry and colour.
- **Tool-as-Interface** (Chen, Zhu, Liu, Li, Driggs-Campbell; CoRL 2025, PMLR 305) — [PMLR](https://proceedings.mlr.press/v305/chen25d.html), [arXiv 2504.04612](https://arxiv.org/abs/2504.04612v2).
  - Method: learns from two-view human videos, removes the embodiment by segmentation, and uses a tool-centric task-space action representation.
  - Result: 71 % higher success than teleoperation-trained diffusion policies.
- **RoboCook** (Shi, Xu, Clarke, Li, Wu; CoRL 2023, PMLR 229) — [arXiv 2306.14447](https://arxiv.org/abs/2306.14447v1), [PMLR](https://proceedings.mlr.press/v229/shi23a.html).
  - Method: graph neural networks model tool–object interaction, combined with tool classification, for elasto-plastic objects.
  - Data: about 20 minutes of real interaction per tool.
- **RoboCraft** (Shi, Xu, Huang, Li, Wu; arXiv 2205.02909, 2022 conference version, venue unverified; journal version 2023) — [ar5iv](https://ar5iv.arxiv.org/html/2205.02909), [SAGE](https://journals.sagepub.com/doi/10.1177/02783649231219020).
  - Particle-based graph dynamics for shaping elasto-plastic objects.

**Tool co-design (the tool is optimized, not generalized over)**
- **Li, Antonova, Sadigh, Bohg** ("Learning Tool Morphology for Contact-Rich Manipulation Tasks with Differentiable Simulation"; arXiv 2211.02201, venue unverified) — [arXiv](https://arxiv.org/abs/2211.02201v2).
  - Method: optimizes tool shape end-to-end through a differentiable simulator. Task variation is randomized and the problem is cast as continual learning.
  - Tasks: rope winding, box flipping and pushing peas onto a scoop; real-robot validation of the found shapes.
- **Liu, Tian, Guo, Liu, Wu** (CoRL 2023, PMLR 229:887–905) — [PMLR](https://proceedings.mlr.press/v229/liu23b.html), [project](https://robotic-tool-design.github.io).
  - Method: a designer policy outputs a tool and a controller policy uses it; the two are trained jointly with RL.
  - Results: zero-shot generalization to unseen goals; real deployment with 3D-printed tools.
- **Xu et al.** ("An End-to-End Differentiable Framework for Contact-Aware Robot Design"; arXiv 2107.07501, venue unverified) — [arXiv](https://arxiv.org/pdf/2107.07501).
  - Co-optimizes morphology and control through a differentiable rigid-body simulator.

**Learning tool properties from interaction (closest to the research question)**
- **Stoytchev** (ICRA 2005, "Behavior-Grounded Representation of Tool Affordances") — [paper](https://sites.cc.gatech.edu/ai/robot-lab/online-publications/StoytchevICRA2005.pdf).
  - The robot learns tool affordances by "babbling": it applies exploratory behaviours with the tool and observes the effects on objects.
  - It then sequences behaviours by predicted outcome, tested on extension-of-reach tasks.
- **Mar, Tikhanoff, Metta, Natale** ("Self-supervised learning of tool affordances from 3D tool representation through parallel SOM mapping"; ICRA, year listed as 2016 in one citation list and in a 2017 folder on the authors' site) — [PDF](https://lornat75.github.io/papers/2017/mar-icra.pdf).
  - The iCub drags a target object with grasped tools in 8 directions and records the displacement.
  - Tool-pose descriptors computed from 3D geometry are mapped to these effects.
  - This is a direct "tool-shape → push-effect" model.
- **Takahashi, Kim, Ogata, Sugano** ("Tool-body assimilation model considering grasping motion through deep learning"; Robotics and Autonomous Systems 91, 2017) and Nishide et al. (IROS 2009) — [dblp](https://dblp1.uni-trier.de/rec/journals/ras/TakahashiKOS17.html), [Nishide IROS09](https://www.oist.jp/sites/default/files/2024-03/cnru_Nishide_IROS09.pdf), [thesis](https://core.ac.uk/download/286956526.pdf).
  - Recurrent models learn a body model from motion experience. Tool features self-organize into "parametric bias" values that modulate the body model for the tool in use.
  - The tool is inferred from interaction rather than given.
- **Allen, Smith, Tenenbaum** (PNAS 2020) — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7703630).
  - The "sample, simulate, update" (SSUP) model of human tool use matches human performance across 30 Virtual Tools levels.
  - Humans solve such levels in a handful of trials, not millions.

**Survey**
- Qin, Brawer, Scassellati, "Robot tool use: A survey" (Frontiers in Robotics and AI, 2023). It gives a taxonomy built on three skills: perception, manipulation and high-level cognition — [Frontiers](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2022.1009488/full).

### Inferences
- **Grasp selection is the main contribution of most unseen-tool work, and it does not apply here.** In TOG-Net, KETO, GIFT, Mosbach & Behnke and ATLA's gripper heuristic, the tool is grasped; in this project it is bolted to the flange. Their output representations, task-specific keypoints such as KETO's function/effect points and GIFT's interaction keypoint, do transfer: they are a compact "which part of the tool should contact the object" bottleneck on top of a tool point cloud.
- **Prior unseen-tool results mostly use open-loop primitives or single-step motions** (TOG-Net, KETO), or are image-based policies without real data (ATLA). Closed-loop path following with a fixed tool, under contact for a whole episode, is less studied. The project's 72 % / 56 % numbers are therefore not directly comparable to TOG-Net's 71–80 %, which are real-world success with grasp selection and fixed primitives.
- **The project trains on 16 tools, far fewer than prior work:** TOG-Net used 18,000, KETO 600 and ATLA 27. Prior work treats a large procedural tool distribution as the default. Failure on tools outside the training length range is the expected outcome under this small, range-limited distribution (see Q3 on the data-scaling result of Huang et al. 2021).
- **ATLA's remark about the long-bar hammer is the only explicit report I found of long-lever tools destabilizing pushing.** It matches this project's long-lever failure mode.
- **Learning tool properties from interaction is an old idea.** Stoytchev, Mar et al. and tool-body assimilation in developmental robotics learn it from interaction effects. None uses deep RL in massively parallel simulation, and none separates "given shape" from "inferred from interaction" in one policy.

### Gaps
- I could not extract KETO's and GIFT's numeric success rates on novel tools (figures only in the extracted text).
- I did not verify the exact venues of ToolGen (IROS 2024?), Li et al. 2022/2023 (ICRA 2023?), RoboCraft (RSS 2022?) or Xu et al. 2021.
- I did not open Mar et al.'s full text, so its accuracy on unseen tools is not reported here.
- I found no 2024–2026 survey of robot tool use beyond Qin et al. 2023.

---

## Q2. Morphology- or embodiment-agnostic control: does treating the tool as part of the morphology help?

### Takeaway
Morphology-agnostic policies tokenize the body per limb or joint and use message passing or a transformer: SMP, AnyMorph, MetaMorph, Body Transformer, URMA, GET-Zero. They generalize zero-shot to unseen bodies. GET-Zero explicitly varies link lengths. AdaGrasp is the manipulation analogue: it conditions on the end-effector's geometry and generalizes to unseen grippers.

Only one paper (Noguchi et al. 2021, a preprint) explicitly treats a tool as part of the embodiment. It reports that a shared policy over hand and tool beats separate policies. No paper I found models a rigid procedurally generated tool as extra kinematic links of the arm.

### Cited Findings
- **SMP** (Huang, Mordatch, Pathak; ICML 2020, "One Policy to Control Them All") — [PMLR](https://proceedings.mlr.press/v119/huang20d.html), [arXiv](https://arxiv.org/abs/2007.04976).
  - Method: one shared module per actuator, with message passing between modules.
  - Result: one policy produces locomotion for more than 20 planar agents and generalizes to unseen variants.
- **AnyMorph** (Trabucco, Phielipp, Berseth; ICML 2022) — [PMLR](https://proceedings.mlr.press/v162/trabucco22b.html), [arXiv](https://arxiv.org/abs/2206.12279).
  - Method: a sequence-to-sequence transformer infers the morphology from tokens describing sensors and actuators, with no explicit morphology description.
  - Results: better zero-shot transfer to new agents. It keeps 50 % of performance with 50 % of sensors corrupted, vs 13 % for prior work.
- **MetaMorph** (Gupta, Fan, Ganguli, Fei-Fei; ICLR 2022) treats "robot morphology [as] just another modality" for a transformer. Pre-training over the UNIMAL design space gives combinatorial generalization — [OpenReview PDF](https://openreview.net/pdf/7ef00fd81bdb696532e182f6073e6e6d9cb15e98.pdf).
- **Body Transformer** (Sferrazza, Huang, Liu, Lee, Abbeel; CoRL 2024, PMLR 270) — [PMLR](https://proceedings.mlr.press/v270/sferrazza25a.html), [arXiv 2408.06316](https://arxiv.org/abs/2408.06316).
  - Method: sensors and actuators are graph nodes, and masked attention lets each node attend only to itself and its body-graph neighbours.
  - Result: it outperforms both the vanilla transformer and an MLP, for imitation learning and for RL.
- **URMA** (Bohlinger et al.; CoRL 2024, "One Policy to Run Them All") — [PMLR](https://proceedings.mlr.press/v270/bohlinger25a.html), [arXiv 2409.06366](https://arxiv.org/abs/2409.06366v1).
  - Training: one policy on 16 legged robots.
  - Results: zero-shot transfer to 2 simulated and 3 real robots; more robust to observation dropout than multi-task RL baselines.
- **GET-Zero** (Patel, Song; arXiv 2407.15002, 2024, preprint, venue unverified) — [arXiv](https://arxiv.org/abs/2407.15002), [project](https://get-zero-paper.github.io).
  - Method: each joint is a token, and connectivity is a learned attention bias. Embodiment-specific RL experts are distilled into one model, with forward-kinematics self-modelling as an auxiliary task.
  - Data: 236 procedurally generated LEAP-hand variants, with joints removed and link lengths extended.
  - Results: about 20 % better zero-shot generalization to unseen graphs and link lengths.
  - Limitation: sim-to-real for unseen designs is hard when both graph and link length vary.
- **AdaGrasp** (Xu, Qi, Agrawal, Song; ICRA 2021) — [arXiv 2011.14206](https://arxiv.org/abs/2011.14206v2), [project](https://adagrasp.cs.columbia.edu).
  - Method: a cross-convolution between a shape encoding of the gripper and the scene scores grasps.
  - Training and test grippers: trained on grippers such as Franka, Sawyer and Robotiq-3f; tested on unseen RG2, WSG-50 and Barrett Hand, with no retraining for new hardware.
- **Tool-As-Embodiment, TAE** (Noguchi, Matsushima, Matsuo, Gu; arXiv 2112.00359, 2021, preprint) — [arXiv](https://arxiv.org/abs/2112.00359v1).
  - Method: hand–object and tool–object interaction share one representation space. A held object becomes the new end effector, so one policy can be applied recursively.
  - Result: in simulated KUKA iiwa grasping and pushing, the shared policy beats separately trained ones.
- **CrossFormer** (Doshi, Walke, Mees, Dasari, Levine; CoRL 2024) — [PMLR](https://proceedings.mlr.press/v270/doshi25a.html), [arXiv 2408.11812](https://arxiv.org/abs/2408.11812v1).
  - Data: 900K trajectories over 20 embodiments, from the Open X-Embodiment pool (about 1.5M episodes, also used by RT-X and Octo).
  - Results: 73 % average success vs 67 % for single-robot baselines and 51 % for the best prior cross-embodiment method. Observation and action spaces need no manual alignment.

### Inferences
- **The procedural tool in this project is already a short kinematic chain:** mount, support segments with up to 3 bends, then a head. A Body Transformer or GET-Zero style tokenization would turn each segment into one token. Each token would carry the segment's length, bend angle and head-type ID, and attention would be masked by the chain's connectivity. That is a structured alternative or complement to the 64-point PointNet.
- **GET-Zero is the only paper here that tests link-length extension,** and it reports gains there. That is the axis on which this project's long and long-lever tools fail.
- **GET-Zero's forward-kinematics self-modelling auxiliary maps directly onto this project.** The auxiliary target would be the head or contact point position in the world given the arm joints, which is cheap to compute in simulation.
- **TAE and Tool-as-Interface argue for tool-centric frames:** express actions and observations relative to the tool's functional point rather than the flange. For long-lever tools, a flange-frame action becomes a large, lever-amplified motion at the head, so a tool-tip frame could make lever length less important.
- **Large cross-embodiment models (CrossFormer, RT-X, Octo) are unlikely to transfer.** They need large demonstration datasets and vary the robot, not the tool. Their main lesson, a flexible tokenized transformer over heterogeneous inputs, is already covered by Body Transformer and URMA.

### Gaps
- I found no paper that encodes a rigid hand-held or flange-mounted tool as extra links in a morphology-aware graph or transformer policy and evaluates generalization to unseen tools. This appears to be an open gap; my search was not exhaustive.
- I did not verify GET-Zero's publication venue.

---

## Q3. Learned non-prehensile and planar pushing with varied objects or end effectors, and analytical and contact-implicit baselines

### Takeaway
Learned pushing nearly always varies the object while keeping the pusher fixed: a single rod or finger in Yu et al. 2016 and Omnipush. Recurrent policies or models are the standard way to handle unknown dynamics: Peng et al. 2018 (an LSTM policy is needed), Push-Net (an LSTM with a centre-of-mass auxiliary) and Cong et al. 2020 (an LSTM model that adapts in fewer than 5 steps). Point-cloud RL handles unseen object shapes: HACMan reaches 89 % with no drop on unseen categories; CORN uses a contact-pretrained encoder in massively parallel simulation.

I found no learned-pushing paper that varies the pusher or tool geometry systematically. Analytical models (limit surface, convex polynomial) and hybrid MPC give known-geometry oracles.

### Cited Findings

**Datasets and analytical models**
- **Yu, Bauza, Fazeli, Rodriguez** (IROS 2016, "More than a Million Ways to Be Pushed") — [MIT DSpace](https://dspace.mit.edu/handle/1721.1/109116), [dataset](https://web.mit.edu/mcube/push-dataset/).
  - A high-fidelity planar pushing dataset with a circular pusher, recording object poses and forces.
- **Omnipush** (Bauza et al., IROS 2019) — [arXiv 1910.00618](https://arxiv.org/abs/1910.00618).
  - Data: 250 objects with varied shape and mass distribution, about 62,500 pushes, with RGB-D video.
  - Benchmark: a meta-learning benchmark for pushing dynamics.
  - The pusher is a single stiff steel rod.
- **Zhou, Paolini, Bagnell, Mason** (ICRA 2016) — [arXiv 1602.06056](https://export.arxiv.org/abs/1602.06056), [CMU RI](https://ri.cmu.edu/publications/a-convex-polynomial-force-motion-model-for-planar-sliding-identification-and-application).
  - A convex polynomial force–motion model of planar sliding, applied to stable pushing.
  - Later extended in IJRR 2018 and in a fast stochastic contact model for pushing and grasping — [ar5iv 1705.10664](https://ar5iv.labs.arxiv.org/html/1705.10664).
- **Hogan & Rodriguez** (IJRR 2020; ICRA 2018 precursor) — [MIT DSpace](https://dspace.mit.edu/handle/1721.1/141404), [arXiv 1710.05724](https://arxiv.org/pdf/1710.05724).
  - Hybrid MPC with learned mode scheduling (MPC-LMS) for planar pusher–slider control, validated on an ABB IRB 120.
- **Moura, Stouraitis, Vijayakumar** (arXiv 2109.13145; ICRA 2022, venue unverified) — [arXiv](https://arxiv.org/pdf/2109.13145).
  - Trajectory optimization with complementarity constraints for non-prehensile planar manipulation; a contact-implicit baseline.

**Learned pushing with recurrent or adaptive models**
- **Push-Net** (Li, Hsu, Lee; RSS 2018) — [RSS](https://www.roboticsproceedings.org/rss14/p24.html), [PDF](https://adacomp.comp.nus.edu.sg/wp-content/uploads/2018/06/rss18push.pdf).
  - Method: an LSTM over the push history plus an auxiliary loss that estimates the centre of mass. The input is images of the object.
  - Training: entirely in simulation.
  - Results: over 97 % average success in simulation, and success in all real-robot experiments on a Fetch and a Kinova MICO.
- **Peng, Andrychowicz, Zaremba, Abbeel** (ICRA 2018) — [arXiv 1710.06537](https://arxiv.org/abs/1710.06537), [project](https://xbpeng.github.io/projects/SimToReal/index.html), [OpenAI blog](https://openai.com/index/sim-to-real-transfer-of-robotic-control-with-dynamics-randomization).
  - Task: puck pushing with dynamics randomization, transferred to a real Fetch arm.
  - Findings: memory-based (LSTM) policies cope with more variability and generalize better to real dynamics; feed-forward networks fail at the task.
- **Cong, Görner, Ruppel, Liang, Hendrich, Zhang** (IROS 2020, "Self-Adapting Recurrent Models for Object Pushing") — [arXiv 2007.13421](https://arxiv.org/abs/2007.13421).
  - Method: an LSTM dynamics model trained with domain randomization over a class of objects, used in recurrent MPPI.
  - Result: on a UR5 it adapts to real object dynamics in fewer than 5 steps.
- **COCOI** (Xu, Yu, Herzog, Lu, Fu, Tomizuka, Bai, Liu, Ho; IROS 2021) — [arXiv 2011.11270](https://arxiv.org/abs/2011.11270), [dblp](https://dblp.org/rec/conf/iros/Xu0HLFTBLH21).
  - Method: deep RL with a dynamics-context embedding inferred online from contact-rich interaction, using a contact-aware sampling strategy.
  - Inputs: a camera image and a wrist force/torque sensor.
  - Task and result: non-planar pushing while keeping the object upright, with sim-to-real transfer.
- **Krivic & Piater** (IROS 2018) adapt pushing online by learning inverse models from observed object behaviour — [PDF](https://iis.uibk.ac.at/public/papers/Krivic-2018-IROS.pdf).
- **Kloss, Schaal, Bohg** ("Combining learned and analytical models for predicting action effects from sensory data"; arXiv 1710.04102, journal version in IJRR, year unverified) — [arXiv](https://arxiv.org/pdf/1710.04102).
  - A learned perception front-end is combined with an analytical pushing model.
- **Stüber, Kopicki, Zito** ("Feature-Based Transfer Learning for Robotic Push Manipulation"; arXiv 1905.03720) — [ar5iv](https://ar5iv.arxiv.org/html/1905.03720).
  - Local contact models transfer to objects of new global shape, using a point-cloud object model.
- **Pinto & Gupta** (ICRA 2017, "Learning to Push by Grasping") — [arXiv 1609.09025](https://arxiv.org/abs/1609.09025).
  - Multi-task grasp-and-push learning gives better features than single-task learning.

**Point-cloud RL for unseen objects**
- **HACMan** (Zhou, Huang, Jiang, Held; CoRL 2023, PMLR 229:241–265) — [PMLR](https://proceedings.mlr.press/v229/zhou23a.html), [arXiv 2305.03942](https://arxiv.org/abs/2305.03942v3).
  - Method: a hybrid discrete–continuous action space. The policy picks a contact location on the object's point cloud, plus continuous motion parameters.
  - Results: 89 % success on 6D goals with diverse object categories, with no performance drop on unseen categories; zero-shot sim-to-real.
- **CORN** (Cho, Han, Cho, Kim; ICLR 2024) — [arXiv 2403.10760](https://web3.arxiv.org/abs/2403.10760), [ICLR](https://iclr.cc/virtual/2024/poster/18901), [code](https://github.com/froggagul/corn).
  - Method: a point-cloud encoder is pretrained to predict object–gripper contact. A lightweight patch-based transformer lets training scale across thousands of simulated environments.
  - Results: more time- and data-efficient than learning from scratch or other shape representations; zero-shot transfer to novel real objects.
- **Follow-up: HAMNet / UNICORN** (arXiv 2502.20843, preprint) — [arXiv](https://arxiv.org/pdf/2502.20843).
  - It extends this line to contact between object and environment geometry, using a Siamese encoder for both. Zero-shot transfer to unseen environments and objects.
- **HyDo** (arXiv 2411.14913, preprint) reports consistently beating HACMan on unseen-category and unseen-instance sets — [arXiv](https://arxiv.org/html/2411.14913).

**In-hand analogues of shape-conditioned and adaptive RL**
- **Huang, Mordatch, Abbeel, Pathak** (arXiv 2111.03062, 2021, preprint) — [arXiv](https://arxiv.org/abs/2111.03062), [code](https://www.github.com/huangwl18/geometry-dex).
  - Method: multi-task RL with a pretrained PointNet object encoder.
  - Results: it beats single-object specialists on training and held-out objects, and generalization improves roughly linearly with the number of training objects (benchmark of 114 objects).
- **HORA** (Qi, Kumar, Calandra, Ma, Malik; CoRL 2022) — [arXiv 2210.04887](https://arxiv.org/abs/2210.04887v1), [PMLR](https://proceedings.mlr.press/v205/qi23a.html).
  - Method: Rapid Motor Adaptation (RMA). An adaptation module estimates a latent "extrinsics" vector (object position, scale, mass, centre of mass, friction) from proprioceptive history.
  - Result: zero-shot transfer to real objects of diverse shape. RMA itself is from Kumar, Fu, Pathak, Malik (RSS 2021, [arXiv 2107.04034](https://arxiv.org/abs/2107.04034); not re-fetched in this session).
- **Interactive perception survey:** Bohg et al. (T-RO 2017) frame using forceful interaction to create otherwise absent sensory signals as a general principle — [arXiv 1604.03670](https://arxiv.org/abs/1604.03670v3).

### Inferences
- **The disk is the simplest pushed object** (rotationally symmetric, so its orientation does not matter). The hard part of this project is the pusher's unknown geometry, which is the reverse of the standard setup where the object is unknown and the pusher is a known rod. Methods for inferring object properties carry over by swapping roles: Push-Net's centre-of-mass auxiliary, COCOI's context, HORA's extrinsics, Cong's LSTM. The latent to estimate becomes tool geometry (contact point, lever arm, head normal) instead of object mass properties.
- **Peng et al. 2018 and Push-Net already show that history matters for pushing under unknown dynamics.** This project's finding that the policy relies on both shape and history is consistent with that literature.
- **The analytical models give oracle baselines.** Zhou/Mason limit-surface models and Hogan & Rodriguez MPC assume a known pusher contact. For a disk, a controller that knows the contact geometry of the tool head would be a cheap oracle. It would show whether long-lever failures come from control (arm kinematics, torque or velocity limits amplified by the lever) or from perception of the tool.
- **CORN's design is the closest to this project's stack:** a point-cloud encoder, massively parallel simulated RL, and unseen shapes. Its contact-prediction pretraining is directly reusable on the tool point cloud.

### Gaps
- No learned pushing study with systematically varied pusher or end-effector shapes was found; the brief's "pushing with varied end effectors" could not be matched to a specific paper.
- No canonical "RMA for planar pushing" paper was found. COCOI, Cong et al. and Peng et al. are the nearest.
- HACMan's and CORN's per-baseline tables were not extracted.

---

## Q4. Which approaches combine shape knowledge with online adaptation, and what do they report on unseen tools or objects?

### Takeaway
Few combine both, and those that do combine them in different ways:
- **Push-Net:** object image plus LSTM history, with a centre-of-mass auxiliary. Over 97 % in simulation and all real trials succeeded.
- **COCOI:** image plus online contact context.
- **ATLA:** a language description of the tool plus test-time gradient adaptation.
- **GET-Zero:** an embodiment graph plus a short state history.
- **Mosbach & Behnke:** registered tool geometry plus RL.

Shape-only methods (KETO, GIFT, TOG-Net, HACMan, CORN, AdaGrasp) report strong generalization to unseen shapes. History-only methods (Peng et al., HORA, Cong et al., tool-body assimilation) report adaptation to unknown dynamics. I found no work that ablates shape against history for tool geometry within one RL policy, which is what this project does.

### Cited Findings
- **Shape plus history:**
  - Push-Net combines object images, an LSTM over the push history and an auxiliary centre-of-mass estimate. It reports over 97 % success in simulation and success in all real experiments — [RSS](https://www.roboticsproceedings.org/rss14/p24.html).
  - COCOI combines a camera image with a context embedding inferred online from contact-rich interaction — [arXiv](https://arxiv.org/abs/2011.11270).
  - GET-Zero's model, as reused in a later paper, keeps "a six-step history of measured joint states and previous commands" alongside the embodiment graph — [KITE arXiv](https://arxiv.org/pdf/2606.22113), [GET-Zero](https://arxiv.org/abs/2407.15002).
- **Description plus gradient adaptation:** ATLA conditions on BERT-embedded descriptions of the tool and adapts by meta-learned gradient updates. Language helps most on sweeping and hammering, and a truncated description ("long thin bar") slows adaptation — [arXiv PDF](https://arxiv.org/pdf/2206.13074).
- **Shape only, with reported unseen results:**
  - TOG-Net: 71.1 % sweeping and 80.0 % hammering on 9 real unseen objects — [ar5iv](https://ar5iv.labs.arxiv.org/html/1806.09266).
  - GIFT matches a human oracle on 2 of 3 tasks with novel tools — [arXiv](https://arxiv.org/abs/2106.14973).
  - HACMan: 89 %, with no drop on unseen categories — [arXiv](https://arxiv.org/abs/2305.03942v3).
  - AdaGrasp generalizes to unseen grippers — [arXiv](https://arxiv.org/abs/2011.14206v2).
  - CORN transfers zero-shot to real novel objects — [arXiv](https://web3.arxiv.org/abs/2403.10760).
- **History only:**
  - Peng et al.: an LSTM is needed; feed-forward policies fail — [OpenAI](https://openai.com/index/sim-to-real-transfer-of-robotic-control-with-dynamics-randomization).
  - HORA: extrinsics come from proprioceptive history — [arXiv](https://arxiv.org/abs/2210.04887v1).
  - Cong et al.: adaptation in fewer than 5 steps — [arXiv](https://arxiv.org/abs/2007.13421).
  - Tool-body assimilation: tool features self-organize from motion experience — [thesis](https://core.ac.uk/download/286956526.pdf).
- **Humans use a model-based, trial-and-error search** that needs only a few trials in tool tasks (SSUP), which is evidence that "infer from interaction" can be sample-efficient when a physics model is available — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7703630).

### Inferences
- **This project's research question sits between two literatures,** and is not answered as stated by either. Shape-given policies show that geometry input enables zero-shot generalization. History-based policies show that latent dynamics can be inferred online. Neither literature asks how much of the tool's geometry can be inferred online from object reactions.
- **Push-Net is the nearest methodological precedent, with object and pusher roles swapped.** Its auxiliary physical-parameter regression from history is a direct template for an auxiliary "tool-geometry from history" head.
- **ATLA is the nearest precedent in task and robot.** Its use of gradient-based adaptation shows that an in-context alternative (LSTM, no gradient steps) has not been studied for tools. ATLA also shows that the quality of the description matters, the language analogue of this project's PointNet resolution and coordinate choices.
- **The numbers are hard to compare across papers** because tasks, metrics (success vs reward) and sim/real settings differ. This project's 72 % / 56 % should be presented as within-benchmark numbers.

### Gaps
- I did not find whether CORN or HACMan use any history or recurrent component; I did not verify this and do not claim either way.
- No paper was found that measures how fast a recurrent policy's estimate of tool geometry converges during an episode. This project's protocol-v4 probes may be novel in that respect, though I did not search exhaustively.

---

## Q5. Per strand: key method, most transferable idea, integration cost and one concrete experiment; how this project relates (novelty and gaps)

### Takeaway
The cheapest high-value transfers are:
1. **Scale and widen the procedural tool distribution.** Prior work uses 600–18,000 tools, and generalization grows roughly linearly with the number of training objects (Huang et al. 2021).
2. **Add auxiliary heads** that predict a functional contact point, à la KETO/GIFT, or the tool geometry from history, à la Push-Net.
3. **Pretrain the PointNet on tool–disk contact,** à la CORN.
4. **Try a segment-token or Body-Transformer encoding of the tool chain,** à la GET-Zero, aimed at the long-lever extrapolation failure.

Grasp-selection methods, demonstration and video pipelines, deformable-object methods and large cross-embodiment models are unlikely to transfer.

### Cited Findings (basis for the per-strand table)
- KETO's and GIFT's keypoint bottlenecks are predicted from tool point clouds — [KETO](https://ar5iv.labs.arxiv.org/html/1910.11977), [GIFT](https://arxiv.org/abs/2106.14973).
- CORN's contact-prediction pretraining scales to thousands of simulated environments — [CORN](https://web3.arxiv.org/abs/2403.10760).
- GET-Zero's per-joint tokens, connectivity bias and forward-kinematics auxiliary give gains on link-length extension — [GET-Zero](https://get-zero-paper.github.io).
- Body Transformer restricts attention to body-graph neighbours — [BoT](https://arxiv.org/abs/2408.06316).
- Push-Net combines an LSTM with an auxiliary physical-parameter loss — [Push-Net](https://www.roboticsproceedings.org/rss14/p24.html).
- ATLA uses meta-learned test-time adaptation on new tools — [ATLA](https://arxiv.org/pdf/2206.13074).
- Generalization improves roughly linearly with the number of training objects — [Huang et al. 2021](https://arxiv.org/abs/2111.03062).
- Tool-as-Interface uses a tool-centric action representation — [Tool-as-Interface](https://arxiv.org/abs/2504.04612v2).
- AdaGrasp correlates the end-effector shape encoding with the scene by cross-convolution — [AdaGrasp](https://arxiv.org/abs/2011.14206v2).

### Inferences

**Per-strand transfer map.** All experiments use the project's existing stack: PPO, 16,384 worlds, 32 fresh tools, protocol-v4 probes.

| Strand | Most transferable idea | Integration cost | Concrete experiment here |
|---|---|---|---|
| Keypoint affordances (KETO, GIFT) | A task-keypoint bottleneck on the tool cloud: predict the "function/effect" point, i.e. the tool point that will contact the disk | Low: an auxiliary head on the existing PointNet, with labels from simulation contacts | Train with an auxiliary loss predicting the first tool–disk contact point (flange frame). Compare held-out and unseen-family success, and whether the probe for head position improves |
| Contact-pretrained shape encoders (CORN) | Pretrain the tool encoder to predict which tool points contact the disk for a given relative pose | Moderate: a supervised pretraining run on simulation data | Train with the encoder frozen and then fine-tuned, vs from scratch. Measure sample efficiency and the 32-fresh-tool score |
| Morphology-aware transformers (BoT, GET-Zero, URMA, AnyMorph) | Tokenize the tool by segments (mount, supports, bends, head type) with chain-masked attention; add a forward-kinematics auxiliary for head position | Moderate–high: a new encoder, but the procedural generator already knows the segment parameters | Segment-token encoder vs PointNet-64, with a held-out *length* split (train short and medium, test long) to target the long-lever failure |
| Gripper-aware conditioning (AdaGrasp) | Correlate the tool-shape features with disk-relative geometry, instead of concatenating them | Moderate | Replace concatenation with cross-attention between tool-point features and disk/path tokens |
| Tool as embodiment (TAE, Tool-as-Interface, tool-body assimilation) | Express actions and observations in a tool-centric frame (the head or functional point) rather than the flange frame | Low: a coordinate change | Same policy with head-frame actions, to test whether long-lever failures are frame and lever amplification rather than perception |
| Recurrent pushing with physical auxiliaries (Push-Net, Cong, Peng, COCOI) | An auxiliary loss on the LSTM state that regresses explicit tool quantities (lever length, head offset, contact normal) from interaction history | Low | A history-only policy (no PointNet) with this auxiliary vs without. Plot probe accuracy against time-in-episode, a direct test of "infer shape from reaction" |
| Meta-learning tools (ATLA) | Test-time fine-tuning on a new tool as an upper-bound reference | Low: fine-tune from a checkpoint | Run few-iteration PPO fine-tuning on hook, fork, hammer and long tools. If a few updates fix long tools, the failure is coverage or optimization; if not, it is kinematic or physical |
| Large procedural distributions (TOG-Net, KETO, Huang et al. 2021) | Scale the number of training tools and the length and lever ranges | Very low (the generator exists) | A sweep of 16 / 64 / 256 / 1024 training tools, plus a widened length range; plot unseen-family success against the number of tools |
| Analytical pushing and contact-implicit planning (Zhou/Mason, Hogan & Rodriguez, Moura et al.) | A known-geometry oracle controller for the disk | Moderate–high | A scripted quasi-static or MPC oracle given the true tool contact geometry, to calibrate how hard each tool is and to separate control limits from perception |

**Approaches unlikely to transfer, and why**
- **Task-oriented grasp selection** (TOG-Net, KETO's grasp keypoint, GIFT's grasp keypoint, Mosbach & Behnke's grasp registration): the tool is rigidly fixed to the flange, so there is no grasp choice.
- **Demonstration-, video- or imitation-based pipelines** (Xie et al. GVF, ToolFlowNet, ToolGen, Tool-as-Interface, CrossFormer, RT-X): the project is pure RL with no demonstrations, and these need demonstration or video data.
- **Deformable or elasto-plastic tool use** (DiffSkill, RoboCraft, RoboCook, the deformable tasks in ToolGen, CALAMARI's compliant tools): different physics and representations.
- **Tool co-design** (Li et al., Liu et al. 2023, Xu et al.): these optimize the tool rather than generalizing the policy. At most, Liu et al.'s designer policy could serve as an adversarial or curriculum tool generator.
- **Planning with known models** (Toussaint LGP, Holladay et al.): useful only as oracle baselines, since they assume known geometry and dynamics.
- **Language conditioning as in ATLA:** a geometry vector is a more precise "description" than text for procedurally generated tools. ATLA's meta-learning protocol is what transfers, not its language input.

**How this project relates (novelty and gaps), as far as these searches found**
1. **A fixed tool and closed-loop path following.** Most unseen-tool learning centres on grasp selection followed by short or open-loop primitives (TOG-Net, KETO). This project removes grasping and needs closed-loop control over curved paths under continuous contact. That is a less studied setting and isolates the shape-to-motion mapping.
2. **Shape vs interaction as an explicit research question.** Prior work either gives the shape (KETO, GIFT, HACMan, CORN, AdaGrasp) or infers dynamics from history without shape (Peng et al., HORA, Cong et al., tool-body assimilation). ATLA uses a description plus gradient adaptation. I found no study that ablates given geometry against in-context interaction history for *tool* geometry in one RL policy. Push-Net is the nearest precedent, but for object properties and with a fixed pusher.
3. **The pusher varies rather than the pushed object.** Learned-pushing datasets and methods vary the object and keep a fixed rod pusher (Yu et al. 2016, Omnipush). Varying the pusher's geometry is, in my searches, unaddressed.
4. **Treating the tool as morphology is untested for rigid tools.** Morphology-agnostic RL (SMP, MetaMorph, AnyMorph, BoT, URMA, GET-Zero) has not, as far as I found, been applied to a rigid tool as extra links. TAE is the only explicit "tool as embodiment" policy, and it is a preprint without generalization to unseen tool shapes.
5. **The training distribution is small by comparison:** 16 tools vs 600–18,000 in KETO and TOG-Net. The long-tool failure is consistent with extrapolation outside a narrow distribution; ATLA's long-bar instability and GET-Zero's link-length difficulty point the same way. A reviewer is likely to ask for a scaling study on the number of tools and their lengths before accepting "no policy can handle long tools" as a finding.

### Gaps
- This map is not exhaustive. It rests on about 50 searches and fetches; recent 2025–2026 preprints on tool-conditioned RL may have been missed. A targeted 2025–2026 search returned only loosely related work: articulated-tool dexterous manipulation (arXiv 2507.06822, arXiv 2606.13677) and non-prehensile RL in general environments (arXiv 2502.20843).
- Integration costs in the table are my engineering estimates, not reported figures.
