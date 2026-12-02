# Online adaptation from interaction history: methods that could beat end-to-end LSTM-PPO or RMA for unseen-tool pushing

Project baseline from the task brief: Franka pushing a disk with procedurally generated rigid tools in MuJoCo Warp/mjlab; PPO (RSL-RL 5); 16,384 worlds; 1,000 iterations; 500-step (10 s @ 50 Hz) episodes; 16 training tools. Held-out success: LSTM-256 end-to-end 54 %; LSTM + PointNet shape code 72 %; RMA student (LSTM or TCN-50 regressing the PointNet code, 300 iters) ~10 pts below end-to-end memory and 7–12 pts below its teacher. Clearing the LSTM state every step drops the best policy to ~15 %.

Venue key: preprints are marked "(preprint)". Locomotion-only evidence is marked "[locomotion]". Manipulation evidence is marked "[manipulation]".

## 1. Transformer / in-context RL policies: do they adapt better than LSTMs to unseen dynamics or morphologies, and what does training cost with PPO and long contexts?

### Takeaway
The only on-policy, massively parallel evidence that a transformer beats an LSTM is Radosavovic et al. (Science Robotics 2024) [locomotion]. They used a small model (1.4M parameters, 16-step context) trained with PPO plus an annealed KL term toward a privileged teacher. Systematic memory benchmarks with PPO (POPGym, Memory Gym) found GRU/LSTM as good or better unless memory spans are long or auxiliary losses are added. In-context RL methods (AdA, Algorithm Distillation, Decision Transformer) assume cross-episode adaptation, offline datasets or off-policy learners at 10^10–10^11 steps, so they are unlikely to help a 500-step, single-episode PPO setting.

### Cited Findings
- **Radosavovic et al. 2024, "Real-world humanoid locomotion with RL", Science Robotics (arXiv 2023) [locomotion]:**
  - The policy is a causal transformer over the observation-action history, trained with large-scale model-free RL in randomized simulation and deployed zero-shot. The authors' hypothesis is that history lets the transformer "adapt its behavior in-context, without updating its weights". — [arXiv 2303.03381](https://arxiv.org/abs/2303.03381)
  - The model has 4 blocks, embedding dimension 192, 4 heads and about 1.4M parameters. The context window is only 16 timesteps, and each observation-action pair is one token. — [arXiv HTML v2](https://arxiv.org/html/2303.03381v2)
  - The objective is L = L_RL(πo) + λ·KL(πo‖πs), with λ annealed to zero, typically by the mid-point of training. Both terms are optimized on-policy, with no precomputed dataset or DAgger. Training ran on PPO with a non-shared actor-critic, "thousands of randomized environments" in Isaac Gym and four A100s. — [arXiv HTML v2](https://arxiv.org/html/2303.03381v2)
  - **Architecture ablation:** MLP, TCN, LSTM and transformer were each tuned and size-controlled in the same framework. The transformer "outperforms other neural network choices by a considerable margin" (numbers are only in Fig. 8A). Larger context helped in a slope-walking test. — [arXiv HTML v2](https://arxiv.org/html/2303.03381v2); [search summary of abstract](https://arxiv.org/abs/2303.03381)
  - **In-context adaptation evidence is correlational.** Hidden neurons correlate with terrain and gait, and the policy lifts its legs higher after foot-trapping. There is no controlled test that isolates in-context learning. The authors motivate transformers by scalability and extra modalities, not by a mechanistic advantage over LSTMs. — [arXiv HTML v2](https://arxiv.org/html/2303.03381v2)
  - A follow-up, HT-2 (Humanoid Transformer 2), extends the approach to harder terrain (preprint). — [arXiv 2410.03654](https://arxiv.org/html/2410.03654v1)
- **Morad et al., POPGym (ICLR 2023):** across 46 partially observable environments with PPO, the GRU was "the best general-purpose memory model". Older RNNs beat linear transformers and newer memory models in RL, and the authors note a disconnect between supervised and RL memory performance. — [arXiv 2303.01859](https://arxiv.org/pdf/2303.01859)
- **Pleines et al., Memory Gym (preprint 2023):** GRU beat Transformer-XL on "endless" tasks. TrXL beat GRU on finite tasks only when trained with an auxiliary observation-reconstruction loss. — [arXiv 2309.17207](https://arxiv.org/html/2309.17207v3)
- **RLBenchNet (preprint 2025):** only Transformer-XL, Gated TrXL and Mamba-2 solved the most memory-intensive tasks, with Mamba-2 using 8× less memory than TrXL. — [arXiv 2505.15040](https://arxiv.org/html/2505.15040v1)
- **Ni et al. 2023, "When do transformers shine in RL?", NeurIPS (oral):** transformers improve long-term memory, scaling to memory lengths of 1,500. They do not improve long-term credit assignment, and they "struggle with data complexity in even short-term dependency tasks". — [arXiv 2307.03864](https://arxiv.org/abs/2307.03864v4); [NeurIPS page](https://neurips.cc/virtual/2023/poster/72542)
- **Bauer et al. 2023, AdA "Human-timescale adaptation", ICML:**
  - The setup is meta-RL on XLand 2.0 (>10^40 tasks) with a Transformer-XL memory, an automated curriculum, and adaptation to held-out tasks across repeated trials. — [arXiv 2301.07608](https://arxiv.org/abs/2301.07608v1)
  - The RL algorithm is Muesli, not PPO. The model has 169M TrXL parameters (353M total) with a memory length of 1,800 steps, and trained on 100B steps (single-agent). — [ar5iv 2301.07608](https://ar5iv.labs.arxiv.org/html/2301.07608)
  - Kickstarting from a 23M teacher for the first 4B frames was needed, because a 265M model without distillation did worse than a 23M one. The curriculum used no-op filtering and Prioritised Level Replay. — [ar5iv 2301.07608](https://ar5iv.labs.arxiv.org/html/2301.07608)
  - TrXL was best, but adding multi-head attention to a GRU "recovers most of the performance of the Transformer". The paper reports scaling laws in network size, memory length and task-distribution richness. — [ar5iv 2301.07608](https://ar5iv.labs.arxiv.org/html/2301.07608); [PMLR](https://proceedings.mlr.press/v202/bauer23a.html)
- **Laskin et al. 2023, Algorithm Distillation, ICLR:** a causal transformer is trained offline on learning histories of a source RL algorithm and improves its policy in-context across episodes without weight updates. Later work notes AD inherits the source algorithm's inefficiencies and struggles with long contexts. — [arXiv 2210.14215](https://arxiv.org/abs/2210.14215); [arXiv 2502.19009 (preprint)](https://arxiv.org/pdf/2502.19009)
- **Decision Transformer (Chen et al., NeurIPS 2021)** is offline and return-conditioned. Online DT (Zheng et al., ICML 2022) adds online fine-tuning after offline pretraining. Neither is an on-policy PPO method. — [arXiv 2106.01345](https://arxiv.org/abs/2106.01345); [arXiv 2202.05607](https://arxiv.org/abs/2202.05607)
- **GTrXL (Parisotto et al., ICML 2020):** gating and layer-norm reordering were needed to make transformers stable in RL, demonstrated with V-MPO. — [arXiv 1910.06764](https://arxiv.org/abs/1910.06764)
- **AMAGO (Grigsby et al., ICLR 2024)** scales in-context RL with long-context transformers, but uses an off-policy actor-critic. — [arXiv 2310.09971](https://arxiv.org/abs/2310.09971)
- **MetaMorph (Gupta et al., ICLR 2022)** gets morphology generalization from transformers over per-limb tokens, not over time. It is a different axis from history-based adaptation. — [arXiv 2203.11931](https://arxiv.org/abs/2203.11931)
- **Meta-World (Yu et al., CoRL 2019) [manipulation]:** the recurrent meta-learner RL² reached 86.9 % on ML10 meta-train but 35.8 % on held-out meta-test tasks. Every method shows a large train/test gap. — [arXiv 1910.10897](https://arxiv.org/pdf/1910.10897)

### Inferences
- **Transformer vs LSTM in this project.** The Radosavovic result is the right template: small model, short context, PPO plus a teacher-KL term. It is also confounded, because the transformer win was measured inside a teacher-KL + RL framework that the project's LSTM baseline does not use. POPGym, Memory Gym and Ni et al. predict little or no gain for a memory horizon of ~0.3–2 s in a 500-step episode, unless the policy needs long-range recall (e.g., remembering a contact made seconds earlier).
- **Integration cost in RSL-RL with 16,384 worlds.** A small causal transformer needs a per-env rolling window of the last K (obs, action) pairs. PPO minibatches can index into a rollout buffer extended by K pre-rollout steps, so storage is about (T+K)·N·obs_dim. With T=24, K=32, N=16,384 and obs≈100 floats, that is ≈ 370 MB, versus ≈ 5 GB if every transition stores its own window. Compute per step is O(K²) attention, which is negligible for K ≤ 64. RSL-RL has no stock transformer actor, so a custom actor-critic module is needed (moderate engineering, ~1–2 days). The existing TCN-50 student already shows that windowed history works in the pipeline.
- **Ruled out for this setting:** AdA, Algorithm Distillation, Decision Transformer/ODT and AMAGO-style in-context RL. They assume adaptation across multiple episodes (trials) on the same task, offline learning-history datasets, off-policy learners, or 10^11-step budgets with 100M+ parameter models. The project needs within-episode adaptation in one 500-step episode with on-policy PPO. One transferable idea from AdA is that task-distribution richness drives in-context adaptation, which argues for more than 16 training tools.
- **Concrete experiment.** Replace the LSTM-256 with a 4-block, 192-dim causal transformer at K ∈ {16, 64}, keeping obs, reward, iterations and seeds. Run it with and without the PointNet code input. Also run the cheaper "GRU + one attention head over the last K hidden states" variant that AdA found recovers most transformer performance. Success means beating 54 % (no shape) and 72 % (with shape) on held-out tools across ≥ 5 seeds. Apply the same reset-every-step probe to check that history use is comparable.

### Gaps
- Radosavovic et al.'s per-architecture success numbers (Fig. 8A) were not available in the text, so the size of the transformer-over-LSTM margin is unquantified here. Training wall-clock was also not reported in the extracted text.
- No manipulation study was found that compares a transformer and an LSTM with on-policy PPO at thousands of parallel envs on unseen objects or tools.
- AdA's hardware/wall-clock cost was not given in the extracted text; only step counts and parameter counts were.

## 2. Improvements on RMA, and why RMA students can underperform end-to-end recurrent PPO

### Takeaway
RMA students lose performance for three main reasons:
- **Realizability (imitation) gap:** the teacher's latent contains information the history cannot identify.
- **Unlearned information-gathering behaviour:** the teacher never had to probe, so the student never learns to.
- **Misaligned regression objective:** MSE on a latent is not action-relevant.

The best-evidenced fixes keep the single-phase PPO pipeline:
- ROA (Fu et al., CoRL 2022) regularizes the privileged latent toward what history can predict. It cut the latent gap by about three orders of magnitude and matched the expert's end-effector error.
- Training the student with RL plus an annealed teacher-KL (Radosavovic 2024), or an adaptive teacher weight (TGRL, ICML 2023), removes the imitation ceiling.

### Cited Findings
- **RMA (Kumar et al., RSS 2021) [locomotion]:** phase 1 trains a base policy with PPO on an encoded extrinsics vector z from privileged environment factors. Phase 2 trains an adaptation module by supervised regression of z from recent state-action history, using rollouts of the policy driven by the module's own estimate. — [arXiv 2107.04034](https://arxiv.org/abs/2107.04034)
- **Regularized Online Adaptation (Fu, Cheng, Pathak, CoRL 2022 oral; legged manipulator) [locomotion + arm reaching]:**
  - **Motivation:** the teacher's privileged state lets it produce actions the student cannot predict, a "realizability gap". The second phase must also wait for the first to converge. — [ar5iv 2210.10044](https://ar5iv.labs.arxiv.org/html/2210.10044); [PMLR](https://proceedings.mlr.press/v205/fu23a.html)
  - **Loss:** L = −J_PPO + λ‖z^μ − sg[z^φ]‖₂ + ‖sg[z^μ] − z^φ‖₂. The first regularizer pulls the privileged encoder toward the history estimator, and the second trains the estimator. λ is 0 for 5,000 iterations, then ramps linearly to 1 by iteration 10,000. Updates alternate (H = 20 gradient steps each), and rollouts alternate between z^φ and z^μ. RMA is the special case λ = 0, trained sequentially. — [ar5iv 2210.10044](https://ar5iv.labs.arxiv.org/html/2210.10044)
  - **Results (sim, Table 6):**
    - Latent gap: RMA 0.31 ± 0.01, ROA 2e-4.
    - Survival: RMA 95.2, ROA 97.4, expert with regularizer 97.8, expert without 98.3.
    - End-effector error: RMA 0.26, ROA 0.21, expert 0.21.
    - Velocity error: RMA 0.44, ROA 0.39, expert 0.39–0.40.

    Regularizing the expert cost almost nothing (97.8 vs 98.3 survival). — [ar5iv 2210.10044](https://ar5iv.labs.arxiv.org/html/2210.10044)
  - **Setup:** PPO with 5,000 Isaac Gym envs × 40 steps, 10,000 iterations, 50 Hz policy, adaptation window of 10 steps. — [ar5iv 2210.10044](https://ar5iv.labs.arxiv.org/html/2210.10044)
- **TGRL (Shenfeld, Hong, Tamar, Agrawal, ICML 2023):** when the teacher sees privileged information, imitating it gives sub-optimal policies (the "imitation gap"), and imitation also caps performance at the teacher's level. TGRL trains the main policy on reward plus teacher supervision alongside a reward-only auxiliary policy, and raises the teacher weight only when it helps. It beat baselines across domains without tuning. — [arXiv 2307.03186](https://arxiv.org/abs/2307.03186); [PMLR](https://proceedings.mlr.press/v202/shenfeld23a.html)
- **ADVISOR (Weihs et al., NeurIPS 2021)** formalizes the "imitation gap" and adaptively mixes imitation and RL losses per state. — [arXiv 2007.12173](https://arxiv.org/abs/2007.12173)
- **Guided Policy Optimization (preprint 2025)** trains a "possibly good" teacher that stays within the learner's imitable region, citing the imitation gap as a known failure. — [arXiv 2505.15418](https://arxiv.org/pdf/2505.15418v2)
- **Joint RL + teacher-KL from scratch (Radosavovic 2024) [locomotion]:** the student is trained with PPO plus λ·KL to the teacher, λ annealed to 0 by mid-training. Ablations found joint teacher imitation + RL beneficial. — [arXiv HTML v2](https://arxiv.org/html/2303.03381v2)
- **Concurrent estimation (Ji et al., RA-L 2022) [locomotion]:** a policy and an explicit state estimator (base velocity, foot height, contact probability) are trained concurrently. This beat both implicit estimation and sequential training on tracking, robustness and training time. — [arXiv 2202.05481](https://arxiv.org/abs/2202.05481)
- **HIM, Hybrid Internal Model (Long et al., ICLR 2024) [locomotion]:**
  - There is no privileged teacher. A history encoder outputs an explicit velocity estimate plus an implicit latent, trained contrastively to match the embedding of the robot's successor state (the "simulated robot response"). It is trained jointly with PPO from proprioception only.
  - The authors report robustness to noise, better sample efficiency, and only 1 hour of training on one RTX 4090.

  — [arXiv 2312.11460](https://arxiv.org/abs/2312.11460v1); [ICLR poster](https://iclr.cc/virtual/2024/poster/19306)
- **DreamWaQ (Nahrendra et al., ICRA 2023) [locomotion]:** a context-aided estimator (β-VAE latent + velocity estimate) is trained jointly with an asymmetric actor-critic PPO policy. There is no separate distillation phase. — [arXiv 2301.10602](https://arxiv.org/abs/2301.10602)
- **A-RMA (Kumar et al., IROS 2022, "Adapting RMA for bipedal robots") [locomotion]:** after standard RMA, the base policy is fine-tuned with model-free RL while consuming the adaptation module's imperfect estimate, to compensate for estimation error. Not re-verified in this session. — [arXiv 2205.15299](https://arxiv.org/abs/2205.15299)
- **Teacher-student with an on-policy student and a TCN history encoder (Lee et al., Science Robotics 2020) [locomotion]** is the canonical precedent for the project's TCN-50 student. — [arXiv 2010.11251](https://arxiv.org/abs/2010.11251)
- **Miki et al., Science Robotics 2022 [locomotion]:** the student is trained with action imitation plus a reconstruction (belief decoder) loss on privileged information. — [arXiv 2201.08117](https://arxiv.org/abs/2201.08117)
- **RMA in manipulation:**
  - **Liang, Ellis, Henriques (CVPR 2024) [manipulation]:** RMA with depth perception on four ManiSkill2 tasks with hundreds of YCB/EGAD objects, including unseen EGAD objects. It beat automatic domain randomization and vision-based policies on generalization and sample efficiency. They also propose category/instance dictionaries as a "geometry-aware proxy". — [arXiv 2312.04670](https://arxiv.org/abs/2312.04670v2); [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Liang_Rapid_Motor_Adaptation_for_Robotic_Manipulator_Arms_CVPR_2024_paper.html)
  - **Hora (Qi, Kumar, Calandra, Ma, Malik, CoRL 2022) [manipulation]:** RMA for fingertip in-hand rotation. Extrinsics cover local shape, mass and size, estimated online from proprioceptive history only. The policy transferred to rotate "dozens of objects with diverse sizes, shapes, and weights" without fine-tuning. — [arXiv 2210.04887](https://arxiv.org/abs/2210.04887); [PMLR](https://proceedings.mlr.press/v205/qi23a.html)
- **"Learning a Universal Human Prior":** no paper with this title relevant to history-based adaptation was identified. See Gaps.

### Inferences
- **Why the project's RMA students trail end-to-end memory by ~10 pts and the teacher by 7–12 pts.** Each point below maps to a known failure mode.
  1. **Realizability gap.** A 64-d PointNet code encodes geometry the disk interaction may never reveal (e.g., tool parts that never touch the disk). MSE regression then outputs a conditional mean that can be off-manifold for the policy. ROA shows this gap is measurable (‖z^μ − z^φ‖) and largely removable.
  2. **Missing information-gathering behaviour.** The teacher knows the tool from t = 0, so it never learned the probing contacts that an end-to-end LSTM learns implicitly. This is the TGRL/ADVISOR imitation gap.
  3. **Objective mismatch.** Latent MSE weights all code dimensions equally, regardless of how sensitive the policy is to each. Action-space KL (Radosavovic) or RL fine-tuning (A-RMA) targets what matters.
  4. **Budget.** 300 student iterations is a third of the end-to-end budget.
  5. **Possible covariate shift.** This applies if student data are collected with the teacher's latent instead of the student's (worth checking in code).
- **The reset-every-step probe has a second implication.** The best policy collapses to ~15 % even with the PointNet code given, so its LSTM carries more than tool identity, likely disk-velocity, contact and phase information. An RMA student that only regresses the shape code cannot supply this unless the base policy keeps its own recurrence.
- **Integration cost:**
  - ROA is low cost: one extra history-encoder head and two MSE terms in the PPO update, a λ schedule, and alternating z^μ/z^φ rollouts, at the same env budget. It replaces the separate 300-iteration distillation.
  - RL + annealed KL to teacher is low cost: add a KL term to the PPO loss and run the teacher in inference mode on the same observations.
  - TGRL is moderate cost: it needs a second, reward-only policy trained in parallel.
  - HIM and DreamWaQ are moderate cost: an added contrastive or VAE head on the history encoder, trained jointly.
- **Concrete experiment (highest priority).** Retrain the pointnet64_xyz teacher with ROA, using a TCN-50 or LSTM history estimator and λ ramped 0→1 over iterations 300–600 of the 1,000. Deploy with z^φ only. Report held-out success and ‖z^μ − z^φ‖ against current RMA, end-to-end memory (54 %) and the teacher (72 %).
- **Second experiment.** Initialize the existing RMA student and fine-tune with PPO plus λ·KL(student‖teacher), λ annealed 1→0 over 300 iterations (Radosavovic/A-RMA style). A TGRL-style adaptive λ is the stronger variant.

### Gaps
- No paper found directly compares RMA, ROA and end-to-end recurrent PPO on unseen manipulated objects or tools. Liang et al. and Hora compare against ADR and vision baselines, not against an end-to-end LSTM, as far as the retrieved text shows.
- ROA's evidence is a single simulation table on a legged manipulator. Its reuse in later Pathak-lab work (e.g., Extreme Parkour, ICRA 2024) is believed but was not verified in this session.
- "Learning a Universal Human Prior" could not be matched to an adaptation paper. It may refer to a humanoid motion-prior paper such as PULSE (ICLR 2024), which is not about history-based adaptation. Needs clarification from the requester.
- "Rapid locomotion adaptation variants" was interpreted as A-RMA and ROA. Margolis et al., "Rapid Locomotion via RL" (RSS 2022), was not checked.

## 3. Meta-RL with latent context (PEARL, VariBAD, ProMP) and contrastive/representation objectives for history encoders, including manipulation use

### Takeaway
Classic latent-context meta-RL generalizes poorly to held-out manipulation tasks: PEARL reached 13 % on ML10 and 22 % on ML45 meta-test in Meta-World. PEARL and its successors also assume off-policy learners and multi-episode task exposure. The transferable parts are cheap self-supervised objectives on the history encoder, run alongside PPO:
- VariBAD-style decoding of future transitions,
- HIM-style contrastive matching to successor states,
- CPC-style prediction.

### Cited Findings
- **Meta-World (Yu et al., CoRL 2019) [manipulation], meta-test success:**

  | Method | ML10 | ML45 |
  |---|---|---|
  | RL² | 35.8 % | 33.3 % |
  | MAML | 31.6 % | 39.9 % |
  | PEARL | 13 % | 22 % |

  RL²'s meta-train success on ML10 was 86.9 %. The text and table disagree on which method leads (garbled PDF extraction; table values taken). — [arXiv 1910.10897](https://arxiv.org/pdf/1910.10897)
- **PEARL (Rakelly et al., ICML 2019):** an off-policy (SAC) meta-RL method with a probabilistic, permutation-invariant context encoder over transitions. — [arXiv 1903.08254](https://arxiv.org/abs/1903.08254)
- **VariBAD (Zintgraf et al., ICLR 2020):** a recurrent VAE encoder whose posterior is trained to decode past and future rewards and transitions. The policy conditions on the posterior (Bayes-adaptive). — [arXiv 1910.08348](https://arxiv.org/abs/1910.08348)
- **Trajectory-contrastive learning for context-based meta-RL** exists as an explicit line of work (Fu et al., preprint 2021). — [arXiv 2103.06386](https://arxiv.org/pdf/2103.06386)
- **HIM [locomotion]:** a contrastive objective between the history embedding and the successor-state embedding, trained jointly with PPO in Isaac Gym. The authors report noise robustness and sample-efficiency gains from batch-level contrastive information. — [arXiv 2312.11460](https://arxiv.org/abs/2312.11460v1)
- **CPC (van den Oord et al., 2018, preprint)** is the generic contrastive predictive objective on sequence representations. — [arXiv 1807.03748](https://arxiv.org/abs/1807.03748)
- **Push-Net (Li, Lee, Hsu, RSS 2018) [manipulation, planar pushing]:**
  - An LSTM over push history plus an auxiliary objective estimating the object's centre of mass. It was trained only in simulation and was robust on many objects on Fetch and Kinova arms. — [RSS PDF](https://adacomp.comp.nus.edu.sg/wp-content/uploads/2018/06/rss18push.pdf); [RSS proceedings](https://www.roboticsproceedings.org/rss14/p24.html)
  - A JAIST follow-up found Push-Net "far from accurate" when adapted. It used a separate recurrent physical-property estimator for centre of mass instead. — [CASE 2021](https://dspace02.jaist.ac.jp/dspace/bitstream/10119/17574/1/CASE21_0085_FI.pdf)

### Inferences
- **PEARL and ProMP are unlikely to help.** PEARL needs off-policy SAC and a context gathered over episodes. Its permutation-invariant encoder throws away temporal order, which matters for contact sequences. Its held-out manipulation generalization was worst in Meta-World. ProMP (gradient-based meta-RL) needs test-time policy-gradient steps, which do not fit within-episode adaptation.
- **VariBAD is the meta-RL method most compatible with PPO.** Its core is "recurrent belief + decoder predicting future transitions". In this project that reduces to an auxiliary loss on the LSTM predicting next disk displacement and rotation (and reward) over k steps. This is cheap (one MLP head, one MSE term) and on-policy compatible.
- **Contrastive objectives (HIM/CPC) suit 16,384 envs.** Large minibatches give many negatives for free.
- **Concrete experiment.** Add a VariBAD/HIM-style head to the end-to-end LSTM (no PointNet input at deployment). For HIM, contrast h_t with an encoding of the next disk state; for VariBAD, regress the disk pose change at t+1…t+5. Use a weight sweep {0.1, 1.0} relative to the value loss. Compare held-out success against 54 %.

### Gaps
- No manipulation paper was found that applies VariBAD- or HIM-style objectives with PPO at thousands of envs and reports generalization to unseen objects.
- ProMP (Rothfuss et al., ICLR 2019) was not retrieved. Its incompatibility argument above is an inference from its gradient-based design.
- Whether VariBAD's original implementation backpropagates RL gradients into the encoder was not verified.

## 4. World models (DreamerV3, TD-MPC2) and explicit system identification for adaptation to new bodies or tools

### Takeaway
DreamerV3 and TD-MPC2 are strong general learners, but they are off-policy, replay-based and tuned for few environments. Their multi-embodiment results use task embeddings, not inference of unseen dynamics from history, so a switch is costly and poorly matched to 16,384-world PPO. Two parts transfer cheaply:
- a predictive world-model loss as an auxiliary on the PPO recurrent state;
- explicit identification (UP-OSI style) of a few interpretable, identifiable tool quantities instead of a 64-d shape code.

### Cited Findings
- **TD-MPC2 (Hansen, Su, Wang, ICLR 2024):** a decoder-free latent world model with planning, evaluated on 104 tasks across DMControl, Meta-World, ManiSkill2 and MyoSuite with one hyperparameter set. A single 317M-parameter model handles 80 tasks across embodiments and action spaces. — [arXiv 2310.16828](https://arxiv.org/abs/2310.16828v2)
- **DreamerV3 (Hafner et al., Nature 2025; arXiv 2023):** one configuration across 150+ tasks, and the first to collect Minecraft diamonds from scratch. Bigger models monotonically improve final performance and data efficiency. — [arXiv 2301.04104](https://arxiv.org/abs/2301.04104); [Scientific American](https://www.scientificamerican.com/article/google-deepmind-taught-itself-to-play-minecraft/)
- **Scaffolder (Hu et al., ICLR 2024 spotlight):** a model-based RL method that gives the world model, critic, reward estimator and representation learning privileged sensors during training, while the policy uses only target sensors. It generally beat baselines on the 10-task S3 robotic suite and often matched policies with test-time privileged sensors. — [arXiv 2405.14853](https://arxiv.org/html/2405.14853v1); [ICLR](https://iclr.cc/virtual/2024/poster/19090)
- **UP-OSI (Yu, Tan, Liu, Turk, RSS 2017):** a universal policy conditioned on physical parameters, plus an online system-identification network that predicts those parameters from history. This is explicit-parameter RMA before RMA. — [arXiv 1702.02453](https://arxiv.org/abs/1702.02453)
- **Ji et al. 2022 [locomotion]:** explicitly estimating physically meaningful quantities concurrently with the policy beat implicit estimation and sequential training. — [arXiv 2202.05481](https://arxiv.org/abs/2202.05481)
- **Liang et al. (CVPR 2024) [manipulation]** use category/instance dictionaries as a "geometry-aware proxy" for object identity in RMA. — [arXiv 2312.04670](https://arxiv.org/abs/2312.04670v2)

### Inferences
- **Full Dreamer/TD-MPC2 is unlikely to help here.**
  - Both rely on replay and a high update-to-data ratio, so they do not exploit 16,384 parallel worlds the way PPO does.
  - Their unseen-embodiment results do not show history-based identification of unseen tools.
  - Porting to mjlab/RSL-RL would replace the whole learner (high cost).
- **Explicit sysid targets for rigid tools.** Candidates are contact-face normal and offset, tool-tip position relative to the gripper, and the local curvature at the current contact point. These are more identifiable from disk-push history than a global 64-d PointNet code, because they are revealed by contact. This directly addresses the realizability gap from question 2.
- **Concrete experiment.** Define 3–6 contact-local tool descriptors computable from the tool mesh at the current contact. Train (a) an LSTM-PPO policy with an auxiliary head predicting them (concurrent estimation), and (b) an RMA/ROA variant where they replace the PointNet code as the privileged latent. Compare held-out success and per-step prediction error over the episode, which should fall after first contact.

### Gaps
- No evidence was found of DreamerV3 or TD-MPC2 adapting to unseen tools or objects from within-episode history in manipulation.
- Scaffolder's specific representation-learning ablations, and whether its tasks include tool use, were not checked.

## 5. Auxiliary losses on the recurrent state as a cheap way to improve memory

### Takeaway
Auxiliary losses on the recurrent state are the cheapest, best-supported lever. Supporting evidence:
- Pushing-specific evidence that LSTM memory helps [manipulation]: Peng et al. 2018 (real success LSTM 0.89 vs feed-forward + history 0.70); Push-Net with a centre-of-mass auxiliary.
- Direct evidence that recurrent manipulation policies implicitly identify object properties, and that this identification grows with training diversity: OpenAI Rubik's cube probes rose from about 0.68 to 0.83 accuracy with ADR entropy.
- Locomotion and memory-benchmark evidence that explicit prediction heads or reconstruction losses improve memory policies.

Adding heads that predict the shape code, contact-local geometry and next disk motion from the LSTM state costs a few lines in the PPO update.

### Cited Findings
- **Peng, Andrychowicz, Zaremba, Abbeel, ICRA 2018 [manipulation, puck pushing on Fetch]:**

  | Policy | Sim success | Real success |
  |---|---|---|
  | LSTM | 0.91 | 0.89 (28 trials) |
  | FF without randomization | 0.51 | 0.0 |
  | FF | 0.83 | 0.67 |
  | FF + history | 0.87 | 0.70 |

  LSTM and FF+history were comparable in simulation, but the LSTM transferred better. The setup randomized 95 dynamics parameters (link and puck mass, friction, damping, gains, timestep, noise). Training used RDPG + HER, which is off-policy, with an "omniscient critic" that receives the dynamics parameters while the policy infers them from LSTM memory. — [ar5iv 1710.06537](https://ar5iv.labs.arxiv.org/html/1710.06537); [arXiv](https://arxiv.org/abs/1710.06537)
- **OpenAI, "Solving Rubik's Cube with a Robot Hand" (preprint 2019) [manipulation]:**
  - **Probing:** probes on the LSTM hidden and cell state predicted cube size, time step, gravity and cube mass. Accuracy started near chance and rose above 80 % for cube size, while cube mass reached 50–60 %.
  - **Effect of ADR:** cube-size probe accuracy rose with ADR entropy: Small 0.68, Medium 0.75, Large 0.79, XL 0.83.
  - **Perturbations:** resetting the hidden state mid-episode made time-to-completion "spike up significantly". Re-sampling dynamics mid-episode caused a spike then recovery, with a higher failure risk.

  — [ar5iv 1910.07113](https://ar5iv.labs.arxiv.org/html/1910.07113); [OpenAI blog](https://openai.com/index/solving-rubiks-cube)
- **Push-Net [manipulation]:** an LSTM over push history plus an auxiliary centre-of-mass estimation objective, for pushing objects with unknown physical properties. — [RSS PDF](https://adacomp.comp.nus.edu.sg/wp-content/uploads/2018/06/rss18push.pdf)
- **Memory Gym:** Transformer-XL beat GRU on finite tasks only with an auxiliary observation-reconstruction loss. — [arXiv 2309.17207](https://arxiv.org/html/2309.17207v3)
- **UNREAL (Jaderberg et al., ICLR 2017)** and **Mirowski et al. (ICLR 2017; depth prediction and loop-closure auxiliaries)** are the canonical demonstrations that auxiliary tasks on a recurrent agent's state improve RL. — [arXiv 1611.05397](https://arxiv.org/abs/1611.05397); [arXiv 1611.03673](https://arxiv.org/abs/1611.03673)
- **Concurrent explicit estimation (Ji 2022) [locomotion]:** beat implicit and sequential estimation. — [arXiv 2202.05481](https://arxiv.org/abs/2202.05481)
- **Miki 2022 [locomotion]:** a belief decoder reconstructs privileged information from the recurrent belief. — [arXiv 2201.08117](https://arxiv.org/abs/2201.08117)
- **HIM [locomotion]:** a successor-state contrastive auxiliary. — [arXiv 2312.11460](https://arxiv.org/abs/2312.11460v1)
- **Asymmetric actor-critic (Pinto et al., RSS 2018) [manipulation]:** the critic gets full state while the actor gets partial observations, which improved learning across simulated tasks and transferred sim-to-real. — [arXiv 1710.06542](https://arxiv.org/abs/1710.06542)
- **Peng 2018** used the same idea, an omniscient critic, in pushing. — [ar5iv 1710.06537](https://ar5iv.labs.arxiv.org/html/1710.06537)

### Inferences
- **Diagnostic first (zero training cost).** Fit linear and MLP probes from the frozen LSTM states of the 54 % and 72 % policies to (a) the PointNet code, (b) contact-local tool descriptors and (c) disk velocity, as a function of time-in-episode. This follows the OpenAI Rubik's analysis. If tool information rises after first contact but stays low on held-out tools, an auxiliary loss is the right fix. If it is already high, the bottleneck is the policy head, not identification.
- **Cheap auxiliaries for RSL-RL.**
  - Add heads on h_t that predict the PointNet code (stop-gradient target), contact-local descriptors, and the next-k disk displacements.
  - Add the weighted MSE to the PPO loss. Gradients flow into the LSTM; the extra cost is under 5 % of compute.
  - Targets come from the simulator through an extra observation group, the same mechanism as privileged critic observations.
  - At deployment the policy uses only history: no shape input, no teacher, no second phase.

  This is "RMA without the distillation step", and it keeps the end-to-end memory that currently beats RMA by ~10 pts.
- **Asymmetric critic.** If the critic does not already receive the PointNet code, disk velocity and contact state, add them. RSL-RL supports separate critic observations, so this is near-zero cost. The evidence is from pushing (Peng 2018) and image-based manipulation (Pinto 2018).
- **Concrete experiment.** Run an end-to-end LSTM-256 with no shape input, plus auxiliary heads {PointNet code, next-5-step disk displacement}, at weight ∈ {0.1, 0.5}. Use 1,000 iterations and the same seeds. The target is to beat 54 % and close part of the gap to 72 % without shape input at test time. Repeat with the PointNet input kept (72 % policy plus auxiliaries).
- **Cross-cutting priority list for this project** (cost vs expected gain, drawing on all five questions):
  1. Hidden-state probes (diagnostic).
  2. Asymmetric privileged critic, if absent.
  3. Auxiliary prediction heads on the LSTM (shape code, contact-local descriptors, next disk motion).
  4. ROA instead of two-phase RMA.
  5. RL fine-tuning of the RMA student with annealed or adaptive teacher-KL (Radosavovic/A-RMA/TGRL).
  6. HIM/VariBAD-style contrastive or predictive history objectives.
  7. Small causal transformer (K = 16–64) or GRU + attention.

  Low expected value: AdA, Algorithm Distillation, Decision Transformer, PEARL/ProMP, and full DreamerV3/TD-MPC2. Separately, the OpenAI ADR probes and AdA scaling both say training-distribution breadth (more than 16 tools) drives in-context identification, a lever independent of architecture.

### Gaps
- No study was found that quantifies auxiliary-loss gains for a PPO recurrent policy on unseen manipulated objects or tools at thousands of envs. Evidence is from pushing with off-policy RDPG (Peng), supervised pushing models (Push-Net), dexterous manipulation probes (OpenAI), and locomotion.
- Exact RSL-RL 5 APIs (separate critic observation groups, recurrent truncated BPTT length, any built-in distillation/student-teacher runner) were not verified in this session. Check the repo before implementation.
- The Rubik's cube paper reports no memory vs feed-forward comparison in its meta-learning section.
