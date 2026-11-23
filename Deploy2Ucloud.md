# Deploy2Ucloud — running a local GitHub repo as a UCloud job

A generic guide for taking a repository you work on locally (VS Code + GitHub)
and running it as a compute job on UCloud (cloud.sdu.dk, DeiC Interactive HPC
SDU/K8s). Written from a real setup in November 2026; UCloud's UI changes, so
treat labels as "should look like this" and check before relying on them.

---

## 1. Pick how the code gets onto UCloud

| Situation | Method | Needs credentials on UCloud? | GPU time used |
| --- | --- | --- | --- |
| Public repo | `git clone https://…` in the Files terminal | No | None |
| Private repo, no tokens allowed | **git bundle** upload (section 3B) | No | None |
| Private repo, you may create a deploy key / token | `git clone` with a read-only deploy key or fine-grained token | Yes — you type it, never commit it | None |
| You want to edit live on the GPU | VS Code **Remote-SSH** into a job (section 7) | SSH public key only | Yes, while connected |
| Folder sync instead of git | Files → File synchronization (Syncthing) | No | None — **experimental**, limited providers |
| Containerised app | Build image → Files → Registries → push | Provider API token | None to push |

Default recommendation: **do all git work in the Files terminal (CPU, no GPU
hours), and start a GPU job only to run code that is already in place.**

---

## 2. One-time preparation

### On UCloud
1. **Choose the workspace/project** (top-right selector). Check Resource
   allocations on the dashboard: which machine types it has (e.g.
   `gpu-nvidia-b200`) and how many GPU-hours and GB are left.
2. **Create a working folder** in your drive: Files → your drive →
   Create folder (e.g. `myproj`). Non-admin members usually cannot create new
   project drives, but can create folders in *Member Files*.
3. *(Optional)* Resources → **SSH keys** → add your public key, if you want
   SSH / VS Code Remote-SSH access to jobs.

### In the repository (locally)
- Put deployment scripts under e.g. `deploy/ucloud/`:
  - `setup.sh` — creates the environment (venv/uv/conda), idempotent, safe to
    re-run.
  - `run.sh <stage>` — runs one stage, writes a timestamped log.
  - `batch.sh` — non-interactive entry point for batch jobs.
- Keep **outputs, environments and caches outside the git tree or in
  `.gitignore`**, and write them under `/work/<folder>/…` so they persist.
- Install **system packages** your code needs (see section 8, "Containers are
  fresh") in `setup.sh` or an initialization script — not by hand each time.
- Make scripts refuse to overwrite existing results.
- Commit and push everything you want on UCloud. **Uncommitted changes are not
  in a clone or a bundle.**

---

## 3. Getting the code there

Open **Files → your drive → Open terminal**. This is a CPU terminal with
`git`, internet access and your drive mounted. In testing it did not appear in
the project's job list or use GPU hours (verify billing on your own project).

> Path note: in the Files terminal your drive is mounted as
> `/work/<Drive name>/<folder>` (e.g. `/work/FilipBenjaminMilak#1080/myproj`).
> In a GPU job where you add the folder under Storage, it is
> `/work/<folder>`. Same files, different path — quote paths containing `#`.

### A. Public repo
```bash
cd "/work/<Drive name>/myproj"
git clone https://github.com/<owner>/<repo>.git
```

### B. Private repo without tokens — git bundle
Locally, in the repo:
```bash
git bundle create <repo>.bundle --all
```
Upload `<repo>.bundle` with Files → `myproj` → **Upload files**, then in the
Files terminal:
```bash
cd "/work/<Drive name>/myproj"
git bundle verify <repo>.bundle
git clone <repo>.bundle <repo>
git -C <repo> log -1 --oneline        # confirm the commit
```
Updating later: make a new bundle, upload it over the old one, then
```bash
git -C <repo> pull ../<repo>.bundle <branch>
```

### C. Private repo with a deploy key or token
Only if you are allowed to create one. Use **read-only**, repo-scoped
credentials, type them yourself, and never store them inside the repository
or a bundle.

---

## 4. Creating the job

Apps → **Terminal** (Development category). Field by field:

| Field | What to set |
| --- | --- |
| Flavor / Version | Ubuntu, latest (e.g. Nov2026) |
| Job name | Something descriptive (`myproj check+smoke`) |
| Hours | Expected run time + margin. The job is **killed** at the limit. |
| Machine type | e.g. `gpu-nvidia-b200`; then a **size slider**: MIG fractions (1/7 … of one GPU) up to 8 GPUs |
| Storage → Folder #1 | Your working folder → appears as `/work/<folder>` |
| SSH access | Enable only if you will connect via SSH (needs a key in Resources) |
| Public link / Public IP | Leave empty unless you serve something — **anyone with the link can reach it** |
| Enable tmux | **On** for interactive runs (survives closing the browser tab) |
| Initialization | Optional `.sh` run at start-up (e.g. install system libraries) |
| Batch processing | Optional `.sh` to run unattended (e.g. `deploy/ucloud/batch.sh`) |
| Extra options | Arguments passed to the init / batch script |

Before pressing **Submit**, read **Est. cost** (in GPU-hours) and **Balance**
on the right. Example: a 1/7 B200 slice for 2 h was estimated at 0.29
GPU-hours; a full GPU costs roughly 7× that per hour, 8 GPUs 8× more again.

### Interactive vs batch
- **Interactive** (no batch script): open the job → **Open terminal** →
  `cd /work/<folder>/<repo>` → run stages by hand. Good for setup and first
  checks.
- **Batch**: the job runs your script and is meant to end when it finishes —
  best for long training. Confirm on the first run that it really stops.

---

## 5. Running and monitoring

```bash
cd /work/<folder>/<repo>
bash deploy/ucloud/setup.sh            # first job / after dependency changes
bash deploy/ucloud/run.sh check        # fast correctness checks
bash deploy/ucloud/run.sh smoke        # tiny training run
```
- Logs: keep a timestamped log per stage, check with `tail -n 40 <log>`.
- GPU: `nvidia-smi` (utilisation, memory). On a MIG slice it shows e.g.
  `MIG 1g.23gb`.
- Remaining time: on the job's UCloud page (Time allocation); extend with
  +1 / +8 / +24 if needed (uses more allocation).
- The job page also shows CPU/memory/network graphs and messages.

---

## 6. Results and stopping

- Everything written under `/work/<folder>` stays in your drive after the job
  ends. Browse or download it from Files, or inspect it later in the Files
  terminal (no GPU needed).
- Each job also gets `Jobs/<App>/<job id>/` in your drive with
  `stdout-0.log`, `job-0.sh` and `JobParameters.json`.
- **Stop the job** as soon as you are done: job page → **Stop application**
  → it changes to **Hold to confirm** — press and hold until it stops.
- **Run again** on a finished job re-opens the form with the same
  parameters; **Import** on the form loads a saved `JobParameters.json`.

---

## 7. Optional: VS Code Remote-SSH into a job

1. Add your public key under Resources → SSH keys.
2. Submit the job with **SSH access: Enabled**.
3. The job page shows a command like `ssh ucloud@ssh.cloud.sdu.dk -p <port>`.
   Add it to `~/.ssh/config` and connect with the Remote-SSH extension.
4. The port changes every job. **The GPU allocation is billed the whole time
   the job runs**, including while you type — prefer editing locally.

---

## 8. Warnings and precautions

### Cost
- **Billing is wall-clock, not usage.** An idle GPU job costs the same as a
  busy one. Stop jobs immediately when a stage finishes or fails.
- Start on the **smallest machine size** (MIG slice) for setup and checks;
  move to a full GPU only for real training, and only if memory or speed
  requires it.
- Set a **tight time limit**, but long enough for the stage: a job killed at
  its limit loses everything not yet written to `/work`. Save checkpoints
  regularly and know how to resume.
- Don't use the GPU job for editing, git, uploads or reading results — use
  your laptop and the Files terminal.

### Containers are fresh every job
- Only `/work/<mounted folders>` persists. **`apt-get install`, files in
  `$HOME`, `/tmp` and caches outside `/work` are lost** when the job ends.
- `sudo` works without a password inside the Terminal app container.
- Example from practice: MuJoCo with EGL rendering needed
  `sudo apt-get install -y libegl1 libgl1 libopengl0` in every new job.
  Put such lines in `setup.sh` or an Initialization script.
- Environments (venv/uv/conda) **contain absolute paths**. Build them inside
  the GPU job where the folder is at `/work/<folder>`, not in the Files
  terminal where the path differs, and always mount the same folder name.
- **Save as flavor** keeps a container's installed software, but **not**
  `/work`. **Cache installed dependencies** (under Initialization) skips the
  init script entirely on later runs — including any `git pull` in it.

### Code and data
- A bundle or clone contains **committed** files only; `.gitignore`d data,
  weights and `.env` files must be uploaded separately (and deliberately).
- A bundle created with `--all` contains the **full history**: any secret
  ever committed is in it. Check before uploading.
- Note the commit you run (`git log -1 --oneline`) in every report.
- Never overwrite or delete existing results, environments or scenario files
  from a job; scripts should refuse to.

### Security and access
- Never type or store GitHub tokens, SSH private keys or passwords in the
  repository, job parameters or logs.
- Public links and public IPs make a job reachable by **anyone** who has the
  link or address.
- Only project admins can create project drives and container repositories;
  ask an admin rather than working around it.
- Charge the right project: an allocation granted for one research project
  may not be meant for another — check before using it.

### Reliability
- Use tmux for interactive runs (`tmux attach` to return).
- Some UCloud features are labelled **beta/experimental** (Kubernetes,
  Syncthing). Keep separate backups of important data.
- The UI may differ from this guide; if a field is missing, look before
  guessing.

---

## 9. Checklist

- [ ] Right project selected; allocation and storage checked
- [ ] Code committed and pushed; bundle or clone updated in the Files terminal;
      commit noted
- [ ] Folder mounted; paths use `/work/<folder>`
- [ ] Smallest sufficient machine size; tight time limit; est. cost read
- [ ] System packages handled by `setup.sh` / init script
- [ ] tmux on (interactive) or batch script set (unattended)
- [ ] Outputs and checkpoints go to `/work/<folder>`
- [ ] Job stopped (Hold to confirm) as soon as the stage ends
