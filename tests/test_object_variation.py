"""Check protocol v13: training disks that differ from world to world.

The configuration tests need MuJoCo Menagerie's ``panda_nohand.xml`` (``PANDA_XML``)
and mjlab, the environment tests also Warp (all are there on UCloud).
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from effector_geometry.contact_starts import (  # noqa: E402
    rim_clearance,
    save_contact_starts,
    shift_for_radius,
)
from effector_geometry.mjlab_scene import (  # noqa: E402
    DISK,
    OBJECT_HALF_HEIGHT,
    PushedObject,
    disk_spec,
    mesh_parts,
)
from effector_geometry.object_variation import (  # noqa: E402
    OBJECT_COLUMNS,
    STANDARD_OBJECT,
    ObjectRanges,
    disk_constants,
    sample_objects,
)
from effector_geometry.paths import path_points  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def panda_xml():
    path = os.environ.get("PANDA_XML")
    if not path or not Path(path).is_file():
        pytest.skip("Set PANDA_XML to MuJoCo Menagerie's panda_nohand.xml")
    return Path(path)


def load(name):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_samples_fill_the_ranges_and_respect_a_tools_limit():
    ranges = ObjectRanges()
    objects = sample_objects(20000, ranges, generator=torch.Generator().manual_seed(0))
    assert objects.shape == (20000, len(OBJECT_COLUMNS))
    for i, name in enumerate(OBJECT_COLUMNS):
        low, high = getattr(ranges, name)
        assert low * 0.999 <= objects[:, i].min() and objects[:, i].max() <= high * 1.001
        assert low < STANDARD_OBJECT[i] < high  # the standard disk lies inside
        middle = (low + high) / 2 if name == "radius" else (low * high) ** 0.5
        assert objects[:, i].median().item() == pytest.approx(middle, rel=0.03)
    # Floor and tool friction are drawn separately.
    assert abs(torch.corrcoef(objects[:, 2:].T)[0, 1].item()) < 0.03
    limit = torch.tensor([0.04, 0.0325]).repeat(5000)
    capped = sample_objects(10000, ranges, limit, torch.Generator().manual_seed(1))[:, 0]
    assert capped[1::2].max() <= 0.0325 and capped[::2].max() > 0.039
    with pytest.raises(ValueError):
        sample_objects(2, ranges, torch.tensor([0.04, 0.01]))


def test_the_ranges_end_at_the_v11_size_and_physics_probes():
    from effector_geometry.probes import OBJECTS
    from effector_geometry.protocol import VARIED_PROBE_SETS

    ranges = ObjectRanges()
    assert ranges.radius == (
        OBJECTS["object_disk_small"].size[0], OBJECTS["object_disk_large"].size[0])  # fmt: skip
    assert ranges.mass == (OBJECTS["object_light"].mass, OBJECTS["object_heavy"].mass)
    frictions = (OBJECTS["object_slippery"].friction, OBJECTS["object_grippy"].friction)
    assert ranges.floor_friction == ranges.tool_friction == frictions
    # The other probes change the shape, which training never does.
    assert all(OBJECTS[p].shape == "cylinder" for p in VARIED_PROBE_SETS["seen kinds"])
    assert all(OBJECTS[p].shape != "cylinder" for p in VARIED_PROBE_SETS["new shapes"])


@pytest.mark.parametrize("radius, mass", [(0.03, 0.1), (0.02, 0.05), (0.04, 0.3), (0.025, 0.2)])
def test_disk_constants_are_those_mujoco_compiles(radius, mass):
    model = disk_spec(PushedObject(size=(radius,), mass=mass)).compile()
    c = disk_constants(torch.tensor([radius]), torch.tensor([mass]), OBJECT_HALF_HEIGHT)
    assert c["inertia"][0].tolist() == pytest.approx(model.body_inertia[1], rel=1e-5)
    assert c["invweight"][0].tolist() == pytest.approx(model.body_invweight0[1], rel=1e-5)
    per_dof = c["invweight"].repeat_interleave(3, dim=1)[0].tolist()
    assert per_dof == pytest.approx(model.dof_invweight0, rel=1e-5)
    assert c["rbound"].item() == pytest.approx(model.geom_rbound[0], rel=1e-5)
    assert c["half"][0].tolist() == pytest.approx(model.geom_aabb[0, 3:], rel=1e-5)


def test_shifted_contact_starts_keep_the_gap_to_the_rim():
    # Straight and both bends; a tool point 3 mm behind the recorded rim, on the path line.
    params = torch.tensor(
        [
            [0.52, 0.0, 0.0, 0.14, 0.0],
            [0.5, 0.03, 0.0, 0.16, 0.045],
            [0.54, -0.04, 0.0, 0.12, -0.04],
        ]
    )
    ahead = path_points(params, 1025)
    distance = torch.linalg.vector_norm(ahead - ahead[:, :1], dim=-1)
    index = (distance - 0.02).abs().argmin(dim=1)
    direction = ahead[torch.arange(3), index] - ahead[:, 0]
    direction /= torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    tool = (params[:, :2] - direction * 0.033)[:, None]
    for radius in (0.02, 0.03, 0.04):
        shifted = shift_for_radius(params, torch.full((3,), radius))
        gap = rim_clearance(tool, torch.zeros(3, 1), shifted[:, :2], 0.03, radius)
        assert gap.tolist() == pytest.approx([0.003] * 3, abs=1e-4)
        assert torch.equal(shifted[:, 2:], params[:, 2:])  # the same path, moved
    assert torch.equal(shift_for_radius(params, torch.full((3,), 0.03)), params)


def varied_cfg(num_envs=8, tools=(15, 3), **kwargs):
    from effector_geometry import generate
    from effector_geometry.pushing_task import pushing_cfg

    args = dict(num_envs=num_envs, task="path", tools=[generate(s) for s in tools],
                geometry_obs="pointnet64_xyz", point_augmentation=True, path_reward="limit",
                privileged_critic=True, object_ranges=ObjectRanges())  # fmt: skip
    return pushing_cfg(panda_xml(), **(args | kwargs))


def test_only_the_critic_is_told_the_disk_and_evaluation_refuses_variation():
    pytest.importorskip("mjlab")
    plain, varied = varied_cfg(object_ranges=None), varied_cfg()
    assert list(varied.observations["actor"].terms) == list(plain.observations["actor"].terms)
    critic = list(varied.observations["critic"].terms)
    assert set(critic) - set(plain.observations["critic"].terms) == {"object"}
    assert critic[-1] == "tool_geometry"  # PointNet reads the trailing entries
    assert "objects" not in plain.events and varied.events["objects"].mode == "startup"
    assert len(varied.events["objects"].params["max_radius"]) == 2
    with pytest.raises(ValueError):
        varied_cfg(scenarios=[[0.52, 0.0, 0.0, 0.14, 0.0]], point_augmentation=False,
                   path_reward="base")  # fmt: skip
    with pytest.raises(ValueError):
        varied_cfg(pushed_object=PushedObject(size=(0.02,)))


def test_a_tool_without_room_for_a_large_disk_gets_a_smaller_limit():
    pytest.importorskip("mjlab")
    from effector_geometry.mjlab_scene import start_posture
    from effector_geometry.protocol import protocol_tool
    from effector_geometry.pushing_task import largest_start_radius

    xml, ranges = panda_xml(), ObjectRanges()
    limits = {}
    for seed in (100, 1085):  # 1085 is the only tool of the stretched bank without room
        tool = mesh_parts(protocol_tool(seed))
        limits[seed] = largest_start_radius(xml, tool, start_posture(xml, tool), ranges)
    assert limits[100] == 0.04 and limits[1085] == pytest.approx(0.0325)


def check_worlds(env):
    """Every world's model fields are those of its own disk, floor and tool friction."""
    import mujoco

    from effector_geometry.pushing_task import object_table

    objects, model, mj = object_table(env), env.sim.model, env.sim.mj_model
    geom = next(i for i in range(mj.ngeom) if mj.geom(i).name.endswith("disk_geom"))
    body = mj.geom_bodyid[geom]
    dofs = mj.body_dofadr[body] + torch.arange(6)
    plane = next(i for i in range(mj.ngeom) if mj.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE)
    tool = next(i for i in range(mj.nbody) if mj.body(i).name.split("/")[-1] == "tool")
    parts = [i for i in range(mj.ngeom) if mj.geom_bodyid[i] == tool]
    assert parts and not torch.allclose(objects[0], objects[1])
    for world, (radius, mass, floor, grip) in enumerate(objects.tolist()):
        own = disk_spec(PushedObject(size=(radius,), mass=mass)).compile()
        pairs = [
            (model.geom_size[world, geom], own.geom_size[0]),
            (model.geom_rbound[world, geom], own.geom_rbound[0]),
            (model.geom_aabb[world, geom].reshape(-1), own.geom_aabb[0]),
            (model.body_mass[world, body], own.body_mass[1]),
            (model.body_subtreemass[world, body], own.body_subtreemass[1]),
            (model.body_inertia[world, body], own.body_inertia[1]),
            (model.body_invweight0[world, body], own.body_invweight0[1]),
            (model.dof_invweight0[world, dofs], own.dof_invweight0),
        ]
        for got, expected in pairs:
            assert got.tolist() == pytest.approx(expected.tolist(), rel=1e-4, abs=1e-9)
        # MuJoCo uses the larger friction of two touching surfaces.
        friction = model.geom_friction[world, :, 0]
        assert max(friction[geom], friction[plane]).item() == pytest.approx(floor, rel=1e-5)
        for part in parts:
            assert max(friction[geom], friction[part]).item() == pytest.approx(grip, rel=1e-5)


def test_each_world_keeps_its_own_disk_in_the_environment():
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.pushing_task import object_table

    plain = ManagerBasedRlEnv(varied_cfg(object_ranges=None), device="cpu")
    expected = {k: v.shape[-1] for k, v in plain.reset()[0].items()}
    friction = plain.sim.model.geom_friction
    assert friction[0, :, 0].max().item() == pytest.approx(STANDARD_OBJECT[2])  # the floor
    plain.close()
    cfg = varied_cfg()
    cfg.seed = 1
    env = ManagerBasedRlEnv(cfg, device="cpu")
    obs, _ = env.reset()
    assert obs["actor"].shape[-1] == expected["actor"]
    assert obs["critic"].shape[-1] == expected["critic"] + len(OBJECT_COLUMNS)
    check_worlds(env)
    before = object_table(env).clone()
    for _ in range(5):
        obs, *_ = env.step(torch.zeros(env.num_envs, 6))
    env.reset(env_ids=torch.tensor([0, 3]))
    assert torch.isfinite(obs["critic"]).all()
    assert torch.equal(object_table(env), before)
    check_worlds(env)
    height = env.scene["disk"].data.root_link_pos_w[:, 2]
    assert height.tolist() == pytest.approx([OBJECT_HALF_HEIGHT] * env.num_envs, abs=2e-3)
    env.close()


def test_contact_starts_move_with_the_disk_in_the_environment(tmp_path):
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry import generate
    from effector_geometry.mjlab_scene import start_posture
    from effector_geometry.pushing_task import object_table

    params = torch.tensor([[0.52, 0.0, 0.0, 0.14, 0.0]])
    files = []
    for seed in (15, 3):
        tool = mesh_parts(generate(seed))
        joints = torch.tensor([list(start_posture(panda_xml(), tool).values())])
        files.append(tmp_path / f"{seed}.pt")
        save_contact_starts(files[-1], params, joints, torch.zeros(1, 7), tool.digest, {})
    cfg = varied_cfg(contact_starts=files, contact_start_probability=1.0)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    command = env.command_manager.get_term("goal")
    radius = object_table(env)[:, 0]
    start = command.params[:, 0]  # a straight path along +x: the near rim stays in place
    assert (start - radius).tolist() == pytest.approx(
        [0.52 - DISK.size[0]] * env.num_envs, abs=1e-5
    )
    centre = env.scene["disk"].data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    assert centre.tolist() == pytest.approx(start.tolist(), abs=1e-4)
    env.close()


def test_run_names_and_analyses_tell_varied_runs_apart():
    from effector_geometry.policies import policy_from_run_name
    from effector_geometry.protocol import VARIED_ARMS

    curves, objects = load("plot_training_curves"), load("analyze_object_probe")
    run = "2026-12-09_{}_abc123abc123_seed1"
    policies = {a: policy_from_run_name(run.format(s)) for a, s in VARIED_ARMS.items()}
    assert policies["varied, memory"] == policies["one disk"] == "lstm_pointnet64_xyz"
    assert policies["varied, no memory"] == "pointnet64_xyz"
    labels = [curves.arm_of(run.format(s)) for s in VARIED_ARMS.values()]
    assert len(set(labels)) == 3 and labels[0].endswith("critic+curriculum+varied objects")
    for arm, setting in VARIED_ARMS.items():
        assert objects.arm_of(f"{setting}_abc123", VARIED_ARMS) == arm


def object_summary(arms, seeds, success):
    """Summary groups; ``success`` per arm: standard disk, seen kinds, new shapes."""
    from effector_geometry.protocol import OBJECT_PROBE_NAMES, VARIED_EVAL_TOOLS, VARIED_PROBE_SETS

    def entry(arm, value):
        n = len(seeds[arm])
        values = [value + 0.01 * (i - (n - 1) / 2) for i in range(n)]
        return {"seeds": list(seeds[arm]), "straight": {"success_per_seed": values},
                "curve": {"success_per_seed": values}}  # fmt: skip

    groups = {}
    for arm, setting in arms.items():
        for tool in VARIED_EVAL_TOOLS:
            label = f"{setting}_abc123 model_999"
            groups[f"{label} on tool{tool}"] = entry(arm, success[arm][0])
            for probe in OBJECT_PROBE_NAMES:
                if probe == "object_disk_large" and tool == 600 and arm != "one disk":
                    continue  # left out for every arm, also where it was evaluated
                value = success[arm][1 if probe in VARIED_PROBE_SETS["seen kinds"] else 2]
                groups[f"{label} probe-{probe} on tool{tool}"] = entry(arm, value)
    return groups


def run_analysis(tmp_path, groups, study, name):
    analysis = load("analyze_varied_objects")
    summary, out = tmp_path / "summary.json", tmp_path / f"{name}.json"
    summary.write_text(json.dumps({"groups": groups}))
    sys.argv = ["analyze_varied_objects.py", str(summary), "--study", study, "--out", str(out)]
    analysis.main()
    return json.loads(out.read_text())


def test_the_analysis_answers_the_fixed_questions(tmp_path, capsys):
    from effector_geometry.protocol import OBJECT_STUDIES, VARIED_EVAL_TOOLS

    study = OBJECT_STUDIES["v13"]
    success = {"varied, memory": (0.88, 0.86, 0.84), "varied, no memory": (0.80, 0.70, 0.75),
               "one disk": (0.89, 0.70, 0.84)}  # fmt: skip
    # "one disk" has five seeds once v15 has run; v13 still reads its own three.
    groups = object_summary(study["arms"], study["seeds"] | {"one disk": (1, 2, 3, 4, 5)}, success)
    report = run_analysis(tmp_path, groups, "v13", "out")
    assert len(report["success"]["standard disk"]["one disk"]) == 3
    assert report["success"]["object_disk_large"]["tools"] == len(VARIED_EVAL_TOOLS) - 1
    helps = report["contrasts"]["varied training, with memory"]["results"]
    memory = report["contrasts"]["memory, varied disks"]["results"]
    assert helps["seen kinds"]["difference"] == pytest.approx(0.17)  # seeds 1-3 of "one disk"
    assert memory["seen kinds"]["difference"] == pytest.approx(0.08)
    assert report["read_outs"] == {
        "helps on seen kinds": True,
        "carries over to new shapes": False,
        "costs on the standard disk": False,
        "memory helps with an unannounced object": True,
    }
    assert "Fixed read-outs" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # never overwrites a result
        run_analysis(tmp_path, groups, "v13", "out")
    incomplete = {k: v for k, v in groups.items() if not k.endswith("on tool200")}
    with pytest.raises(SystemExit):
        run_analysis(tmp_path, incomplete, "v13", "other")


def test_v15_crosses_varied_disks_with_memory_and_needs_every_seed(tmp_path):
    from effector_geometry.protocol import OBJECT_STUDIES

    study = OBJECT_STUDIES["v15"]
    assert study["seeds"]["varied, memory"] == study["seeds"]["one disk"] == (1, 2, 3, 4, 5)
    success = {"varied, memory": (0.88, 0.86, 0.84), "varied, no memory": (0.80, 0.70, 0.75),
               "one disk": (0.89, 0.70, 0.84), "one disk, no memory": (0.82, 0.62, 0.77)}  # fmt: skip
    groups = object_summary(study["arms"], study["seeds"], success)
    report = run_analysis(tmp_path, groups, "v15", "out")
    contrasts = {k: v["results"]["seen kinds"] for k, v in report["contrasts"].items()}
    assert contrasts["varied training, without memory"]["difference"] == pytest.approx(0.08)
    # Changes: varied -0.02 and -0.10, one disk -0.19 and -0.20.
    assert contrasts["memory, one disk"]["difference"] == pytest.approx(0.01)
    added = contrasts["what varied training adds to memory"]
    assert added["difference"] == pytest.approx(0.08 - 0.01)
    assert report["read_outs"]["varied training makes memory worth more"]
    # v10 also evaluated "one disk" seeds 1-3 on a training tool; the analysis does not use it.
    three = {"success_per_seed": [0.9, 0.9, 0.9]}
    extra = {f"{study['arms']['one disk']}_abc123 model_999 on tool100": {
        "seeds": [1, 2, 3], "straight": three, "curve": three}}  # fmt: skip
    assert run_analysis(tmp_path, groups | extra, "v15", "with_training_tool") == report
    with pytest.raises(SystemExit):  # only three seeds of an arm that needs five
        run_analysis(
            tmp_path,
            object_summary(study["arms"], study["seeds"] | {"one disk": (1, 2, 3)}, success),
            "v15",
            "other",
        )


def test_a_two_arm_contrast_is_the_planned_seed_bootstrap():
    contrast = load("analyze_varied_objects").contrast
    planned = load("summarize_path_evals").bootstrap_difference
    a, b = [0.8, 0.85, 0.9], [0.7, 0.72, 0.8, 0.75, 0.74]
    assert contrast({"a": a, "b": b}, {"a": 1, "b": -1}) == pytest.approx(planned(a, b))


def test_the_studies_use_known_arms_and_conditions():
    from effector_geometry.protocol import OBJECT_STUDIES, VARIED_PROBE_SETS

    for study in OBJECT_STUDIES.values():
        assert set(study["seeds"]) == set(study["arms"])
        for measure, weights in study["contrasts"].values():
            assert measure in ("success", "change") and set(weights) <= set(study["arms"])
            assert sum(weights.values()) == 0
        for label, condition, side in study["read_outs"].values():
            assert label in study["contrasts"] and side in ("above", "below")
            assert condition in (*VARIED_PROBE_SETS, "standard disk")
