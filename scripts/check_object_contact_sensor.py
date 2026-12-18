"""Validate the evaluation-only sensor on the repository's scripted Panda push.

Checks both no-contact and contact phases and independently verifies the latter
against MuJoCo Warp's raw tool/disk contact pairs at the final physics substep.
"""

import argparse
from pathlib import Path

import check_path_push as scripted
import numpy as np
import torch
from check_contacts import pair_contact_count, warp_contact_pairs

from effector_geometry.object_diagnostics import add_object_contact_sensor, contact_during_step
from effector_geometry.paths import load_scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.seed = 123
    original_cfg = scripted.pushing_cfg
    original_env = scripted.ManagerBasedRlEnv
    observed = {"contact": 0, "no_contact": 0, "raw_contact": 0, "missed": 0}

    def cfg_with_sensor(*positional, **keywords):
        cfg = original_cfg(*positional, **keywords)
        add_object_contact_sensor(cfg)
        return cfg

    class CheckedEnv(original_env):
        def step(self, action):
            result = super().step(action)
            model = self.sim.mj_model
            tool_ids = {i for i in range(model.ngeom)
                        if (model.geom(i).name or "").split("/")[-1].startswith("tool_")}
            disk_ids = [i for i in range(model.ngeom)
                        if (model.geom(i).name or "").split("/")[-1] == "disk_geom"]
            if not tool_ids or len(disk_ids) != 1:
                raise RuntimeError("Could not identify the tool and disk collision geoms")
            raw = pair_contact_count(warp_contact_pairs(self.sim.data), tool_ids, disk_ids[0]) > 0
            sensed = bool(contact_during_step(self.scene["tool_disk_contact"])[0].item())
            observed["contact" if sensed else "no_contact"] += 1
            observed["raw_contact"] += raw
            observed["missed"] += raw and not sensed
            return result

    scripted.pushing_cfg = cfg_with_sensor
    scripted.ManagerBasedRlEnv = CheckedEnv
    params = load_scenarios(args.scenarios)["families"]["straight"][:1]
    settings = {name: torch.tensor([value]) for name, value in
                {"lookahead": 0.06, "gain": 1.0, "speed": 1.0, "reposition": 180.0}.items()}
    result = scripted.run_family(args, params, settings)
    print("Sensor check:", observed)
    displacement = np.linalg.norm(result["trace"][-1, 0] - result["trace"][0, 0])
    if not observed["contact"] or not observed["no_contact"] or not observed["raw_contact"]:
        raise RuntimeError("Scripted push did not provide both contact and no-contact controls")
    if observed["missed"] or displacement < 0.01:
        raise RuntimeError("Sensor missed raw contacts or the scripted push did not move the disk")


if __name__ == "__main__":
    main()
