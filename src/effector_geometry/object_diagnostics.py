"""Evaluation-only contact sensor for the mounted tool and pushed object."""

from mjlab.sensor import ContactMatch, ContactSensorCfg


def add_object_contact_sensor(cfg):
    """Add a sensor without changing the actor or critic observations."""
    cfg.scene.sensors += (ContactSensorCfg(
        name="tool_disk_contact",
        primary=ContactMatch(mode="subtree", pattern="tool", entity="robot"),
        secondary=ContactMatch(mode="geom", pattern="disk_geom", entity="disk"),
        fields=("found", "force"),
        reduce="maxforce",
        history_length=cfg.decimation,
    ),)


def contact_during_step(sensor):
    """Detect contacts over policy substeps, including the final sensor reading."""
    data = sensor.data
    return (data.force_history.abs().sum(dim=(-1, -2, -3)) > 0) | (data.found > 0).any(dim=-1)
