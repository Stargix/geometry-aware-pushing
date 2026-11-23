"""Per-world tool variants for the fixed-base Panda (mjlab 1.6.0 mesh variants).

mjlab can give each simulated world different mesh geoms (``VariantEntityCfg``),
but only for floating-base entities: fixed-base entities are positioned per world
by wrapping their root in a mocap body, which the variant path skips, so
``build_merged_variant_spec`` rejects them. ``build_fixed_base_variant_spec`` is a
copy of that function (mjlab 1.6.0, Apache-2.0, ``mjlab/entity/variants.py``)
with two changes: each variant spec is mocap-wrapped first, exactly as mjlab wraps
any fixed-base entity, and the floating-base check is removed. Everything else,
including the sim-time per-world model build, is mjlab's own code.

This copies mjlab internals; keep mjlab pinned to 1.6.0 (``deploy/ucloud/setup.sh``)
and recheck the copy when upgrading (it is reformatted to this repository's style).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, cast

import mujoco
from mjlab.entity.entity import Entity
from mjlab.entity.variants import (
    GeomRole,
    SlotKey,
    VariantEntityCfg,
    VariantMetadata,
    VariantSlot,
    _classify_geom_role,
    _compute_slot_metadata,
    _iter_body_paths,
    validate_variant_specs,
)
from mjlab.utils.spec import (
    auto_wrap_fixed_base_mocap,
    copy_material_data,
    copy_mesh_data,
    copy_texture_data,
)


@dataclass
class FixedBaseVariantEntityCfg(VariantEntityCfg):
    """``VariantEntityCfg`` for a fixed-base entity (the Panda with per-world tools)."""

    def build(self) -> Entity:
        return FixedBaseVariantEntity(self)


class FixedBaseVariantEntity(Entity):
    def _build_spec(self) -> None:
        self._spec, self._variant_metadata = build_fixed_base_variant_spec(self.cfg)


def build_fixed_base_variant_spec(
    cfg: VariantEntityCfg,
) -> tuple[mujoco.MjSpec, VariantMetadata]:
    """Merge a ``VariantEntityCfg``'s variants into a single padded template.

    Validates that all variants share the same kinematic structure, merges
    every variant's mesh assets into the template namespace, slot-renames
    variant 0's mesh geoms to ``mjlab/pad/<body>/<role>/<ordinal>``, and
    synthesizes padding geoms (per-(body, role)) for slots that variant 0
    does not fill, so the template's geom count and bodyid layout cover
    every variant's needs.

    Returns the merged template spec and a ``VariantMetadata`` describing
    the slot layout, per-variant slot specs, and explicit body inertials.
    The reference compile in :func:`build_variant_model` overrides every
    per-variant attribute via ``VariantGeomSpec``, so variant 0 being "the
    template" does not privilege its attributes.
    """
    variants = cfg.variants
    if not variants:
        raise ValueError("VariantEntityCfg.variants must contain at least one entry.")

    variant_names: list[str] = []
    variant_specs: list[mujoco.MjSpec] = []
    for name, spec_fn in variants.items():
        variant_names.append(name)
        variant_specs.append(auto_wrap_fixed_base_mocap(spec_fn)())

    # Resolve cfg.assignment (None | dict | callable) into the metadata's
    # unified ``assignment`` field. None and dict both produce a weights
    # tuple keyed by variant declaration order; a callable passes through.
    resolved_assignment: tuple[float, ...] | Callable[[int], Sequence[int]]
    cfg_assignment = cfg.assignment
    if cfg_assignment is None:
        resolved_assignment = (1.0,) * len(variant_names)
    elif isinstance(cfg_assignment, dict):
        weights_dict = cast(dict[str, float], cfg_assignment)
        resolved_assignment = tuple(weights_dict.get(n, 1.0) for n in variant_names)
    else:
        resolved_assignment = cfg_assignment

    # Validate cross-variant topology (recursive body tree, joints,
    # primitive geoms, actuators, sensors, tendons, equalities, inertial
    # mode consistency, and reserved-prefix collisions). The validator
    # enforces "exactly one root body under worldbody" itself.
    validate_variant_specs(variant_names, variant_specs)

    variant_bodies: list[mujoco.MjsBody] = [
        list(spec.worldbody.bodies)[0] for spec in variant_specs
    ]

    # Fixed-base variants: each spec was mocap-wrapped above (as mjlab does for
    # fixed-base entities), so the floating-base check is not needed.

    # Compute slot-based metadata from source specs BEFORE any mesh
    # renaming or merging. This captures (body_path, role, ordinal) keyed
    # slots and per-variant geom attributes for the slot-aware build path.
    slots, variant_slot_specs = _compute_slot_metadata(tuple(variant_names), variant_specs)

    # Snapshot a clean copy of every source spec BEFORE the merge mutates
    # variant 0's spec (mesh renames, slot-name geom renames, padding geom
    # synthesis). The sim-time build compiles each of these in isolation
    # to populate per-world fields, avoiding the O(N) cost of recompiling
    # the merged scene per unique variant assignment.
    variant_source_specs = tuple(s.copy() for s in variant_specs)

    # Use variant 0's spec as the template. The merge:
    #   1. prefixes variant 0's mesh names with its variant name and
    #      copies every other variant's mesh assets into the template;
    #   2. renames variant 0's mesh geoms to slot template names so
    #      every mesh geom in the merged template is addressable by
    #      ``slot.template_geom_name``;
    #   3. synthesizes padding geoms (per-(body, role)) for slots that
    #      variant 0 does not fill, so the template's geom count and
    #      bodyid layout cover every variant's needs.
    template_spec = variant_specs[0]
    template_body = variant_bodies[0]

    # (1) Rename template meshes and update mesh references on the
    # template body's geoms (recursive: child bodies may also reference
    # the template variant's meshes).
    template_prefix = f"{variant_names[0]}/"
    old_to_new: dict[str, str] = {}
    for mesh in template_spec.meshes:
        new_name = f"{template_prefix}{mesh.name}"
        old_to_new[mesh.name] = new_name
        mesh.name = new_name
    for _, body in _iter_body_paths(template_body):
        for g in body.geoms:
            if g.meshname in old_to_new:
                g.meshname = old_to_new[g.meshname]

    # Copy mesh assets from other variants into the template namespace.
    for i in range(1, len(variant_specs)):
        prefix = f"{variant_names[i]}/"
        for mesh in variant_specs[i].meshes:
            new_mesh = template_spec.add_mesh()
            new_mesh.name = f"{prefix}{mesh.name}"
            copy_mesh_data(mesh, new_mesh)

    # Mirror of the mesh treatment above for textures and materials.
    texture_old_to_new: dict[str, str] = {}
    for tex in template_spec.textures:
        new_name = f"{template_prefix}{tex.name}"
        texture_old_to_new[tex.name] = new_name
        tex.name = new_name
    material_old_to_new: dict[str, str] = {}
    for mat in template_spec.materials:
        new_name = f"{template_prefix}{mat.name}"
        material_old_to_new[mat.name] = new_name
        mat.name = new_name
        mat.textures = [texture_old_to_new.get(t, t) for t in mat.textures]
    for _, body in _iter_body_paths(template_body):
        for g in body.geoms:
            if g.material in material_old_to_new:
                g.material = material_old_to_new[g.material]

    # Copy texture/material assets from other variants into the template.
    for i in range(1, len(variant_specs)):
        prefix = f"{variant_names[i]}/"
        src_to_dst_tex: dict[str, str] = {}
        for tex in variant_specs[i].textures:
            new_tex = template_spec.add_texture()
            new_tex.name = f"{prefix}{tex.name}"
            src_to_dst_tex[tex.name] = new_tex.name
            copy_texture_data(tex, new_tex)
        for mat in variant_specs[i].materials:
            new_mat = template_spec.add_material()
            new_mat.name = f"{prefix}{mat.name}"
            copy_material_data(mat, new_mat)
            new_mat.textures = [src_to_dst_tex.get(t, t) for t in new_mat.textures]

    # (2) Slot-driven rename of variant 0's existing mesh geoms. Walk
    # the template body tree; within each (body, role) bucket, the
    # n-th mesh geom (in source order) maps to slot ordinal n.
    mesh_type = mujoco.mjtGeom.mjGEOM_MESH
    slot_by_key: dict[SlotKey, VariantSlot] = {s.key: s for s in slots}
    template_bodies_by_path: dict[str, mujoco.MjsBody] = {}
    filled_template_slot_keys: set[SlotKey] = set()
    for body_path, body in _iter_body_paths(template_body):
        template_bodies_by_path[body_path] = body
        role_ordinals: dict[GeomRole, int] = {"visual": 0, "collision": 0}
        for g in body.geoms:
            if g.type != mesh_type:
                continue
            role = _classify_geom_role(g)
            ordinal = role_ordinals[role]
            role_ordinals[role] += 1
            key = SlotKey(body_path=body_path, role=role, ordinal=ordinal)
            slot = slot_by_key[key]
            g.name = slot.template_geom_name
            filled_template_slot_keys.add(key)

    # (3) Synthesize per-(body, role) padding geoms for slots variant 0
    # doesn't fill. Each padding geom uses the slot's reserved
    # ``mjlab/pad/...`` template name, the role's union contact bits,
    # and a placeholder mesh from the lowest-index variant that fills
    # the slot. ``mass=0`` and ``density=0`` keep the placeholder from
    # contributing to the template's body inertial inference; the
    # per-variant reference compile handles further masking.
    for s_idx, slot in enumerate(slots):
        if slot.key in filled_template_slot_keys:
            continue
        target_body = template_bodies_by_path[slot.key.body_path]
        pad_geom = target_body.add_geom()
        pad_geom.type = mesh_type
        pad_geom.name = slot.template_geom_name
        if slot.key.role == "visual":
            pad_geom.contype = 0
            pad_geom.conaffinity = 0
        else:
            pad_geom.contype = 1
            pad_geom.conaffinity = 1
        placeholder_set = False
        for v_idx, slot_specs in enumerate(variant_slot_specs):
            gs = slot_specs[s_idx]
            if gs is None:
                continue
            pad_geom.meshname = f"{variant_names[v_idx]}/{gs.mesh_name}"
            placeholder_set = True
            break
        assert placeholder_set, (
            f"slot {slot.key} has no filling variant; "
            "_compute_slot_metadata must not emit unfilled slots."
        )
        pad_geom.mass = 0.0
        pad_geom.density = 0.0

    metadata = VariantMetadata(
        variant_names=tuple(variant_names),
        assignment=resolved_assignment,
        slots=slots,
        variant_slot_specs=variant_slot_specs,
        variant_source_specs=variant_source_specs,
    )
    return template_spec, metadata
