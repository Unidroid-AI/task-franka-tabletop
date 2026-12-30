# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A body that sinks through the middle of a thin wall is pushed back out on the side it came from."""

import pytest

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab_newton")

import numpy as np  # noqa: E402
from franka_tabletop.core.thin_walls import ThinWallCollisionPipeline  # noqa: E402

FLOOR_M = 0.002


def _scene(gap_m: float):
    """A 2 mm sheet on the ground's place and a block ``gap_m`` above its upper face, both as distance fields."""
    builder = newton.ModelBuilder()
    sheet = newton.Mesh.create_box(0.05, 0.05, FLOOR_M / 2, compute_normals=False, compute_uvs=False)
    block = newton.Mesh.create_box(0.02, 0.02, 0.02, compute_normals=False, compute_uvs=False)
    for mesh in (sheet, block):
        mesh.build_sdf(max_resolution=128, narrow_band_range=(-0.02, 0.02))
    builder.add_shape_mesh(builder.add_body(label="sheet"), mesh=sheet)
    body = builder.add_body(label="block", xform=wp.transform(wp.vec3(0, 0, FLOOR_M / 2 + 0.02 + gap_m), wp.quat_identity()))
    builder.add_shape_mesh(body, mesh=block)
    return builder.finalize()


def _directions(pipeline, model, state, height: float) -> set[int]:
    """Vertical directions in which the contacts push the block when its lower face is ``height`` above the sheet."""
    pose = state.body_q.numpy()
    pose[1, 2] = FLOOR_M / 2 + 0.02 + height
    state.body_q.assign(pose)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts, dt=0.0)
    count = int(contacts.rigid_contact_count.numpy()[0])
    first, normals = contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_normal.numpy()[:count]
    vertical = np.where(first == 0, normals[:, 2], -normals[:, 2])
    return {int(np.sign(value)) for value in vertical if abs(value) > 0.7}


@pytest.fixture(scope="module", params=[newton.CollisionPipeline, ThinWallCollisionPipeline])
def pipeline_type(request):
    if not wp.is_cuda_available():
        pytest.skip("distance fields need a GPU")
    return request.param


def test_a_block_past_the_middle_of_a_sheet_is_pushed_back_up(pipeline_type) -> None:
    model = _scene(0.001)
    pipeline, state = pipeline_type(model), model.state()
    assert _directions(pipeline, model, state, 0.0) == {1}
    past_the_middle = _directions(pipeline, model, state, -0.0013)
    if pipeline_type is newton.CollisionPipeline:
        assert -1 in past_the_middle, "Newton alone pushes it through"
    else:
        assert past_the_middle == {1}
        assert int(pipeline.turned.numpy()[0]) > 0


def test_a_block_that_starts_there_is_left_alone(pipeline_type) -> None:
    """Without an earlier contact there is no side to push back to."""
    model = _scene(0.001)
    pipeline, state = pipeline_type(model), model.state()
    assert _directions(pipeline, model, state, -0.0013)
    if pipeline_type is ThinWallCollisionPipeline:
        assert int(pipeline.turned.numpy()[0]) == 0
