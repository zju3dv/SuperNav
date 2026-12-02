from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from supernav.backends.habitat.adapter import HabitatAdapter
from supernav.backends.habitat.simulator import navigation_access, session_scene
from supernav.backends.habitat.simulator.types import _Session


class FakeAgent:
    def __init__(self):
        self.state = SimpleNamespace(position=np.zeros(3), rotation=[1.0, 0.0, 0.0, 0.0])
        self.agent_config = SimpleNamespace(action_space={
            "move_forward": SimpleNamespace(name="move_forward")
        })

    def get_state(self):
        return copy.deepcopy(self.state)

    def set_state(self, state, **kwargs):
        self.state = copy.deepcopy(state)


class FakeSimulator:
    def __init__(self):
        self.agent = FakeAgent()
        self.calls = 0
        self.pathfinder = None

    def get_agent(self, agent_id):
        assert agent_id == 0
        return self.agent

    def get_sensor_observations(self, *, agent_ids):
        return {"color_sensor": np.zeros((2, 3, 3), dtype=np.uint8)}

    def reset(self):
        return self.get_sensor_observations(agent_ids=0)

    def step(self, action, *, dt):
        assert action == "move_forward"
        self.calls += 1
        collided = self.calls == 2
        if not collided:
            self.agent.state.position[2] -= 0.25
        return {**self.get_sensor_observations(agent_ids=0), "collided": collided}


def make_adapter():
    adapter = HabitatAdapter()
    sim = FakeSimulator()
    session = _Session("session", sim, "room", {}, mapless=True)
    session.trajectory = [[0.0, 0.0, 0.0]]
    session.audit_trajectory = [[0.0, 0.0, 0.0]]
    adapter._sessions[session.session_id] = session
    return adapter, session


def test_owned_motion_preserves_collision_path_and_audit_separation():
    adapter, session = make_adapter()
    response = adapter.handle_request({
        "action": "step_action", "session_id": "session",
        "payload": {"action": "move_forward", "distance": 1.25},
    })
    assert response["ok"] is True
    result = response["result"]
    assert result["steps_taken"] == 2
    assert result["collided"] is True
    assert session.step_count == 2
    assert session.cumulative_path_length == pytest.approx(0.25)
    assert session.audit_trajectory == [[0.0, 0.0, 0.0], [0.0, 0.0, -0.25]]
    assert len(session.collision_points) == 1
    assert "position" not in result["state_summary"]
    denied = adapter.handle_request({"action": "get_audit_metrics", "session_id": "session"})
    assert denied["error"]["type"] == "PermissionError"
    audit = adapter.handle_request({
        "action": "get_audit_metrics", "session_id": "session",
        "_audit_internal_authorized": True,
    })
    assert audit["result"]["agent_state"]["position"] == [0.0, 0.0, -0.25]


def test_translation_burst_submits_each_step_and_captures_second_keyframe(
    tmp_path, monkeypatch
):
    adapter, session = make_adapter()
    session.simulator.calls = 10
    submitted = []
    keyframes = []
    session.slam_area_caption_worker = SimpleNamespace(
        enqueue_keyframe=lambda keyframe: keyframes.append(keyframe)
    )

    def submit(_session, observation, _dt, **kwargs):
        submitted.append((observation, kwargs))
        session.cartographer_sequence += 1

    def panorama(_session_id, _payload):
        session.latest_visual_capture_seq = 4
        return {
            "images": [
                {
                    "direction": direction,
                    "heading_deg": heading,
                    "path": str(tmp_path / f"{direction}.png"),
                }
                for direction, heading in (
                    ("front", 0.0),
                    ("right", 90.0),
                    ("back", 180.0),
                    ("left", -90.0),
                )
            ]
        }

    monkeypatch.setattr(adapter, "_submit_memory_slam_scan", submit)
    monkeypatch.setattr(adapter, "_get_panorama", panorama)

    result = adapter._step_action(
        "session", {"action": "move_forward", "distance": 0.5}
    )

    assert result["steps_taken"] == 2
    assert len(submitted) == 2
    assert submitted[0][1]["publish_snapshot"] is False
    assert submitted[1][1]["publish_snapshot"] is True
    assert len(keyframes) == 1
    assert keyframes[0]["translation_step_count"] == 2
    assert [image["direction"] for image in keyframes[0]["images"]] == [
        "front", "right", "back", "left"
    ]


def test_caption_panorama_reuses_front_and_rotates_without_simulator_steps(
    tmp_path, monkeypatch
):
    adapter, session = make_adapter()
    captures = []

    def capture(_session):
        value = 10 + len(captures)
        captures.append(value)
        return {
            "color_sensor": np.full((2, 3, 3), value, dtype=np.uint8)
        }

    monkeypatch.setattr(adapter, "_capture_sensor_observations", capture)
    front = {
        "color_sensor": np.full((2, 3, 3), 200, dtype=np.uint8)
    }
    original_state = copy.deepcopy(session.simulator.agent.state)

    panorama = adapter._get_panorama(
        "session",
        {
            "output_dir": str(tmp_path),
            "agent_image_max_size": 0,
            "visible_target_overlay_max_objects": 0,
            "_front_observation": front,
        },
    )

    assert [image["direction"] for image in panorama["images"]] == [
        "front", "right", "back", "left"
    ]
    assert len(captures) == 3
    assert session.simulator.calls == 0
    assert np.array_equal(
        session.simulator.agent.state.position, original_state.position
    )
    front_image = Image.open(panorama["images"][0]["path"]).convert("RGB")
    assert np.all(np.asarray(front_image) == 200)


def test_completed_action_is_recorded_before_sensor_capture_failure(tmp_path, monkeypatch):
    from supernav.backends.habitat.primitive_trace import start_trace
    adapter, session = make_adapter()
    monkeypatch.setenv("SUPERNAV_PRIMITIVE_TRACE_DIR", str(tmp_path))
    start_trace(session, [0, 0, 0])
    session.visual_robot_obj = object()
    monkeypatch.setattr(adapter, "_env_bool", lambda *args: True)

    def fail_capture(_):
        raise RuntimeError("sensor capture failed")

    monkeypatch.setattr(adapter, "_capture_sensor_observations", fail_capture)
    with pytest.raises(RuntimeError, match="sensor capture failed"):
        adapter._step_action("session", {"action": "move_forward"})
    events = [json.loads(line) for line in (tmp_path / "session.primitive.jsonl").read_text().splitlines()]
    assert session.step_count == 1
    assert events[-1]["action"] == "move_forward"
    assert events[-1]["position"] == [0, 0, -.25]


@pytest.mark.parametrize("completed_steps", [0, 1])
def test_follower_failure_preserves_partial_motion_and_reports_reason(tmp_path, monkeypatch, completed_steps):
    from supernav.backends.habitat.primitive_trace import start_trace
    from supernav.backends.habitat.simulator import motion

    class GreedyFollowerError(Exception):
        pass

    class Follower:
        calls = 0

        def next_action_along(self, goal):
            self.calls += 1
            if self.calls > completed_steps:
                raise GreedyFollowerError()
            return "move_forward"

    class Pathfinder:
        is_loaded = True

        def find_path(self, path):
            path.points = [path.requested_start, path.requested_end]
            path.geodesic_distance = float(np.linalg.norm(path.requested_end - path.requested_start))
            return True

    adapter, session = make_adapter()
    session.last_sensor_obs = session.simulator.get_sensor_observations(agent_ids=0)
    session.simulator.pathfinder = Pathfinder()
    monkeypatch.setattr(motion, "habitat_sim", SimpleNamespace(ShortestPath=SimpleNamespace))
    monkeypatch.setattr(session.simulator, "make_greedy_follower", lambda **kwargs: Follower(), raising=False)
    monkeypatch.setenv("SUPERNAV_PRIMITIVE_TRACE_DIR", str(tmp_path))
    start_trace(session, [0, 0, 0])
    response = adapter.handle_request({
        "action": "navigate_step", "session_id": session.session_id,
        "payload": {"goal": [0, 0, -1], "max_steps": 10, "include_visuals": True, "output_dir": str(tmp_path)},
    })
    assert response["ok"] is True, response
    result = response["result"]
    assert result["nav_status"] == "error"
    assert result["error"] == "GreedyFollowerError"
    assert result.get("steps_executed", 0) == completed_steps
    assert session.step_count == session.simulator.calls == completed_steps
    assert result["observation"]["color_sensor"]["shape"] == [2, 3, 3]
    if completed_steps:
        assert result["actions_taken"] == ["move_forward"]
        assert result["visuals"]["color_sensor"]["path"]
    events = [json.loads(line) for line in (tmp_path / "session.primitive.jsonl").read_text().splitlines()]
    assert len(events) == completed_steps + 1
    assert events[-1]["position"] == [0, 0, -.25 * completed_steps]


def test_navigation_observation_probe_restores_pose_on_failure(monkeypatch):
    adapter, session = make_adapter()
    monkeypatch.setattr(navigation_access, "habitat_sim", SimpleNamespace(AgentState=SimpleNamespace))

    def fail_capture(**kwargs):
        assert session.simulator.agent.state.position.tolist() == [2.0, 0.0, 1.0]
        raise RuntimeError("render failed")

    monkeypatch.setattr(session.simulator, "get_sensor_observations", fail_capture)
    with pytest.raises(RuntimeError, match="render failed"):
        adapter.observations_at(session, [2, 0, 1], [0, 0, 0, 1])
    assert session.simulator.agent.state.position.tolist() == [0.0, 0.0, 0.0]
    assert session.step_count == 0
    assert session.audit_trajectory == [[0.0, 0.0, 0.0]]




def test_navigation_path_translates_sdk_objects(monkeypatch):
    monkeypatch.setattr(navigation_access, "habitat_sim", SimpleNamespace(ShortestPath=SimpleNamespace))

    class Pathfinder:
        is_loaded = True

        def find_path(self, path):
            assert path.requested_start.dtype == np.float32
            path.geodesic_distance = 2.5
            path.points = [path.requested_start, path.requested_end]
            return True

    path = navigation_access.HabitatPathfinder(Pathfinder()).shortest_path([0, 0, 0], [2, 0, 0])
    assert path.geodesic_distance == 2.5
    assert path.points == [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]


def public_dataset(tmp_path):
    stages = tmp_path / "configs" / "stages"
    scenes = tmp_path / "configs" / "scenes"
    stages.mkdir(parents=True)
    scenes.mkdir(parents=True)
    dataset = tmp_path / "mixed.scene_dataset_config.json"
    dataset.write_text(json.dumps({
        "stages": {"paths": {".json": ["configs/stages"]}},
        "scene_instances": {"paths": {".json": ["configs/scenes"]}},
        "navmesh_instances": {"playroom_navmesh": "playroom.navmesh"},
    }))
    (tmp_path / "playroom.navmesh").write_bytes(b"navmesh")
    for name, asset in (("playroom", "../../stages/playroom.gs.ply"), ("mesh", "../../stages/mesh.glb")):
        (stages / f"{name}_stage.stage_config.json").write_text(json.dumps({"render_asset": asset}))
        stage_key = "stage_handle" if name == "playroom" else "template_name"
        (scenes / f"{name}.scene_instance.json").write_text(json.dumps({
            "stage_instance": {stage_key: f"{name}_stage"},
            "navmesh_instance": "playroom_navmesh",
        }))
    return dataset


def test_public_scene_layout_classifies_selected_stage_and_navmesh(tmp_path):
    dataset = public_dataset(tmp_path)
    adapter = HabitatAdapter()
    assert adapter._is_gaussian_scene("playroom", str(dataset))
    assert not adapter._is_gaussian_scene("mesh", str(dataset))
    assert adapter._resolve_dataset_navmesh_path(str(dataset), "playroom") == str(tmp_path / "playroom.navmesh")
    assert adapter._is_gaussian_scene(str(tmp_path / "room.gs.ply"), None)
    assert not adapter._is_gaussian_scene(str(tmp_path / "room.glb"), None)


@pytest.mark.parametrize("asset_name", ["room.gs.ply", "room.basis.glb"])
def test_direct_binary_scene_resolves_navmesh_by_asset_stem(tmp_path, asset_name):
    asset = tmp_path / asset_name
    asset.write_bytes(b"\x00\xffbinary scene asset")
    navmesh = tmp_path / "room.navmesh"
    navmesh.write_bytes(b"navmesh")
    dataset = tmp_path / "scenes.scene_dataset_config.json"
    dataset.write_text(
        json.dumps({"navmesh_instances": {"room": "room.navmesh"}}),
        encoding="utf-8",
    )

    adapter = HabitatAdapter()
    assert adapter._resolve_dataset_navmesh_path(str(dataset), str(asset)) == str(
        navmesh
    )


@pytest.mark.parametrize("scene,is_gaussian", [("playroom", True), ("mesh", False)])
def test_public_gaussian_stage_controls_native_initialization(monkeypatch, tmp_path, scene, is_gaussian):
    dataset = public_dataset(tmp_path)
    monkeypatch.setattr(session_scene, "default_settings", lambda: {
        "default_agent": 0, "default_agent_navmesh": True, "enable_physics": True,
    })
    configured = []

    def factory(settings):
        configured.append(dict(settings))
        return FakeSimulator()

    adapter = HabitatAdapter(simulator_factory=factory)
    response = adapter.handle_request({"action": "init_scene", "payload": {
        "scene": scene, "scene_dataset_config_file": str(dataset),
    }})
    assert response["ok"] is True, response
    assert response["result"]["is_gaussian"] is is_gaussian
    assert configured[0]["default_agent_navmesh"] is (not is_gaussian)
    assert configured[0]["enable_physics"] is (not is_gaussian)
