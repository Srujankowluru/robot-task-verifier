from pathlib import Path

import pytest

from verify.classical import classical, score
from verify.controlled import build_controlled
from verify.scenes import build_scenes, existing_scenes
from verify.store import guard
from verify.sequences import build_sequences
from verify.vlm import decide, decide_label, direct, examine, examine_frames, grounded


class Scripted:
    def __init__(self) -> None:
        self.prompts = []

    def ask(self, prompt: str, image_path: str) -> str:
        self.prompts.append(prompt)
        if "Describe" in prompt:
            return '{"objects": [{"color": "red", "place": "inside the blue bin"}]}'
        return '{"complete": true}'


def test_classical_matches_every_sim_label(tmp_path: Path):
    scenes = build_scenes(tmp_path)
    assert len(scenes) == 16
    result = score(scenes)
    assert result["accuracy"] == 1.0


def test_direct_and_grounded_parse_the_model_json(tmp_path: Path):
    scene = build_scenes(tmp_path)[0]
    chat = Scripted()
    assert direct(chat, scene.path, scene.instruction) is True
    assert grounded(chat, scene.path, scene.instruction) is True
    assert len(chat.prompts) == 3
    assert "Scene description" in chat.prompts[-1]


def test_ambiguous_model_text_is_not_success(tmp_path: Path):
    scene = build_scenes(tmp_path)[0]

    class Junk:
        def ask(self, prompt: str, image_path: str) -> str:
            return "maybe the block is there"

    assert decide('{"complete": true}') is True
    assert decide('{"complete": false}') is False
    assert decide('{"complete": "yes"}') is True
    assert decide('{"complete": 1}') is None
    assert decide("not json") is None
    assert direct(Junk(), scene.path, scene.instruction) is None
    assert examine(Junk(), scene.path, "  ", "direct")["verdict"] is None
    assert examine(Junk(), str(tmp_path / "missing.png"), scene.instruction, "direct")["verdict"] is None
    junk = tmp_path / "bad.png"
    junk.write_bytes(b"this is not a png")
    assert examine(Junk(), str(junk), scene.instruction, "direct")["verdict"] is None


def test_model_errors_are_not_success(tmp_path: Path):
    import httpx

    scene = build_scenes(tmp_path)[0]

    class Down:
        def ask(self, prompt: str, image_path: str) -> str:
            raise httpx.ConnectError("connection refused")

    outcome = examine(Down(), scene.path, scene.instruction, "direct")
    assert outcome["verdict"] is None
    assert outcome["error"]


def test_controlled_scenes_keep_partial_and_distractor_honest(tmp_path: Path):
    scenes = {scene.path.rsplit("/", 1)[-1]: scene for scene in build_controlled(tmp_path)}
    assert scenes["correct.png"].complete is True
    assert classical(scenes["correct.png"].path, "red", "blue") is True
    assert scenes["partial.png"].complete is False
    assert classical(scenes["partial.png"].path, "red", "blue") is False
    assert scenes["occluded.png"].complete is True
    assert classical(scenes["occluded.png"].path, "red", "blue") is False
    assert scenes["distractor.png"].complete is False
    assert classical(scenes["distractor.png"].path, "red", "blue") is True
    assert scenes["two-split.png"].complete is False


def test_sequences_are_labelled_and_split_before_a_model_call(tmp_path: Path):
    sequences = build_sequences(tmp_path)
    assert len(sequences) == 24
    assert sum(item.split == "dev" for item in sequences) == 12
    assert sum(item.split == "heldout" for item in sequences) == 12
    assert {item.label for item in sequences} == {"success", "failure", "uncertain"}
    assert all(len(item.frames) == 3 for item in sequences)


class Ordered:
    def __init__(self) -> None:
        self.paths = []

    def ask_frames(self, prompt: str, image_paths: list[str]) -> str:
        self.paths.append(list(image_paths))
        return '{"verdict": "failure", "reason": "the block leaves the bin"}'


def test_multi_frame_request_keeps_image_order(tmp_path: Path):
    sequence = build_sequences(tmp_path)[3]
    chat = Ordered()
    outcome = examine_frames(chat, list(sequence.frames), "ordered")
    assert outcome["verdict"] == "failure"
    assert chat.paths[0] == list(sequence.frames)
    assert decide_label('{"verdict": "uncertain"}') == "uncertain"
    assert decide_label("not json") == "uncertain"


def test_a_missing_frame_is_uncertain_without_a_model_call(tmp_path: Path):
    outcome = examine_frames(Ordered(), [str(tmp_path / "missing.png")], "ordered")
    assert outcome["verdict"] == "uncertain"
    assert outcome["calls"] == 0


def test_original_files_are_not_rewritten():
    scenes = existing_scenes(Path("data/sim"))
    assert len(scenes) == 16
    assert sum(scene.complete for scene in scenes) == 4
    with pytest.raises(SystemExit):
        guard(Path("results/verification.json"))
    with pytest.raises(SystemExit):
        guard(Path("results/baseline/verification.json"))
