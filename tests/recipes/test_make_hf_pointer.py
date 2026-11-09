import json
import runpy
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from conda_model_diffusers import layout

ROOT = Path(__file__).resolve().parents[2]
REVISION = "4" * 40
MODEL_INDEX = {
    "_class_name": "StubPipeline",
    "_diffusers_version": "0.36.0",
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "transformer": ["diffusers", "StubTransformer"],
    "text_encoder": ["transformers", "Qwen3Model"],
    "safety_checker": [None, None],
}
PAYLOADS = {
    "transformer__diffusion_pytorch_model.safetensors": b"transformer weights",
    "text_encoder__model.safetensors": b"text encoder weights",
    "model_index.json": json.dumps(MODEL_INDEX).encode(),
    "scheduler__scheduler_config.json": b'{"shift": 3.0}',
    "transformer__config.json": b'{"dim": 8}',
    "text_encoder__config.json": b'{"hidden": 8}',
}
LAYOUT = {
    "transformer__diffusion_pytorch_model.safetensors": "transformer/diffusion_pytorch_model.safetensors",
    "text_encoder__model.safetensors": "text_encoder/model.safetensors",
    "scheduler__scheduler_config.json": "scheduler/scheduler_config.json",
    "transformer__config.json": "transformer/config.json",
    "text_encoder__config.json": "text_encoder/config.json",
}
GENERATION = {
    "num_inference_steps": 9,
    "guidance_scale": 0.0,
    "width": 64,
    "height": 64,
}


@pytest.fixture(scope="module")
def make_pointer() -> dict:
    return runpy.run_path(str(ROOT / "scripts" / "make_hf_pointer.py"))


def _tree_entries() -> list[dict]:
    entries = []
    for name, payload in PAYLOADS.items():
        path = LAYOUT.get(name, name)
        entry = {"type": "file", "path": path, "size": len(payload)}
        if path.endswith(".safetensors"):
            entry["lfs"] = {"oid": sha256(payload).hexdigest(), "size": len(payload)}
        entries.append(entry)
    entries += [
        {"type": "file", "path": "assets/showcase.webp", "size": 3},
        {"type": "file", "path": "README.md", "size": 3},
    ]
    return entries


def _args(**overrides) -> Namespace:
    args = Namespace(
        repo="org/tiny-image",
        revision=REVISION,
        model_id="tiny-image",
        format="diffusers",
        quant="f32",
        engine="diffusers-engine",
        license="Apache-2.0",
        task="text-to-image",
        exclude=None,
        flatten_layout=True,
        generation=json.dumps(GENERATION),
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@pytest.fixture
def hub(make_pointer, monkeypatch):
    build = make_pointer["build_pointer"]
    payload_by_path = {LAYOUT.get(name, name): data for name, data in PAYLOADS.items()}

    def hashed(url):
        path = url.split(f"/resolve/{REVISION}/", 1)[1]
        data = payload_by_path[path]
        return sha256(data).hexdigest(), len(data)

    monkeypatch.setitem(build.__globals__, "_tree", lambda repo, rev: _tree_entries())
    monkeypatch.setitem(build.__globals__, "_hash_download", hashed)
    return SimpleNamespace(build=build, error=make_pointer["PointerGenerationError"])


def test_flatten_maps_nested_paths_to_flat_names(make_pointer):
    names, mapping = make_pointer["flatten"](
        ["model_index.json", "vae/config.json", "transformer/config.json"]
    )

    assert names == {
        "model_index.json": "model_index.json",
        "vae/config.json": "vae__config.json",
        "transformer/config.json": "transformer__config.json",
    }
    assert mapping == {
        "vae__config.json": "vae/config.json",
        "transformer__config.json": "transformer/config.json",
    }


def test_flatten_refuses_deep_or_colliding_paths(make_pointer):
    error = make_pointer["PointerGenerationError"]
    with pytest.raises(error, match="more than one directory deep"):
        make_pointer["flatten"](["a/b/c.json"])
    with pytest.raises(error, match="flatten to the same filename"):
        make_pointer["flatten"](["a/b.json", "a__b.json"])


def test_build_pointer_flattens_a_diffusers_repo(hub):
    pointer = hub.build(_args())

    assert pointer["layout"] == LAYOUT
    assert pointer["generation"] == GENERATION
    filenames = [f["filename"] for f in pointer["files"]]
    assert sorted(filenames) == sorted(PAYLOADS)
    assert filenames[0].endswith(".safetensors")
    assert not any("assets" in name or name == "README.md" for name in filenames)
    by_name = {f["filename"]: f for f in pointer["files"]}
    assert by_name["transformer__config.json"]["source_url"].endswith(
        f"/resolve/{REVISION}/transformer/config.json"
    )
    assert (
        by_name["transformer__config.json"]["source_sha256"]
        == sha256(PAYLOADS["transformer__config.json"]).hexdigest()
    )
    assert layout.check_model_index(MODEL_INDEX, layout.placement(pointer))


def test_build_pointer_refuses_nested_files_without_the_flag(hub):
    with pytest.raises(hub.error, match="need --flatten-layout"):
        hub.build(_args(flatten_layout=False, generation=None))


def test_build_pointer_rejects_bad_generation_json(hub):
    with pytest.raises(hub.error, match="--generation is not JSON"):
        hub.build(_args(generation="{nope"))
    with pytest.raises(hub.error, match="must be a JSON object"):
        hub.build(_args(generation="[1]"))


def test_tree_lists_recursively_and_follows_pagination(make_pointer, monkeypatch):
    tree = make_pointer["_tree"]
    pages = {
        "first": ([{"type": "file", "path": "a"}], '<https://hub/next>; rel="next"'),
        "https://hub/next": ([{"type": "file", "path": "b/c"}], ""),
    }
    requested = []

    class _Response:
        def __init__(self, body, link):
            self._body, self.headers = body, {"Link": link}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, *a):
            return json.dumps(self._body).encode()

    def get(url, attempts=5):
        requested.append(url)
        body, link = pages["first" if "recursive=true" in url else url]
        return _Response(body, link)

    monkeypatch.setitem(tree.__globals__, "_get", get)

    assert [e["path"] for e in tree("org/repo", REVISION)] == ["a", "b/c"]
    assert "recursive=true" in requested[0]
    assert requested[1] == "https://hub/next"
