import json
from pathlib import Path

import jsonschema
import pytest
from conda_model_core import engine_descriptor, ensure
from conda_model_diffusers import generation
from conda_model_diffusers import layout as diffusers_layout
from conda_model_laya import layout as laya_layout

ROOT = Path(__file__).resolve().parents[2]


def test_checked_in_laya_pointer_is_valid():
    path = ROOT / "recipes" / "laya-en-421m" / "conda-model.json"
    pointer = ensure.load_pointer(str(path))

    assert pointer["files"][0]["filename"] == "model.safetensors"
    assert set(laya_layout.placement(pointer).values()) == set(laya_layout.REQUIRED)


def test_z_image_turbo_pointer_is_a_trusted_complete_pipeline():
    path = ROOT / "recipes" / "z-image-turbo" / "conda-model.json"
    pointer = ensure.load_pointer(str(path))

    assert pointer["task"] == "text-to-image"
    assert pointer["engine"] == "diffusers-engine"
    assert pointer["format"] == "diffusers"
    placed = diffusers_layout.placement(pointer)
    index = {
        "_class_name": "ZImagePipeline",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Qwen3Model"],
        "tokenizer": ["transformers", "Qwen2Tokenizer"],
        "transformer": ["diffusers", "ZImageTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    }
    assert diffusers_layout.check_model_index(index, placed) == "ZImagePipeline"
    assert generation.pointer_defaults(pointer) == {
        "num_inference_steps": 9,
        "guidance_scale": 0.0,
        "width": 1024,
        "height": 1024,
    }


def _schema_validator(name):
    schema = json.loads((ROOT / "schemas" / name).read_text(encoding="utf-8"))
    validator = jsonschema.validators.validator_for(schema)
    validator.check_schema(schema)
    return validator(schema, format_checker=jsonschema.FormatChecker())


DESCRIPTORS = sorted((ROOT / "recipes").glob("*/conda-model-engine*.json"))
POINTERS = sorted(
    p for p in (ROOT / "recipes").glob("*/conda-model*.json") if p not in DESCRIPTORS
)


def test_every_engine_recipe_ships_a_descriptor():
    engines = {p.parent.name for p in (ROOT / "recipes").glob("*-engine/recipe.yaml")}
    assert engines
    assert engines <= {p.parent.name for p in DESCRIPTORS}


@pytest.mark.parametrize("path", DESCRIPTORS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_recipe_descriptor_matches_core_and_schema(path):
    descriptor = json.loads(path.read_text(encoding="utf-8"))
    assert descriptor["engine"] == path.parent.name
    assert engine_descriptor.validate_descriptor(descriptor) is descriptor
    _schema_validator("conda-model-engine.v1.schema.json").validate(descriptor)


@pytest.mark.parametrize("path", POINTERS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_recipe_pointer_matches_core_and_schema(path):
    pointer = json.loads(path.read_text(encoding="utf-8"))
    assert ensure.validate_pointer(pointer) is pointer
    _schema_validator("conda-model.v2.schema.json").validate(pointer)
