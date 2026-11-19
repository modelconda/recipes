from pathlib import Path

from conda_model_diffusers import generation
from conda_model_diffusers import layout as diffusers_layout
from conda_model_laya import layout as laya_layout
from conda_model_runtime import ensure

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
