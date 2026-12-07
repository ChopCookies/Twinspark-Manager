"""The December recipe lanes keep their topology, model dependencies and image-specific evidence."""

from __future__ import annotations

import json

import pytest

from twinspark.controller import pinning
from twinspark.cookbook import build_draft
from twinspark.schemas.enums import Topology, VerificationStatus
from twinspark.schemas.profile import ImmutableIdentity

from .conftest import DIGEST, SHA

NEMOTRON = "nemotron-3.5-super-vl-nvfp4-tp2"
QWEN = "qwen4-35b-a3b-fp8-single"
INKLING = "inkling-2-mini-single"
DRAFTER = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr"


@pytest.mark.parametrize("name,nodes,expected", [
    (NEMOTRON, {"A", "B"}, {"tensor-parallel-size": "2", "max-model-len": "auto",
                           "kv-cache-dtype": "fp8", "max-num-seqs": "8",
                           "mamba-backend": "flashinfer", "block-size": "64",
                           "tool-call-parser": "qwen3_coder", "load-format": "instanttensor"}),
    (QWEN, {"A"}, {"tensor-parallel-size": "1", "max-model-len": "auto",
                   "kv-cache-dtype": "fp8", "max-num-seqs": "4", "moe-backend": "triton",
                   "tokenizer-mode": "qwen4", "reasoning-parser": "qwen4",
                   "tool-call-parser": "qwen4", "load-format": "instanttensor"}),
    (INKLING, {"A"}, {"tensor-parallel-size": "1", "max-model-len": "262144",
                      "reasoning-parser": "inkling"}),
])
async def test_december_lanes_plan_their_published_runtime_settings(cluster, name, nodes, expected):
    c = cluster.controller
    d = build_draft(name)
    image = d.image_hint.split(":")[0]
    d.identity = ImmutableIdentity(
        model_repo=d.simple.model, model_revision=SHA, quantization=d.simple.quantization,
        image=image, image_digest=DIGEST,
        image_source="local" if name == NEMOTRON else "registry",
    )
    c.create_profile(d)
    rev = c.get_profile(name).add_revision(d, d.identity)
    plan = c.launch_plan(rev)
    assert {container.node for container in plan.containers} == nodes
    assert len(plan.containers) == len(nodes)
    assert d.verification == VerificationStatus.EXPERIMENTAL
    for container in plan.containers:
        argv = container.command
        for flag, value in expected.items():
            assert argv[argv.index(f"--{flag}") + 1] == value, (name, flag, argv)
        assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.8"
        assert "--enable-prefix-caching" in argv
        assert "--default-chat-template-kwargs" not in argv
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        assert spec == d.advanced.speculative_config
        if name == INKLING:
            # Do not silently turn the measured concurrency into a runtime limit, or change the image's dtype.
            assert not {"--max-num-seqs", "--kv-cache-dtype", "--load-format", "--tool-call-parser"} & set(argv)
        if name == NEMOTRON:
            assert json.loads(argv[argv.index("--limit-mm-per-prompt") + 1]) == {"image": 1, "video": 1}
            assert json.loads(argv[argv.index("--media-io-kwargs") + 1]) == {"video": {"fps": 2, "num_frames": 256}}
        if name == QWEN:
            assert container.env["VLLM_ENGINE_READY_TIMEOUT_S"] == "1800"
    if name == QWEN:
        assert plan.startup_limits["engine_ready_timeout_s"] == 1800


async def test_nemotron_pin_and_plan_stage_the_lilicorr_drafter_on_both_nodes(cluster, monkeypatch):
    c = cluster.controller
    image_nodes = []

    async def local_image(ctrl, ref, nodes):
        image_nodes.append((ref, nodes))
        return {"image": ref, "digest": DIGEST, "source": "local"}

    def hub(ref, token=None):
        return {"repo": ref.split("@")[0], "revision": "e" * 40 if ref.startswith(DRAFTER) else SHA,
                "config": {"num_hidden_layers": 2, "num_attention_heads": 8,
                           "num_key_value_heads": 2, "head_dim": 128, "hidden_size": 1024},
                "weight_bytes": 1024 ** 3}

    monkeypatch.setattr(pinning, "_local_image", local_image)
    monkeypatch.setattr(pinning, "resolve_hf_revision", hub)
    monkeypatch.setattr(pinning, "resolve_model_ref", lambda ref, token=None: (ref, "e" * 40))
    c.create_profile(build_draft(NEMOTRON))
    await c.pin_profile(NEMOTRON)
    assert image_nodes == [("vllm-node", ["A", "B"])]
    profile = c.get_profile(NEMOTRON)
    rev = profile.revisions[-1]
    assert rev.draft.advanced.extra_models == [f"{DRAFTER}@{'e' * 40}"]
    plan = c.launch_plan(rev)
    drafter = next(req for req in plan.model_requirements if req["repo"] == DRAFTER)
    assert drafter["revision"] == "e" * 40 and drafter["nodes"] == ["A", "B"]
    for container in plan.containers:
        argv = container.command
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        assert spec["model"] == DRAFTER and spec["revision"] == "e" * 40


@pytest.mark.parametrize("name", [NEMOTRON, QWEN])
def test_text_only_variants_keep_runtime_settings_and_do_not_inherit_measurements(name):
    vision = build_draft(name)
    text = build_draft(name, mode="text-only")
    assert text.advanced.extra_vllm_flags["language-model-only"] is True
    assert text.advanced.speculative_config == vision.advanced.speculative_config
    assert text.advanced.extra_models == vision.advanced.extra_models
    assert text.source["measured"] == {}
    assert text.simple.topology == (Topology.TP2 if name == NEMOTRON else Topology.SINGLE_A)
    if name == NEMOTRON:
        # A single-Spark measurement must not be shown as evidence for the unmeasured TP2 profile.
        assert vision.source["measured"] == {}


@pytest.mark.parametrize("name", [QWEN, INKLING])
def test_measured_image_digest_is_checked_when_pinning_a_dedicated_tag(name):
    d = build_draft(name)
    image = "vllm/vllm-openai"
    want = d.source["image_digest"]
    assert pinning.recipe_digest_note(d, {"image": image, "digest": want, "source": "registry"}).startswith(
        "image digest matches")
    moved = pinning.recipe_digest_note(d, {"image": image, "digest": DIGEST, "source": "registry"})
    assert moved.startswith("WARNING:") and f"--image {image}@{want}" in moved
