"""QDiffusion metadata follows all PyTorch module-conversion entry points."""

import copy
from io import BytesIO
import subprocess
import sys

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.qdiffusion import EnergyModel, QDiffusion, SequenceTokenSpec


def _model():
    return QDiffusion(
        nn.Embedding(8, 2), EnergyModel(),
        SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2),
        device="cpu", freeze_proposal=False,
    )


@pytest.mark.parametrize("method,dtype", [
    ("double", torch.float64), ("half", torch.float16), ("bfloat16", torch.bfloat16),
])
def test_dtype_convenience_methods_refresh_metadata(method, dtype):
    model = _model()
    assert getattr(model, method)() is model
    assert model.dtype == dtype
    assert model.device == torch.device("cpu")
    assert next(model.parameters()).dtype == model.dtype
    assert model(torch.tensor([[1, 2]])).dtype == model.dtype
    assert model.float() is model
    assert model.dtype == torch.float32


def test_parent_dtype_conversion_refreshes_child_metadata():
    model = _model()
    parent = nn.ModuleList([model])
    assert parent.to(dtype=torch.float64) is parent
    assert model.dtype == next(model.parameters()).dtype == torch.float64
    assert model(torch.tensor([[1, 2]])).dtype == model.dtype


@pytest.mark.parametrize("nested", [False, True])
def test_meta_device_move_refreshes_metadata(nested):
    model = _model()
    owner = nn.ModuleList([model]) if nested else model
    owner.to("meta")
    assert model.device == next(model.parameters()).device == torch.device("meta")
    # A caller using generator.device should allocate tokens beside the model.
    assert torch.empty((1, 2), dtype=torch.long, device=model.device).device.type == "meta"


def test_reference_tensor_to_retains_pytorch_contract():
    model = _model()
    assert model.to(torch.empty(0, dtype=torch.float64)) is model
    assert model.dtype == torch.float64
    assert model.device == torch.device("cpu")


def test_rejected_conversion_preserves_metadata():
    model = _model()
    with pytest.raises(TypeError):
        model.to(dtype=torch.long)
    assert model.dtype == next(model.parameters()).dtype == torch.float32
    assert model.device == next(model.parameters()).device == torch.device("cpu")


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("target_dtype", [torch.float64, torch.float16, torch.bfloat16])
def test_assign_checkpoint_load_refreshes_metadata(nested, target_dtype):
    """Parameter replacement via load_state_dict(..., assign=True) must sync metadata."""
    source = _model().to(dtype=target_dtype)
    buffer = BytesIO()
    torch.save(source.state_dict(), buffer)
    buffer.seek(0)
    checkpoint = torch.load(buffer, weights_only=True)

    target = _model().to("meta")
    assert target.device == torch.device("meta")
    assert target.dtype == torch.float32
    owner = nn.ModuleList([target]) if nested else target
    state = {f"0.{key}": value for key, value in checkpoint.items()} if nested else checkpoint

    owner.load_state_dict(state, assign=True)

    assert target.device == next(target.parameters()).device == torch.device("cpu")
    assert target.dtype == next(target.parameters()).dtype == target_dtype
    tokens = torch.tensor([[1, 2]], device=target.device)
    logits = target(tokens)
    assert logits.device == torch.device("cpu")
    assert logits.dtype == target_dtype


def test_assign_checkpoint_load_works_after_deepcopy_and_pickle():
    """Deepcopy and pickle keep the post-hook isolated per instance."""
    original = _model().double()
    copied = copy.deepcopy(original)

    cpu_f32_state = _model().state_dict()
    copied.load_state_dict(cpu_f32_state, assign=True)
    assert original.dtype == torch.float64
    assert copied.dtype == torch.float32

    script = (
        "import pickle, torch; from torch import nn; "
        "from kaiwu.torch_plugin.qdiffusion import EnergyModel, QDiffusion, SequenceTokenSpec; "
        "spec = SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2); "
        "m = QDiffusion(nn.Embedding(8, 2), EnergyModel(), spec, device='cpu', freeze_proposal=False).double(); "
        "u = pickle.loads(pickle.dumps(m)); "
        "u.to('meta'); "
        "s = QDiffusion(nn.Embedding(8, 2), EnergyModel(), spec, device='cpu', freeze_proposal=False).state_dict(); "
        "u.load_state_dict(s, assign=True); "
        "assert u.device == torch.device('cpu') and u.dtype == torch.float32"
    )
    result = subprocess.run([sys.executable, "-I", "-c", script], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_assign_checkpoint_load_parameterless_model_keeps_cpu_device():
    """A parameterless QDiffusion handles assign=True without raising."""
    model = QDiffusion(
        nn.Identity(),
        EnergyModel(),
        SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2),
        device="cpu",
        freeze_proposal=False,
    )
    model.load_state_dict({}, assign=True)
    assert model.device == torch.device("cpu")
    assert model.dtype == torch.float32
