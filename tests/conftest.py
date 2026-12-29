import pytest
import torch

from attention_backend import SUPPORTED_BACKENDS, get_attention_backend


def pytest_addoption(parser):
    group = parser.getgroup("attention backend")
    group.addoption(
        "--backend",
        action="append",
        choices=SUPPORTED_BACKENDS,
        help="Attention backend to test (repeatable; default: all backends)",
    )


def pytest_generate_tests(metafunc):
    if "attention_backend" not in metafunc.fixturenames:
        return
    selected = metafunc.config.getoption("--backend") or SUPPORTED_BACKENDS
    backends = list(dict.fromkeys(selected))
    metafunc.parametrize("attention_backend", backends, indirect=True, ids=backends)


@pytest.fixture
def attention_backend(request):
    name = request.param

    if name == "gluon":
        if not torch.cuda.is_available():
            pytest.skip("Gluon requires CUDA")
        if torch.cuda.get_device_capability()[0] not in (8, 9, 10):
            pytest.skip("Gluon tests currently target SM80, SM90, and SM100")

    return get_attention_backend(name)
