import pytest
import torch

from attention_test_utils import run_varlen_backward_case, set_seed

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.mark.parametrize("is_sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize(
    "is_causal,is_local", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("is_split_kv", [False, True])
@pytest.mark.parametrize("is_split_qo", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_varlen_backward(
    attention_backend, is_sparse, is_causal, is_local, is_split_kv, is_split_qo, head_dim
):
    set_seed(0)
    run_varlen_backward_case(
        backend=attention_backend,
        is_sparse=is_sparse,
        is_causal=is_causal,
        is_local=is_local,
        is_split_kv=is_split_kv,
        is_split_qo=is_split_qo,
        head_dim=head_dim,
    )
