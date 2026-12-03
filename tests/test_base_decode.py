import pytest
import torch

from attention_test_utils import run_base_decode_case, set_seed

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.mark.parametrize("is_sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("use_output_buffers", [False, True])
@pytest.mark.parametrize("is_local", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_quant", [False, True])
def test_base_decode(is_sparse, use_output_buffers, is_local, head_dim, is_quant):
    set_seed(0)
    run_base_decode_case(
        is_sparse=is_sparse,
        is_local=is_local,
        use_output_buffers=use_output_buffers,
        is_quant=is_quant,
        head_dim=head_dim,
    )
