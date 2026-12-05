"""Improved quantized fidelity does not imply the separate quality contract passes."""
import pytest

from flashspec_qwen_38fn.bench_r8_cold import moe_error_band, moe_reference_sane


@pytest.mark.parametrize('fp,base,cand,failed_ratio', [
    (
        dict(max_abs_diff=0.0002429857850074768, mean_abs_diff=1.3103800483804662e-05,
             rel_l2=0.0022758671548217535, cosine=0.9999973773956299),
        dict(max_abs_diff=0.005206376314163208, mean_abs_diff=0.0006777844973839819,
             rel_l2=0.10536640882492065, cosine=0.9944429993629456),
        dict(max_abs_diff=0.00681237131357193, mean_abs_diff=0.0006777281523682177,
             rel_l2=0.10513019561767578, cosine=0.9944730401039124),
        'max_abs_diff',
    ),
    (
        dict(max_abs_diff=0.00020148605108261108, mean_abs_diff=2.2828684450360015e-05,
             rel_l2=0.0027050625067204237, cosine=0.9999963045120239),
        dict(max_abs_diff=0.007729165256023407, mean_abs_diff=0.0010745831532403827,
             rel_l2=0.10895968228578568, cosine=0.9940562844276428),
        dict(max_abs_diff=0.007729165256023407, mean_abs_diff=0.0010991399176418781,
             rel_l2=0.11192198097705841, cosine=0.9937585592269897),
        'cosine_loss',
    ),
])
def test_measured_rejections_obey_original_contract(fp, base, cand, failed_ratio):
    assert moe_reference_sane(fp)
    assert cand['rel_l2'] <= 1.05 * base['rel_l2']
    assert cand['mean_abs_diff'] <= 1.05 * base['mean_abs_diff']
    if failed_ratio == 'max_abs_diff':
        assert cand['max_abs_diff'] > 1.25 * base['max_abs_diff']
        assert 1 - cand['cosine'] <= 1.05 * (1 - base['cosine'])
    else:
        assert cand['max_abs_diff'] <= 1.25 * base['max_abs_diff']
        assert 1 - cand['cosine'] > 1.05 * (1 - base['cosine'])
    assert not moe_error_band(fp, base, cand)
    assert moe_error_band(fp, base, base)  # The reference quality itself is accepted.


def test_baseline_error_can_cancel_quantization_error():
    # Q is the quantized operation, U the unquantized one, B an imperfect backend.
    # C implements Q exactly, but B's implementation error partly cancels Q-U.
    q, u, b, c = 1.0, 1.1, 1.01, 1.0

    def error(reference, actual):
        absolute = abs(actual - reference)
        return dict(max_abs_diff=absolute, mean_abs_diff=absolute,
                    rel_l2=absolute / abs(reference), cosine=1.0)

    assert abs(c - q) < abs(b - q)
    assert abs(c - u) > abs(b - u)
    assert not moe_error_band(error(q, c), error(u, b), error(u, c))


def test_unquantized_quality_cannot_override_bad_quantized_fidelity():
    bad_fp = dict(max_abs_diff=0.2, mean_abs_diff=0.1, rel_l2=0.2, cosine=0.98)
    uq = dict(max_abs_diff=0.01, mean_abs_diff=0.001, rel_l2=0.01, cosine=0.9999)
    assert not moe_error_band(bad_fp, uq, uq)
