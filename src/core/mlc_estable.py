"""Exact local MLC interface. Both public imports use the same decoder and tie rule."""
import math
import numpy as np

from .island_decoder import DecodeResult as MLCResult, IslandDecoder, POSTERIOR_CUT
from .island_decoder import _mlc_decision, logical_class


def local_mlc(model, island, mech_cap=120):
    """Return class, log odds, log posterior loss and algebraic unanimity."""
    representative, gap, risk, rank_zero, exact = _mlc_decision(model, island, 12, mech_cap)
    marks = model.mech_obs[np.asarray(island.mechs, dtype=int)]
    if exact is None:
        log_loss = math.log(risk) if risk else -math.inf
    else:
        log_loss = -float(np.logaddexp(0.0, gap))
    return logical_class(representative, marks), gap, log_loss, rank_zero


def accepts(result):
    """Inclusive 0.001 cut after the nullity cap has been enforced by the decoder."""
    risk = result.max_post_fail_exact
    return result.mle_fallbacks == 0 and risk is not None and 1000 * risk.numerator <= risk.denominator
