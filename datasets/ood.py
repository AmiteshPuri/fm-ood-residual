r"""Out-of-distribution severity generators (spec section 4).

Each OOD category maps a continuous severity delta >= 0 to a regime
override, so distribution shift moves continuously away from training. The
four categories are kept SEPARATE (spec section 5: never collapse them
into a single OOD score) -- robustness is reported per category.

    param : physical-parameter (Reynolds) extrapolation beyond the train
            range. Re = re_max * (1 + delta); nu = 1/Re. (delta=0 sits at
            the train edge, delta=1 doubles Re.)
    ic    : initial-condition distribution shift -- higher-wavenumber ICs
            (unfamiliar states, same governing equation). ic_k_peak scaled.
    forcing : forcing / coefficient shift -- forcing amplitude scaled,
            same PDE family.
    resolution : structural shift -- evaluate at higher grid resolution
            (quantised: delta rounds to a resolution multiplier), testing
            whether robustness is physical or memorised discretisation.

`re_to_nu`/`nu_to_re` centralise the Re<->nu mapping (nu = 1/Re).
"""

from __future__ import annotations

from typing import Any


def re_to_nu(re: float) -> float:
    return 1.0 / re


def nu_to_re(nu: float) -> float:
    return 1.0 / nu


OOD_CATEGORIES = ("param", "ic", "forcing", "resolution")


def ood_regime(category: str, delta: float, base_regime: dict[str, Any], re_max: float = 500.0) -> dict[str, Any]:
    """Return a regime dict shifted from `base_regime` by severity `delta`."""
    r = dict(base_regime)
    if category == "param":
        re = re_max * (1.0 + delta)
        r["nu"] = re_to_nu(re)
    elif category == "ic":
        r["ic_k_peak"] = float(base_regime.get("ic_k_peak", 4.0)) * (1.0 + delta)
    elif category == "forcing":
        base_amp = float(base_regime.get("forcing_amp", 1.0)) or 1.0
        r["forcing_k"] = int(base_regime.get("forcing_k", 4)) or 4
        r["forcing_amp"] = base_amp * (1.0 + delta)
    elif category == "resolution":
        mult = 1 + round(delta)  # quantised: delta~1 -> 2x, delta~3 -> 4x
        res = int(base_regime.get("resolution", 64)) * mult
        r["resolution"] = res
        r["dx"] = 2 * 3.141592653589793 / res
    else:
        raise ValueError(f"unknown OOD category '{category}'; options: {OOD_CATEGORIES}")
    return r
