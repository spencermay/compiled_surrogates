"""Output compression: PCA and wavelet, chosen empirically against a target.

High-dimensional outputs are often redundant: a few hundred output
dimensions may carry only a handful of degrees of freedom. Fitting a
surrogate to predict every dimension is then wasteful. Compressing the
target to a small number of coefficients, fitting in that space, and
reconstructing on predict can train far faster at negligible accuracy
cost -- *if* the compression error stays small relative to the surrogate's
own error.

Two compressors share one interface so they can be compared:

* ``PCACompressor`` -- the optimal *linear, data-learned* basis for
  variance. Flattens the output; needs samples to estimate the basis.
* ``WaveletCompressor`` -- a *fixed* multiresolution basis (needs no
  samples to fit) that is excellent when the output has local / ordered
  structure (a sampled curve, spectrum, or image). Uses the output's
  native geometry (1-D DWT for a sequence, 2-D for a grid).

Selection is empirical (``select_compressor``): for a target output error,
find the coarsest level of each compressor whose *reconstruction* error
(model-free: just truncate and reconstruct held-out outputs) stays within
an allowed share of the error budget, then keep whichever compressor meets
it with the fewest coefficients. An unordered output makes the wavelet
reconstruct poorly, so PCA wins automatically -- the data decides, no
structure declaration needed.

The retained level is found by binary search over coefficient count
(reconstruction error decreases monotonically as coefficients are added),
not a grid sweep, so selection costs ~log2(dim) cheap reconstructions and
never multiplies with the model search.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt
from sklearn.decomposition import PCA

__all__ = [
    "Compressor",
    "PCACompressor",
    "WaveletCompressor",
    "select_compressor",
    "CompressionChoice",
]

_EPS = 1e-12


def _nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Reconstruction nRMSE over all entries, normalized by output std."""
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    scale = float(np.std(y_true))
    if scale < _EPS:
        scale = float(np.mean(np.abs(y_true)))
    if scale < _EPS:
        return 0.0 if rmse < _EPS else float("inf")
    return rmse / scale


class Compressor:
    """Common interface. Fit a basis, keep ``k`` coefficients, transform
    to/from the compressed space. ``max_k`` is the largest meaningful
    coefficient count; reconstruction error is monotone decreasing in k.
    """

    name: str = "base"

    def fit(self, Y: np.ndarray) -> "Compressor":
        raise NotImplementedError

    @property
    def max_k(self) -> int:
        raise NotImplementedError

    def set_k(self, k: int) -> None:
        # Before fit, max_k is unknown; store the desired level and let
        # fit clamp it against the realized coefficient budget.
        try:
            cap = self.max_k
        except Exception:
            self.k = int(max(1, k))
            return
        self.k = int(max(1, min(k, cap)))

    def transform(self, Y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def inverse_transform(self, Yc: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def reconstruction_nrmse(self, Y: np.ndarray) -> float:
        """Model-free: compress and reconstruct Y at the current k."""
        return _nrmse(Y, self.inverse_transform(self.transform(Y)))


class PCACompressor(Compressor):
    name = "pca"

    def fit(self, Y: np.ndarray) -> "PCACompressor":
        Y = np.asarray(Y, dtype=float)
        n, t = Y.shape
        prev_k = getattr(self, "k", None)  # preserve a selected level
        self._full_k = max(1, min(n, t))
        self._pca = PCA(n_components=self._full_k).fit(Y)
        self.k = min(prev_k, self._full_k) if prev_k else self._full_k
        return self

    @property
    def max_k(self) -> int:
        return self._full_k

    def transform(self, Y: np.ndarray) -> np.ndarray:
        full = self._pca.transform(np.asarray(Y, dtype=float))
        return full[:, : self.k]

    def inverse_transform(self, Yc: np.ndarray) -> np.ndarray:
        Yc = np.asarray(Yc, dtype=float)
        # pad the dropped components with zeros before inverting
        padded = np.zeros((Yc.shape[0], self._full_k), dtype=float)
        padded[:, : Yc.shape[1]] = Yc
        return self._pca.inverse_transform(padded)


class WaveletCompressor(Compressor):
    name = "wavelet"

    def __init__(
        self, output_shape: tuple[int, ...], wavelet: str = "db2"
    ) -> None:
        self.output_shape = tuple(output_shape)
        self.wavelet = wavelet
        self._ndim = len(self.output_shape)
        if self._ndim not in (1, 2):
            raise ValueError("WaveletCompressor handles 1-D or 2-D outputs")

    def fit(self, Y: np.ndarray) -> "WaveletCompressor":
        Y = np.asarray(Y, dtype=float)
        prev_k = getattr(self, "k", None)  # preserve a selected level
        # Determine the flat coefficient layout from one example.
        coeffs = self._dwt(Y[0].reshape(self.output_shape))
        self._arr, self._slices = pywt.coeffs_to_array(coeffs)
        self._flat_len = self._arr.size
        # Rank coefficient positions by average magnitude across samples,
        # so "keep k" means keep the k most energetic coefficients.
        flats = np.vstack([self._flatten_coeffs(y) for y in Y])
        self._order = np.argsort(-np.mean(np.abs(flats), axis=0))
        self.k = min(prev_k, self._flat_len) if prev_k else self._flat_len
        return self

    @property
    def max_k(self) -> int:
        return self._flat_len

    def _dwt(self, grid: np.ndarray):
        if self._ndim == 1:
            return pywt.wavedec(grid, self.wavelet, mode="periodization")
        return pywt.wavedec2(grid, self.wavelet, mode="periodization")

    def _idwt(self, coeffs) -> np.ndarray:
        if self._ndim == 1:
            return pywt.waverec(coeffs, self.wavelet, mode="periodization")
        return pywt.waverec2(coeffs, self.wavelet, mode="periodization")

    def _flatten_coeffs(self, y: np.ndarray) -> np.ndarray:
        coeffs = self._dwt(np.asarray(y, dtype=float).reshape(self.output_shape))
        arr, _ = pywt.coeffs_to_array(coeffs)
        return arr.reshape(-1)

    def transform(self, Y: np.ndarray) -> np.ndarray:
        Y = np.asarray(Y, dtype=float)
        keep = self._order[: self.k]
        return np.vstack([self._flatten_coeffs(y)[keep] for y in Y])

    def inverse_transform(self, Yc: np.ndarray) -> np.ndarray:
        Yc = np.asarray(Yc, dtype=float)
        keep = self._order[: Yc.shape[1]]
        out = []
        for row in Yc:
            flat = np.zeros(self._flat_len, dtype=float)
            flat[keep] = row
            arr = flat.reshape(self._arr.shape)
            coeffs = pywt.array_to_coeffs(
                arr, self._slices, output_format=(
                    "wavedec" if self._ndim == 1 else "wavedec2"
                )
            )
            rec = self._idwt(coeffs).reshape(-1)
            out.append(rec[: int(np.prod(self.output_shape))])
        return np.vstack(out)


@dataclass
class CompressionChoice:
    compressor: Compressor | None
    """The chosen compressor set to its level, or None (no compression)."""
    k: int
    reconstruction_nrmse: float
    reason: str
    recon_curve: list[tuple[int, float]] = None  # type: ignore[assignment]
    """Measured ``(k, reconstruction_nrmse)`` points for the chosen
    compressor (from the selection binary search, plus endpoints). Monotone
    decreasing in k. Reused by the learning curve to forecast the
    compression-level tradeoff without re-measuring."""

    def recon_at(self, k: int) -> float:
        """Interpolate the measured reconstruction error at ``k`` coeffs.

        Monotone, so a linear interpolation between the bracketing probes
        is a faithful estimate; clamps to the endpoints outside the range.
        """
        curve = sorted(self.recon_curve or [])
        if not curve:
            return self.reconstruction_nrmse
        ks = [c[0] for c in curve]
        errs = [c[1] for c in curve]
        if k <= ks[0]:
            return errs[0]
        if k >= ks[-1]:
            return errs[-1]
        return float(np.interp(k, ks, errs))

    def k_for_recon(self, max_recon: float) -> int | None:
        """Fewest coefficients whose measured reconstruction error is
        <= ``max_recon``, or None if even the finest probe cannot."""
        curve = sorted(self.recon_curve or [])
        for k, err in curve:
            if err <= max_recon:
                return k
        return None


def _smallest_k_within(
    comp: Compressor, Y: np.ndarray, max_recon_nrmse: float
) -> tuple[int, float, list[tuple[int, float]]]:
    """Binary-search the fewest coefficients whose reconstruction nRMSE is
    <= ``max_recon_nrmse``. Returns (k, achieved_nrmse, probes) where
    ``probes`` are the measured (k, nrmse) points visited. Falls back to
    max_k if even that cannot meet the bound."""
    lo, hi = 1, comp.max_k
    best_k, best_err = comp.max_k, None
    probes: dict[int, float] = {}
    while lo <= hi:
        mid = (lo + hi) // 2
        comp.set_k(mid)
        err = comp.reconstruction_nrmse(Y)
        probes[mid] = err
        if err <= max_recon_nrmse:
            best_k, best_err = mid, err
            hi = mid - 1  # try fewer
        else:
            lo = mid + 1  # need more
    comp.set_k(best_k)
    if best_err is None:
        best_err = comp.reconstruction_nrmse(Y)
        probes[best_k] = best_err
    # Add the extremes so the curve spans the usable range.
    for k_extra in (1, comp.max_k):
        if k_extra not in probes:
            comp.set_k(k_extra)
            probes[k_extra] = comp.reconstruction_nrmse(Y)
    comp.set_k(best_k)
    return best_k, best_err, sorted(probes.items())


def select_compressor(
    Y_fit: np.ndarray,
    Y_eval: np.ndarray,
    *,
    output_shape: tuple[int, ...],
    budget_nrmse: float,
    alpha: float = 0.5,
) -> CompressionChoice:
    """Choose a compressor and level for an output error budget.

    ``budget_nrmse`` is the total output-error budget (e.g. the acceptance
    target). Compression is allowed to consume at most ``alpha`` of it, so
    reconstruction nRMSE must stay <= ``alpha * budget_nrmse``. Among
    compressors that meet the bound, the one needing the fewest
    coefficients wins. Fit on ``Y_fit``, error measured on ``Y_eval``
    (model-free). Returns a no-compression choice if nothing beats the
    full representation usefully.
    """
    max_recon = alpha * budget_nrmse
    n, t = Y_fit.shape

    candidates: list[Compressor] = [PCACompressor().fit(Y_fit)]
    # Wavelet only applies when the output is a 1-D/2-D grid matching t.
    if len(output_shape) in (1, 2) and int(np.prod(output_shape)) == t:
        try:
            candidates.append(
                WaveletCompressor(output_shape).fit(Y_fit)
            )
        except Exception:
            pass

    best: CompressionChoice | None = None
    for comp in candidates:
        k, err, probes = _smallest_k_within(comp, Y_eval, max_recon)
        # Only worth compressing if it actually shrinks the target.
        if err <= max_recon and k < t:
            cand = CompressionChoice(
                compressor=comp,
                k=k,
                reconstruction_nrmse=err,
                reason=(
                    f"{comp.name}: {k}/{t} coeffs, recon nRMSE={err:.3g} "
                    f"<= alpha*target={max_recon:.3g}"
                ),
                recon_curve=probes,
            )
            if best is None or cand.k < best.k:
                best = cand

    if best is None:
        return CompressionChoice(
            compressor=None,
            k=t,
            reconstruction_nrmse=0.0,
            reason=(
                "no compressor met alpha*target with fewer coeffs; "
                "using the full output"
            ),
            recon_curve=[],
        )
    return best
