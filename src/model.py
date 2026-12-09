import numpy as np
from scipy.signal import fftconvolve
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
from typing import Literal

class CircularTransformer(BaseEstimator, TransformerMixin):
    '''
    Implements an angular transformation of the target variable. This transformation
    is used in, for example:

    https://bg.copernicus.org/articles/17/3991/2020/
    '''
    def __init__(self, cycle_length=365):
        self.cycle_length = cycle_length
        self.to_rad_ = (2 * np.pi) / cycle_length
        self.mean_angle_ = None

    def to_radians(self, x):
        return x * self.to_rad_

    def from_radians(self, x):
        return x / self.to_rad_
        
    def fit(self, X, y=None):
        self.mean_angle_ = np.mean(self.to_radians(X))
        return self
        
    def transform(self, X, y=None):
        return np.tan((self.to_radians(X) - self.mean_angle_) / 2)

    def inverse_transform(self, X, y=None):
        return self.from_radians(2 * np.atan(X) + self.mean_angle_)

def jammalamadaka_sharma_corr(alpha, beta, cycle_length=365):
    """
    Computes the Jammalamadaka-Sharma circular correlation coefficient.
    """
    alpha = np.asarray(alpha)
    beta = np.asarray(beta)

    alpha = alpha * (2 * np.pi) / cycle_length
    beta  = beta * (2 * np.pi) / cycle_length
    
    # Compute circular means using mean of sines and cosines
    mean_alpha = np.arctan2(np.mean(np.sin(alpha)), np.mean(np.cos(alpha)))
    mean_beta = np.arctan2(np.mean(np.sin(beta)), np.mean(np.cos(beta)))
    
    # Compute deviations
    sin_alpha_dev = np.sin(alpha - mean_alpha)
    sin_beta_dev = np.sin(beta - mean_beta)
    
    # Calculate numerator and denominator components
    num = np.sum(sin_alpha_dev * sin_beta_dev)
    den = np.sqrt(np.sum(sin_alpha_dev**2) * np.sum(sin_beta_dev**2))
    
    if den == 0:
        return 0.0
    return num / den

def angular_absolute_error(y_true, y_hat, cycle_length=365):
    to_rad = (2 * np.pi) / cycle_length
    
    y_true_rad = y_true * to_rad
    y_hat_rad  = y_hat  * to_rad

    error_rad = np.minimum(np.abs(y_true_rad - y_hat_rad), 2*np.pi - np.abs(y_true_rad - y_hat_rad))

    return error_rad / to_rad

def angular_signed_error(y_true, y_hat, cycle_length=365):
    to_rad = (2 * np.pi) / cycle_length
    
    y_true_rad = y_true * to_rad
    y_hat_rad  = y_hat  * to_rad

    # Take residual with smaller absolute value
    resid1 = y_hat_rad - y_true_rad
    resid2 = 2*np.pi - (y_hat_rad - y_true_rad)

    error_rad = np.where(np.abs(resid1) < np.abs(resid2), resid1, resid2)

    return error_rad / to_rad

def angular_root_mean_square_error(y_true, y_hat, cycle_length=365):
    residual = angular_absolute_error(y_true, y_hat, cycle_length)
    return np.sqrt(np.mean(residual ** 2))

def angular_norm_mean_square_error(y_true: np.ndarray, y_hat: np.ndarray, cycle_length=365) -> float:
    residual = angular_absolute_error(y_true, y_hat, cycle_length=cycle_length)
    return np.mean(residual) / y_true.std()

def model_performance(y_true, y_hat, cycle_length=365):
    return pd.DataFrame(data=dict(
        metric=["js_correlation", "angular_mae", "angular_rmse"],
        value=[
            jammalamadaka_sharma_corr(y_true, y_hat, cycle_length),
            angular_absolute_error(y_true, y_hat, cycle_length).mean(),
            angular_root_mean_square_error(y_true, y_hat, cycle_length)
        ]
    ))

def sos_swq_tmin(
    tavg: np.ndarray[float], tmin: np.ndarray[float], precipitation: np.ndarray[float],
    b: float, c: float, # precip sigmoid
    Preq: float, # cumulative precip requirement
    Tthres: float, Tb: float, # temperature forcing parameters
    Fcrit: float, # total forcing parameter
    verbose: bool=False
):
    # Encode precip forcing as sigmoid response
    P_sigmoid = 1 / (1 + np.exp(-b * (precipitation - c)))

    # Find when precip forcing is reached
    Sw = np.cumsum(P_sigmoid, axis=-1)
    k = np.where(Sw >= Preq, 1, 0)

    # Accumulate temperature forcing after precip forcing is reached
    T_forcing = k * np.maximum(0, tavg - Tb)
    Sf = np.cumsum(T_forcing, axis=-1)

    # Reset the cumsum when temprature < Tthres
    reset_vals = np.zeros_like(T_forcing)
    reset_indices = np.where(tmin <= Tthres)
    reset_vals[reset_indices] = Sf[reset_indices]
    subtract_mask = np.maximum.accumulate(reset_vals, axis=-1)
    Sf = Sf - subtract_mask
    doy_sos = np.argmax(Sf >= Fcrit, axis=-1)
    
    # Return running arrays so we can verify that this works
    if verbose:
        return (
            P_sigmoid,
            Sw,
            k,
            T_forcing,
            Sf,
            doy_sos
        )
    else:
        return doy_sos

def sos_swq_tmin_with_diagnostics(tavg, tmin, precipitation,
                                   b, c, Preq, Tthres, Tb, Fcrit):
    """Same mechanics as sos_swq_tmin, but also returns, per sample:
      - doy_sos   : DOY, with never-reached cases set to n_days (end of
                    record = "very late") instead of the misleading 0.
      - precip_shortfall : max(0, Preq - Sw_final) / Preq  (0 if reached)
      - forcing_shortfall: max(0, Fcrit - Sf_max) / Fcrit  (0 if reached)
    Works for a single sample (1-D daily arrays) or batched (2-D, axis=-1
    is the day axis), matching sos_swq_tmin's own broadcasting.
    """
    P_sigmoid, Sw, k, T_forcing, Sf, doy_sos = sos_swq_tmin(
        tavg, tmin, precipitation, b, c, Preq, Tthres, Tb, Fcrit, verbose=True
    )
    n_days = tavg.shape[-1]

    precip_reached = Sw[..., -1] >= Preq
    forcing_reached = np.any(Sf >= Fcrit, axis=-1)
    never_reached = ~(precip_reached & forcing_reached)

    doy_sos = np.where(never_reached, n_days, doy_sos)

    precip_shortfall = np.maximum(0.0, Preq - Sw[..., -1]) / np.maximum(Preq, 1e-8)
    forcing_shortfall = np.maximum(0.0, Fcrit - np.max(Sf, axis=-1)) / np.maximum(Fcrit, 1e-8)

    return doy_sos, precip_shortfall, forcing_shortfall

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1 + np.exp(-x))

def sos_swq_tmin_with_softstep(
    tavg: np.ndarray[float], tmin: np.ndarray[float], prcp: np.ndarray[float],
    b: float, c: float, # precip sigmoid
    Preq: float, # cumulative precip requirement
    Tthres: float, Tb: float, # temperature forcing parameters
    Fcrit: float, # total forcing parameter
    softstep_sharpness: float, # transition sharpness parameter
    verbose: bool=False
):
    '''
    Replicates sos_swq_tmin but with sigmoidal softsteps instead of
    discrete transitions. This implementation is provided to ensure
    parity with th torch model.
    '''
    # Do this import in the function so dask workers can find 
    # expit.
    from scipy.special import expit
    
    # Precip forcing
    P_sigmoid = expit(b * (prcp - c))
    Sw = np.cumsum(P_sigmoid, axis = -1)
    k = expit(softstep_sharpness * (Sw - Preq))

    # Temperature forcing
    T_forcing = k * np.maximum(0, tavg - Tb)
    Sf = np.cumsum(T_forcing, axis=-1)

    # Reset Sf when tmin < Tthres
    # reset_vals == Sf when tmin < Tthres, and 0 otherwise
    reset_vals = Sf * expit(softstep_sharpness * (Tthres - tmin))
    # cummax returns a tuple of values, indices. We just need the values.
    subtract_mask = np.maximum.accumulate(reset_vals, axis=-1)
    Sf_with_reset = Sf - subtract_mask

    # Use softstep to get threshold when Sf > Fcrit
    crossed = expit(softstep_sharpness * (Sf_with_reset - Fcrit))
    # Once threshold is reached, prevent going back toward zero if e.g.
    # fall frost resets Sf.
    crossed_mono = np.maximum.accumulate(crossed, axis=-1)
    # A Large difference in crossing value implies greenup happened
    cross_diff = np.diff(crossed_mono, n=1, axis=-1, prepend=0)
    # Force positive diff so that resets late in the year don't break anything
    # and so that we don't have a fully zero time series.
    cross_diff = np.maximum(1e-5, cross_diff)
    # Normalize diff so that weighted average is on same scale as DOY
    cross_diff_norm = cross_diff / np.sum(cross_diff, axis=-1, keepdims=True)

    doys = np.arange(cross_diff_norm.shape[-1]) + 1

    doy_cross = np.sum(cross_diff_norm * doys, axis=-1)
    
    if verbose:
        return (
            P_sigmoid,
            Sw,
            k,
            T_forcing,
            Sf,
            Sf_with_reset,
            doy_cross
        )
    else:
        return doy_cross

def eos_cdd_w3_with_softstep(
    # Daily weather arrays
    tmin: np.ndarray[float], prcp: np.ndarray[float],
    # Accumulation parameters
    tbase: np.ndarray[float], alpha: np.ndarray[float], 
    # Threshold parameters
    Fcrit: np.ndarray[float], Pcrit: np.ndarray[float],
    # Delay parameters
    sos_doy: np.ndarray[float], dp: int, dt: int,
    softstep_sharpness: float=1.0,
    verbose: bool=False, 
    threshold: Literal["or", "and"]="or"
):
    '''
    Implementation of the CDD_W3 model from [https://doi.org/10.1007/s00442-025-05675-7]
    with softstep thresholding to ensure differentiability.

    The `verbose` parameter controls whether intermediate calculations
    are returned for debugging. The `threshold` parameter controls whether
    reaching one of Fcrit or Pcrit triggers EOS, or whether both thresholds
    must be reached to trigger EOS.
    '''
    # Constant to prevent anything from happening until after
    # sos_doy + dt days into the time series.
    doy = np.arange(tmin.shape[-1])[:, np.newaxis] + 1
    doy_grid = np.tile(doy, (tmin.shape[0], 1))
    dt_k = sigmoid(softstep_sharpness * (doy_grid - (sos_doy+dt)))

    # Temperature forcing accumulates when tmin < tbase
    # n.b. accumulation is positive
    cdd = np.maximum(0, tbase - tmin) * dt_k
    cdd_acc = np.cumsum(cdd, axis=-1)
    Sf = sigmoid(softstep_sharpness * (cdd_acc - Fcrit))

    # Track a weighted moving sum of precip. Since dp is allowed to vary across
    # transitions we have to build a ragged kernel whose shape is defined
    # by the largest lookback window. The FFT convolve is effectively doing
    # the weighted sum.
    dp_max = np.max(dp)
    lookback_idx = np.tile(np.arange(dp_max), (dp.shape[0], 1))
    kernel = alpha ** lookback_idx
    fullconv = fftconvolve(prcp, kernel[:, ::-1], mode="full", axis=-1)
    # This slice is equivalent to the zero-padded, right-aligned correlation
    rightconv = fullconv[:, :prcp.shape[-1]]
    Sw = sigmoid(softstep_sharpness * (Pcrit - rightconv)) * dt_k

    if threshold == "and":
        crossed = Sw * Sf
    elif threshold == "or":
        crossed = np.maximum(Sw, Sf)

    cross_diff = np.diff(crossed, n=1, axis=-1, prepend=0)
    cross_diff = np.maximum(1e-5, cross_diff)
    cross_diff_norm = cross_diff / np.sum(cross_diff, axis=-1, keepdims=True)

    doy_cross = np.sum(cross_diff_norm * doy, axis=-1)

    if verbose:
        return (
            dt_k,
            cdd_acc,
            Sf,
            rightconv,
            Sw,
            crossed,
            doy_cross
        )
    else:
        return doy_cross

    
    

    
    
    


