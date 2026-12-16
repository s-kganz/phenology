from dataclasses import dataclass
import lightning as pl
import torch
from torchaudio.functional import fftconvolve

from .lr import CosineAnnealingWarmRestartsWithDecayAndLinearWarmup as CyclicCosineAnnealing
from .const import SOS_MODEL_SPEC, EOS_MODEL_SPEC

@dataclass
class ScaledSigmoid(torch.nn.Module):
    '''
    Module for a sigmoid function of the form:
    f(x) = lo + (hi - lo) * sigmoid(slope * x)

    This makes a vertically scaled curve in the range (lo, hi).
    '''
    lo: float
    hi: float
    slope: float
    
    def __post_init__(self):
        super().__init__()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.slope * x)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return torch.logit((x - self.lo) / (self.hi - self.lo)) / self.slope

def angular_mse(y_true, y_hat, y_true_std=None, period=365):
    to_rad = (2 * torch.pi) / period

    y_true_rad = y_true * to_rad
    y_hat_rad  = y_hat  * to_rad

    error_rad = torch.minimum(torch.abs(y_true_rad - y_hat_rad), 2*torch.pi - torch.abs(y_true_rad - y_hat_rad))
    error = error_rad / to_rad

    if y_true_std is not None:
        mse = ((error ** 2) / y_true_std).mean()
    else:
        mse = (error ** 2).mean()
    
    return mse

def jammalamadaka_sharma_corr(alpha, beta, period=365):
    to_rad = (2 * torch.pi) / period

    alpha = alpha * to_rad
    beta  = beta * to_rad
    
    # Compute circular means using mean of sines and cosines
    mean_alpha = torch.arctan2(torch.mean(torch.sin(alpha)), torch.mean(torch.cos(alpha)))
    mean_beta = torch.arctan2(torch.mean(torch.sin(beta)), torch.mean(torch.cos(beta)))
    
    # Compute deviations
    sin_alpha_dev = torch.sin(alpha - mean_alpha)
    sin_beta_dev = torch.sin(beta - mean_beta)
    
    # Calculate numerator and denominator components
    num = torch.sum(sin_alpha_dev * sin_beta_dev)
    den = torch.sqrt(torch.sum(sin_alpha_dev**2) * torch.sum(sin_beta_dev**2))
    
    if den == 0:
        # Zero variance in one array
        return torch.tensor([0.0])
        
    return num / den

class LinkedForcingModel(pl.LightningModule):
    SOS_N_PARAMS = 6
    SOS_LINK_FUNCTIONS = torch.nn.ModuleList([
        ScaledSigmoid(*spec.bounds, 1)
        for spec in SOS_MODEL_SPEC
    ])

    EOS_N_PARAMS = 6
    EOS_LINK_FUNCTIONS = torch.nn.ModuleList([
        ScaledSigmoid(*spec.bounds, 1)
        for spec in EOS_MODEL_SPEC
    ])

    DOY_MAX = 365

    assert SOS_N_PARAMS == len(SOS_LINK_FUNCTIONS)
    assert EOS_N_PARAMS == len(EOS_LINK_FUNCTIONS)
    
    def __init__(
        self, n_features: int, softstep_sharpness: float, loss_alpha: float, loss_beta: float,
        learning_rate: float=0.01, sos_bias_init: torch.Tensor=None, eos_bias_init: torch.Tensor=None
    ):
        super().__init__()

        self.softstep_sharpness = softstep_sharpness
        self.loss_alpha = loss_alpha
        self.loss_beta = loss_beta
        self.learning_rate = learning_rate

        self.save_hyperparameters(
            "n_features",
            "softstep_sharpness",
            "loss_alpha",
            "loss_beta",
            "learning_rate",
            "sos_bias_init",
            "eos_bias_init"
        )

        # Linear transforms of scaled climate parameters
        # to linear predictor space (eta) for both forcing models
        self.Wb_sos = torch.nn.Linear(n_features, self.SOS_N_PARAMS)
        self.Wb_eos = torch.nn.Linear(n_features, self.EOS_N_PARAMS)

        if sos_bias_init is not None:
            with torch.no_grad():
                self.Wb_sos.bias.copy_(sos_bias_init)

        if eos_bias_init is not None:
            with torch.no_grad():
                self.Wb_eos.bias.copy_(eos_bias_init)

    def sos_swq_tmin(self, theta, tavg, tmin, prcp, verbose=False):
        b, c, Preq, Tthres, Tb, Fcrit = torch.split(theta, 1, dim=1)

        # Precip forcing
        P_sigmoid = torch.sigmoid(b * (prcp - c))
        Sw = torch.cumsum(P_sigmoid, axis = -1)
        k = torch.sigmoid(self.softstep_sharpness * (Sw - Preq))

        # Temperature forcing
        T_forcing = k * torch.maximum(torch.tensor([0]), tavg - Tb)
        Sf = torch.cumsum(T_forcing, axis=-1)

        # Reset Sf when tmin < Tthres
        # reset_vals == Sf when tmin < Tthres, and 0 otherwise
        reset_vals = Sf * torch.sigmoid(self.softstep_sharpness * (Tthres - tmin))
        # cummax returns a tuple of values, indices. We just need the values.
        subtract_mask = torch.cummax(reset_vals, axis=-1).values
        Sf_with_reset = Sf - subtract_mask

        # Use softstep to get threshold when Sf > Fcrit
        crossed = torch.sigmoid(self.softstep_sharpness * (Sf_with_reset - Fcrit))
        # Don't allow later crossings from early-fall frosts to contaminate greenup
        crossed_mono = torch.cummax(crossed, axis=-1).values
        # A Large difference in crossing value implies greenup happened
        cross_diff = torch.diff(crossed_mono, n=1, dim=-1, prepend=torch.zeros(crossed.shape[0], 1))
        # Force positive diff so that resets late in the year don't break anything
        # and so that we don't have a fully zero time series.
        cross_diff = torch.maximum(torch.tensor([1e-5]), cross_diff)
        # Normalize diff so that weighted average is on same scale as DOY
        cross_diff_norm = cross_diff / torch.sum(cross_diff, -1, keepdim=True)

        doys = torch.arange(cross_diff_norm.shape[-1]) + 1

        doy_cross = torch.sum(cross_diff_norm * doys, -1)

        if verbose:
            return (
                P_sigmoid,
                Sw,
                k,
                T_forcing,
                Sf,
                Sf_with_reset,
                crossed,
                cross_diff,
                doy_cross
            )
        else:
            return doy_cross

    def eos_cdd_w3(self, theta, tavg, tmin, prcp, sos_doy, verbose=False):
        tbase, alpha, Fcrit, Pcrit, dp, dt = torch.split(theta, 1, dim=1)

        # doys = (1, time)
        # sos_doy = (..., 1)
        # dt = (..., 1)
        # tavg/tmin/prcp = (..., time)
        # Block anything from accumulating until after sos_doy + dt days
        doys = torch.arange(tavg.shape[-1])+1
        doys = doys[None, ...]
        past_dt_k = torch.sigmoid(self.softstep_sharpness * (doys - (sos_doy + dt)))

        # Temperature forcing accumulates when tmin < tbase
        # n.b. sign convention is that accumulation is positive
        cdd = torch.maximum(torch.tensor([0]), tbase - tmin) * past_dt_k
        cdd_acc = torch.cumsum(cdd, dim=-1)
        Sf = torch.sigmoid(self.softstep_sharpness * (cdd_acc - Fcrit))

        # Track a weighted moving sum of precip. The parameter dp
        # varies, so we have to build a cursed ragged convolution
        # kernel.
        
        # Once the kernel exceeds dp days, it drops to zero so those 
        # time steps stop contributing to Sw.
        past_dp_k = torch.sigmoid(self.softstep_sharpness * (dp - doys))
        
        prcp_kernel = (alpha ** doys) * past_dp_k
        fullconv = fftconvolve(prcp, prcp_kernel, mode="full")
        leftconv = fullconv[..., :tavg.shape[-1]]
        Sw = torch.sigmoid(self.softstep_sharpness * (Pcrit - leftconv)) * past_dt_k

        # Same approach as with sos_swq_tmin to get the SOS date
        crossed = torch.maximum(Sf, Sw)
        crossed_mono = torch.cummax(crossed, axis=-1).values
        # Prepend implicitly assumes 2D input
        cross_diff = torch.diff(crossed_mono, n=1, dim=-1, prepend=torch.zeros(crossed.shape[0], 1))
        cross_diff = torch.maximum(cross_diff, torch.tensor([1e-5]))
        cross_diff_norm = cross_diff / torch.sum(cross_diff, -1, keepdim=True)
        doy_cross = torch.sum(cross_diff_norm * doys, dim=-1)
        
        if verbose:
            return (
                cdd_acc,
                prcp_kernel,
                Sf,
                Sw,
                crossed,
                cross_diff_norm,
                doy_cross
            )
        else:
            return doy_cross
        
    def forward(self, X, tavg, tmin, prcp, known_sos_doy=None, verbose=False):
        # Check inputs
        assert tavg.shape[-1] == tmin.shape[-1] == prcp.shape[-1] == self.DOY_MAX
        
        sos_eta = self.Wb_sos(X)
        sos_theta = torch.stack([f(col) for f, col in zip(self.SOS_LINK_FUNCTIONS, sos_eta.unbind(dim=1))], dim=1)
        sos_out = self.sos_swq_tmin(sos_theta, tavg, tmin, prcp, verbose=verbose)
        sos_doy = sos_out[-1] if verbose else sos_out

        eos_eta = self.Wb_eos(X)
        eos_theta = torch.stack([f(col) for f, col in zip(self.EOS_LINK_FUNCTIONS, eos_eta.unbind(dim=1))], dim=1)
        eos_out = self.eos_cdd_w3(
            eos_theta, tavg, tmin, prcp, 
            sos_doy=sos_doy[..., None] if known_sos_doy is None else known_sos_doy[..., None], 
            verbose=verbose
        )
        
        return sos_theta, eos_theta, sos_out, eos_out
        
    def _get_sos_loss(self, theta, sos_swq_out, y_true, y_true_std=None):
        cross_doy = sos_swq_out[-1]

        # Predictive accuracy terms
        # Divide by 100 to put mse on a similar scale to correlation
        # and shortfall loss.
        mse = angular_mse(y_true, cross_doy, y_true_std) / 100
        corr  = jammalamadaka_sharma_corr(y_true, cross_doy)

        # Penalize failed greenups - get the highest values of Sw and Sf
        Sw = sos_swq_out[1]
        Sf = sos_swq_out[5]
        Preq = theta[:, 2]
        Fcrit = theta[:, 5]

        prcp_shortfall = (Preq - torch.amax(Sw, dim=1)) / torch.maximum(torch.tensor([1e-8]), Preq)
        temp_shortfall = (Fcrit - torch.amax(Sf, dim=1)) / torch.maximum(torch.tensor([1e-8]), Fcrit)
        combined_shortfall = torch.mean(torch.maximum(torch.tensor([0]), prcp_shortfall + temp_shortfall))

        # Combine with regularization hyperparameters
        loss = mse + (self.loss_alpha * corr) + (self.loss_beta * combined_shortfall)
        return loss

    def _get_eos_loss(self, theta, eos_cdd_out, y_true, y_true_std=None):
        # Predictive accuracy
        cross_doy = eos_cdd_out[-1]
        mse = angular_mse(y_true, cross_doy, y_true_std) / 100
        corr  = jammalamadaka_sharma_corr(y_true, cross_doy)

        # Penalize failed senescence - this model uses the "or" threshold on Sf and Sw
        # so a "failed" senescence penalty is the maximum of these two relative to
        # the forcing requirement.
        Sf = eos_cdd_out[2]
        Sw = eos_cdd_out[4]
        Fcrit = theta[:, 2]
        Pcrit = theta[:, 3]
        prcp_shortfall = (Pcrit - torch.amax(Sw, dim=1)) / torch.maximum(torch.tensor([1e-8]), Pcrit)
        temp_shortfall = (Fcrit - torch.amax(Sf, dim=1)) / torch.maximum(torch.tensor([1e-8]), Fcrit)
        combined_shortfall = torch.mean(torch.maximum(torch.tensor([0]), torch.maximum(prcp_shortfall, temp_shortfall)))

        # Combine with hyperparameters
        loss = mse + (self.loss_alpha * corr) + (self.loss_beta * combined_shortfall)
        return loss
    
    def training_step(self, batch, batch_idx):
        X, tavg, tmin, prcp, y_sos, y_sos_std, y_eos, y_eos_std = batch
        sos_theta, eos_theta, sos_swq_out, eos_cdd_out = self.forward(X, tavg, tmin, prcp, known_sos_doy=y_sos, verbose=True)
        sos_loss = self._get_sos_loss(sos_theta, sos_swq_out, y_sos, y_sos_std)
        eos_loss = self._get_eos_loss(eos_theta, eos_cdd_out, y_eos, y_eos_std)
        loss = sos_loss + eos_loss
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, batch_idx):
        X, tavg, tmin, prcp, y_sos, y_sos_std, y_eos, y_eos_std = batch
        sos_theta, eos_theta, sos_swq_out, eos_cdd_out = self.forward(X, tavg, tmin, prcp, known_sos_doy=y_sos, verbose=True)
        sos_loss = self._get_sos_loss(sos_theta, sos_swq_out, y_sos, y_sos_std)
        eos_loss = self._get_eos_loss(eos_theta, eos_cdd_out, y_eos, y_eos_std)
        loss = sos_loss + eos_loss
    
        # Here we also get the vanilla MSEs on SOS/EOS for monitoring
        sos_mse = angular_mse(y_sos, sos_swq_out[-1])
        eos_mse = angular_mse(y_eos, eos_cdd_out[-1])
        mse = (sos_mse + eos_mse) / 2
        self.log("valid_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log("valid_sos_mse", sos_mse, prog_bar=True, on_epoch=True, on_step=False)
        self.log("valid_eos_mse", eos_mse, prog_bar=True, on_epoch=True, on_step=False)
        self.log("valid_mse", mse, prog_bar=False, on_epoch=True, on_step=False)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        scheduler = CyclicCosineAnnealing(
            optimizer, T_0=20, warmup_steps=50, decay=0.75
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "valid_loss"}
