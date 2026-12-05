import jax.numpy as jnp
from flax import linen as nn

from src import distmaps, distributions, networks
from src.rp_slam.config import Config as RPConfig
from src.rp_slam.free_energy import rpm_fe, ramp_fe
from src.rp_slam.recognition import rpm, ramp, ramp_lstm
from src.svae_slam.config import Config as SVAEConfig
from src.svae_slam.model import svae, ekf
from src.svae_slam.free_energy import svae_fe, ekf_fe


def _make_prior(D, kernel, config):

    if kernel in ("rpssm", "svae", "ekf"):
        config.stabilise_A = "clip"
        PRIOR = distributions.LGStationaryParam(
            stationary=True, 
            A=0.5 * jnp.eye(D), 
            action_conditioned=False,
        )

    elif kernel == "ramp":
        PRIOR = rpm.GaussianRecognition(
            network=networks.TanhMLP([128, 128]),
            dist_map=distmaps.MVNCholeskySoftplus(D),
            constant_cov=True,
        )

    elif kernel in ("ramp-lstm", "ramp-lstm-residual"):

        if  kernel == "ramp-lstm-residual":
            post_network = networks.ResidualMLP([128, 128])
        else:
            post_network = networks.MLP([128, 128])

        PRIOR = ramp_lstm.LSTMGaussianRecognition(
            network=nn.LSTMCell(features=128),
            post_network=post_network,
            dist_map=distmaps.MVNCholeskySoftplus(D),
            constant_cov=True,
        )

    else: 
        raise NotImplementedError(f"kernel {kernel} not implemented in setup.py")

    return PRIOR, config


def _make_decoder(svae_like, obs_dim, image, dec_lr, config):

    if svae_like:
        if obs_dim is None:
            raise ValueError("obs_dim is required for generative kernels.")
        
        dist_map = (
            distmaps.MVNDiagVector(obs_dim) if image
            else distmaps.MVNCholeskySoftplus(obs_dim)
        )

        config.generation.lr = dec_lr
        DEC = rpm.GaussianRecognition(
            network=networks.MLP([256, 256, 256]),
            dist_map=dist_map,
            constant_cov=True,
        )
        return DEC, config

    return None, config


def setup(
    kernel: str,
    latent_dim: int,
    batch_size: int,
    num_iter: int,
    seed: int,
    prior_lr: float = 5e-5,
    rec_lr: float = 5e-5,
    dec_lr: float = 5e-5,
    obs_dim: int = None,
    dataset: str = "sensor",
):
    if kernel not in ("rpssm", "ramp", "svae", "ekf", "ramp-lstm", "ramp-lstm-residual"):
        raise ValueError(f"Unknown kernel: {kernel}")

    D = latent_dim
    image = dataset in ("image", "greyscale", "corrupted", "uninformative", "corrupted-uninformative")
    svae_like = kernel in ("svae", "ekf")
    Config = SVAEConfig if svae_like else RPConfig
    CFG = Config(num_iter=num_iter, batch_size=batch_size, jit=True, seed=seed)
    CFG.prior.lr = prior_lr
    CFG.recognition.lr = rec_lr

    network = (
        networks.CNN([
            {"features": 64, "kernel_size": 5},
            {"features": 128, "kernel_size": 3},
            {"features": 256, "kernel_size": 3},
        ]) if image else networks.MLP([256, 256, 256])
    )
    REC = rpm.GaussianRecognition(
        network=network,
        dist_map=distmaps.MVNCholeskySoftplus(D),
        constant_cov=True,
    )
    PRIOR, CFG = _make_prior(D, kernel, CFG)
    DEC, CFG = _make_decoder(svae_like, obs_dim, image, dec_lr, CFG)
    
    if kernel == "ramp":
        MODEL = ramp.RAMPSSM(
            latent_dim=D, 
            recognition=(REC,), 
            message_network=PRIOR,
            action_conditioned=False,
        )
        MODEL_FE = ramp_fe.ConstrainedIVFreeEnergy(model=MODEL)

    elif kernel == "rpssm":
        MODEL = rpm.RPSSM(
            prior=PRIOR, 
            recognition=(REC,)
        )
        MODEL_FE = rpm_fe.ConstrainedIVFreeEnergy(model=MODEL)

    elif kernel == "svae":
        MODEL = svae.SVAE(
            prior=PRIOR,
            recognition=(REC,), 
            generation=(DEC,)
            )
        MODEL_FE = svae_fe.FreeEnergy(model=MODEL)

    elif kernel in ("ramp-lstm", "ramp-lstm-residual"):
        MODEL = ramp_lstm.RAMPLSTM(
            latent_dim=D,
            recognition=(REC,),
            message_network=PRIOR,
            action_conditioned=False,
        )
        MODEL_FE = ramp_fe.ConstrainedIVFreeEnergy(model=MODEL)

    else:
        MODEL = ekf.EKF(
            prior=PRIOR,
            dyn=nn.Sequential([networks.MLP([128, 128]), nn.Dense(D)]),
            recognition=(REC,), generation=(DEC,),
        )
        MODEL_FE = ekf_fe.FreeEnergy(model=MODEL)

    return CFG, MODEL_FE
