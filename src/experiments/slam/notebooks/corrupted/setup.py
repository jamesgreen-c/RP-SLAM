import jax.numpy as jnp
from flax import linen as nn

from src import distmaps, distributions, networks
from src.rp_slam.config import Config as RPConfig
from src.rp_slam.free_energy import rpm_fe, ramp_fe
from src.rp_slam.recognition import rpm, ramp, ramp_lstm, ramp_attention
from src.svae_slam.config import Config as SVAEConfig
from src.svae_slam.model import svae
from src.svae_slam.free_energy import svae_fe
from src.svae_slam.model import ramp_svae
from src.svae_slam.free_energy import ramp_svae_fe
from src.svae_slam.model import ekf
from src.svae_slam.free_energy import ekf_fe


def setup(
    kernel: str,
    latent_dim: int,
    batch_size: int,
    num_iter: int,
    seed: int,
    prior_lr: float = 1e-4,
    rec_lr: float = 1e-4,
    dec_lr: float = 1e-4,
    obs_dim: int = None
):
    if kernel not in {"ramp", "ramp-lstm", "ramp-attention", "rpssm", "svae", "ramp-svae", "ekf"}:
        raise NotImplementedError(f"{kernel} not implemented in setup.py")

    D = latent_dim
    svae_like = (kernel == "svae" or kernel == "ramp-svae" or kernel == "ekf")
    Config = SVAEConfig if svae_like else RPConfig

    CFG = Config(
        num_iter=num_iter,
        batch_size=batch_size,
        jit=True,
        seed=seed,
    )
    CFG.prior.lr = prior_lr
    CFG.recognition.lr = rec_lr

    REC = rpm.GaussianRecognition(
        network=networks.CNN([{"features": 64, "kernel_size": 5},
                              {"features": 128, "kernel_size": 3},
                              {"features": 256, "kernel_size": 3}]),
        dist_map=distmaps.MVNCholeskySoftplus(D),
        constant_cov=True,
    )

    # model definition
    if kernel == "ramp":
        RPM = rpm.GaussianRecognition(
            network=networks.ResidualMLP([128, 128]),
            # network=networks.TanhMLP([128, 128]),
            dist_map=distmaps.MVNCholeskySoftplus(D),
            constant_cov=True
        )
        MODEL = ramp.RAMPSSM(
            latent_dim=D,
            recognition=(REC,),
            message_network=RPM,
            action_conditioned=False
        )
        MODEL_FE = ramp_fe.ConstrainedIVFreeEnergy(model=MODEL)

    elif kernel == "ramp-lstm":
        RPM = ramp_lstm.LSTMGaussianRecognition(
            network=nn.LSTMCell(features=128),
            post_network=networks.ResidualMLP([128]),
            dist_map=distmaps.MVNCholeskySoftplus(D),
            constant_cov=True
        )
        print(type(RPM.post_network))
        MODEL = ramp_lstm.RAMPLSTM(
            latent_dim=D,
            recognition=(REC,),
            message_network=RPM,
            action_conditioned=False
        )
        MODEL_FE = ramp_fe.ConstrainedIVFreeEnergy(model=MODEL)

    elif kernel == "ramp-attention":
        RPM = ramp_attention.AttentionGaussianRecognition(
            network=ramp_attention.Attention(features=128, num_heads=4),
            post_network=networks.ResidualMLP([128]),
            dist_map=distmaps.MVNCholeskySoftplus(D),
            constant_cov=True,
        )
        print(type(RPM.post_network))
        MODEL = ramp_attention.RAMPAttention(
            latent_dim=D,
            recognition=(REC,),
            message_network=RPM,
            action_conditioned=False,
        )
        MODEL_FE = ramp_fe.ConstrainedIVFreeEnergy(model=MODEL)

    elif kernel == "rpssm":
        CFG.stabilise_A = "clip"
        
        # Match the existing RPSSM prior initialisation.
        PRIOR = distributions.LGStationaryParam(
            stationary=True, 
            A=0.5*jnp.eye(D),
            action_conditioned=False
        )
        MODEL = rpm.RPSSM(prior=PRIOR, recognition=(REC,))
        MODEL_FE = rpm_fe.ConstrainedIVFreeEnergy(model=MODEL)

    elif kernel == "svae":
        CFG.stabilise_A = "clip"
        CFG.generation.lr = dec_lr

        DEC = rpm.GaussianRecognition(
            network=networks.MLP([256, 256, 256]),
            dist_map=distmaps.MVNDiagVector(obs_dim),
            constant_cov=True,
        )
        PRIOR = distributions.LGStationaryParam(
            stationary=True,
            A=0.5 * jnp.eye(D),
            action_conditioned=False
        )
        MODEL = svae.SVAE(
            prior=PRIOR,
            recognition=(REC,),
            generation=(DEC,),
        )
        MODEL_FE = svae_fe.FreeEnergy(model=MODEL)

    elif kernel == "ramp-svae":
        CFG.generation.lr = dec_lr
        
        RPM = rpm.GaussianRecognition(
            network=networks.TanhMLP([128, 128]),
            dist_map=distmaps.MVNCholeskySoftplus(D),
            constant_cov=True,
        )
        DEC = rpm.GaussianRecognition(
            network=networks.MLP([256, 256, 256]),
            dist_map=distmaps.MVNDiagVector(obs_dim),
            constant_cov=True,
        )
        MODEL = ramp_svae.RAMPSVAE(
            latent_dim=D,
            recognition=(REC,),
            generation=(DEC,),
            message_network=RPM,
            action_conditioned=False
        )
        MODEL_FE = ramp_svae_fe.FreeEnergy(model=MODEL)

    else:
        CFG.stabilise_A = "clip"
        CFG.generation.lr = dec_lr

        DEC = rpm.GaussianRecognition(
            network=networks.MLP([256, 256, 256]),
            dist_map=distmaps.MVNDiagVector(obs_dim),
            constant_cov=True,
        )
        PRIOR = distributions.LGStationaryParam(
            stationary=True,
            A=0.5 * jnp.eye(D),
            action_conditioned=False,
        )
        MODEL = ekf.EKF(
            prior=PRIOR,
            dyn=nn.Sequential([networks.MLP([128, 128]), nn.Dense(latent_dim)]),
            recognition=(REC,),
            generation=(DEC,)
        )
        MODEL_FE = ekf_fe.FreeEnergy(model=MODEL)

    return CFG, MODEL_FE

