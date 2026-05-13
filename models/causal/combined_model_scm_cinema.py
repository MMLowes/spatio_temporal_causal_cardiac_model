from typing import Optional

from models.causal.combined_model_scm import CombinedModelSCM
from models.siren_decoder_arch import SirenFiLMDecoder


class CombinedModelSCMCinema(CombinedModelSCM):
    """CombinedModelSCM with a Cinema-style SIREN + FiLM decoder.

    Replaces the ReLU SdfDecoder with a SirenFiLMDecoder where the latent
    code modulates each selected hidden layer via learned scale (α) and
    shift (β) parameters, giving the latent direct influence at every depth.

    All SCM logic, optimizer, training/validation steps, and counterfactual
    generation are inherited unchanged from CombinedModelSCM.

    Hyperparameters are read from specs["cinema_specs"]:
        omega_0         (default 30.0)  — sinusoidal frequency
        modulate_layers (default [1,3,5,7]) — which hidden layers receive FiLM
    """

    def __init__(self, specs: dict, test: bool = False, n_subjects: Optional[int] = None):
        super().__init__(specs, test=test, n_subjects=n_subjects)

        ls  = specs["latent_specs"]
        lms = specs["latent_model_specs"]
        cs  = specs.get("cinema_specs", {})

        self.sdf_model = SirenFiLMDecoder(
            latent_size     = ls["latent_size"],
            dims            = lms["dims"],
            omega_0         = cs.get("omega_0", 30.0),
            modulate_layers = tuple(cs.get("modulate_layers", [1, 3, 5, 7])),
            dropout         = lms["dropout"],
            dropout_prob    = lms["dropout_prob"],
            time_encoding   = specs["data_specs"].get("time_encoding", False),
        )

        # Re-apply freeze contract: parent froze its SdfDecoder, not this one.
        if self.test:
            self.sdf_model.requires_grad_(False)
