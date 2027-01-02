"""GeneralDIA public API."""

from .analytic import TwoStateAvoidedCrossing
from .beh2_coordinates import beh2_geometry, beh2_jacobian
from .beh2_dynamics import SinePlane
from .beh2_volume import SineVolume
from .boundary_stencil import boundary_loss_stencil
from .certification import NumeratorCertification, certify_coupling_numerators
from .coupled_plane import CoupledPlane
from .coupled_volume import CoupledVolume
from .dataset import (
    MolecularDataset,
    MolecularPath,
    MolecularPathDataset,
    MolecularSample,
    PathTrackingSettings,
    TrackedMolecularPath,
    assert_disjoint_paths,
)
from .frame_acquisition import FrameDesign, FrameStep, acquire_frame_landmarks
from .frame_transport import FrameTransport, fit_frame_transport
from .h3plus_adaptive import AcquisitionStep, AdaptiveDesign, acquire_landmarks
from .h3plus_manifold import ManifoldFit, anchor_operators, fit_manifold
from .h3plus_mixing import (
    H3PlusMixedModel,
    H3PlusMixingFit,
    dipole_weighted_overlap,
    fit_h3plus_mixing,
)
from .h3plus_model import H3PlusEquivariantHamiltonian, H3PlusFit, fit_h3plus_spectra, h3plus_bonds
from .h3plus_optics import H3PlusOpticalFit, H3PlusOpticalModel, fit_h3plus_optics
from .h3plus_sparse import SparseFit, distortion_ratio, fit_sparse_transport, select_landmarks
from .h3plus_transport import TransportFit, fit_transport
from .loop_convergence import AbelianLoopConvergence, certify_abelian_loop_convergence
from .losses import LossWeights, observable_loss
from .molecular import GaussianRBF, SimpleMolecularHamiltonian
from .nuclear_current import cut_flux, probability_current
from .observables import (
    adiabatic_energies,
    coupling_validity_mask,
    derivative_couplings_from_numerators,
    derivative_matrix_elements,
    energy_gradients,
    hamiltonian_jacobian,
)
from .operators import MolecularOperators, SharedMolecularOperators
from .path_losses import PathLossBreakdown, PathPrediction, path_observable_loss, predict_path
from .path_training import evaluate_path_model, train_path_model
from .polynomial_transport import chebyshev_features
from .reporting import state_tracking_report_data, write_state_tracking_report
from .spline_transport import spline_features
from .state_tracking import (
    AmbiguousStateTrackingError,
    StateTrackingResult,
    StateTrackingStep,
    SubspaceMatch,
    adjacent_state_overlaps,
    align_state_frames,
    track_states,
    transform_state_matrices,
)
from .topology import LoopHolonomy, closed_loop_overlaps, wilson_loop
from .training import (
    TrainingConfig,
    evaluate_model,
    load_checkpoint,
    save_checkpoint,
    train_model,
)
from .transport_features import diatomic_features, triangle_features
from .transport_selection import DegreeTrial, TransportSelection, select_frame_complexity
from .transport_stencil import LossStencil, training_loss_stencil
from .truncation import TruncationCertification, certify_state_truncation

__all__ = [
    "AbelianLoopConvergence",
    "AcquisitionStep",
    "AdaptiveDesign",
    "AmbiguousStateTrackingError",
    "CoupledPlane",
    "CoupledVolume",
    "DegreeTrial",
    "FrameDesign",
    "FrameStep",
    "FrameTransport",
    "GaussianRBF",
    "H3PlusEquivariantHamiltonian",
    "H3PlusFit",
    "H3PlusMixedModel",
    "H3PlusMixingFit",
    "H3PlusOpticalFit",
    "H3PlusOpticalModel",
    "LoopHolonomy",
    "LossStencil",
    "LossWeights",
    "ManifoldFit",
    "MolecularDataset",
    "MolecularOperators",
    "MolecularPath",
    "MolecularPathDataset",
    "MolecularSample",
    "NumeratorCertification",
    "PathLossBreakdown",
    "PathPrediction",
    "PathTrackingSettings",
    "SharedMolecularOperators",
    "SimpleMolecularHamiltonian",
    "SinePlane",
    "SineVolume",
    "SparseFit",
    "StateTrackingResult",
    "StateTrackingStep",
    "SubspaceMatch",
    "TrackedMolecularPath",
    "TrainingConfig",
    "TransportFit",
    "TransportSelection",
    "TruncationCertification",
    "TwoStateAvoidedCrossing",
    "acquire_frame_landmarks",
    "acquire_landmarks",
    "adiabatic_energies",
    "adjacent_state_overlaps",
    "align_state_frames",
    "anchor_operators",
    "assert_disjoint_paths",
    "beh2_geometry",
    "beh2_jacobian",
    "boundary_loss_stencil",
    "certify_abelian_loop_convergence",
    "certify_coupling_numerators",
    "certify_state_truncation",
    "chebyshev_features",
    "closed_loop_overlaps",
    "coupling_validity_mask",
    "cut_flux",
    "derivative_couplings_from_numerators",
    "derivative_matrix_elements",
    "diatomic_features",
    "dipole_weighted_overlap",
    "distortion_ratio",
    "energy_gradients",
    "evaluate_model",
    "evaluate_path_model",
    "fit_frame_transport",
    "fit_h3plus_mixing",
    "fit_h3plus_optics",
    "fit_h3plus_spectra",
    "fit_manifold",
    "fit_sparse_transport",
    "fit_transport",
    "h3plus_bonds",
    "hamiltonian_jacobian",
    "load_checkpoint",
    "observable_loss",
    "path_observable_loss",
    "predict_path",
    "probability_current",
    "save_checkpoint",
    "select_frame_complexity",
    "select_landmarks",
    "spline_features",
    "state_tracking_report_data",
    "track_states",
    "train_model",
    "train_path_model",
    "training_loss_stencil",
    "transform_state_matrices",
    "triangle_features",
    "wilson_loop",
    "write_state_tracking_report",
]

__version__ = "3.4.0.dev25"
