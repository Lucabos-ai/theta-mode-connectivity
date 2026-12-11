"""Theta latent mode connectivity experiment package."""

from .data import (
    CIFAR10Tensors,
    EvalResult,
    bn_reset_fp32,
    detect_device,
    empty_device_cache,
    evaluate_model_fp32,
    load_cifar10_tensors,
)
from .diagnostics import (
    compute_chord_normalized_deviation,
    compute_disagreement_loyalty,
    compute_ensemble_ceiling,
    compute_layerwise_activation_variance_fp32,
    compute_tokenwise_norm_ratio,
    compute_vcr_summary,
    summarize_trajectory_metrics,
)
from .interpolation import interpolate_encoded_fp32, interpolate_weights_fp32, rowwise_slerp_fp32
from .models import download_zoo_state_dict, load_zoo_model, make_resnet18, make_subject_model, make_vit_small
from .rebasin import (
    compute_resnet18_activation_matching_fp32,
    permute_resnet18_state_dict,
    verify_functional_invariance_fp32,
)

__all__ = [
    "CIFAR10Tensors",
    "EvalResult",
    "bn_reset_fp32",
    "compute_chord_normalized_deviation",
    "compute_disagreement_loyalty",
    "compute_ensemble_ceiling",
    "compute_layerwise_activation_variance_fp32",
    "compute_resnet18_activation_matching_fp32",
    "compute_tokenwise_norm_ratio",
    "compute_vcr_summary",
    "detect_device",
    "download_zoo_state_dict",
    "empty_device_cache",
    "evaluate_model_fp32",
    "interpolate_encoded_fp32",
    "interpolate_weights_fp32",
    "load_cifar10_tensors",
    "load_zoo_model",
    "make_resnet18",
    "make_subject_model",
    "make_vit_small",
    "permute_resnet18_state_dict",
    "rowwise_slerp_fp32",
    "summarize_trajectory_metrics",
    "verify_functional_invariance_fp32",
]
