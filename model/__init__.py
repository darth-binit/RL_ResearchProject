
__all__ = [
    "train_pdppo_multi_AR",
    "MultiDistrictDisasterEnv",
    "ARMaskedPPO_KRows_LSTM",
    "build_masks_from_env",
    "_qtybin_to_units",
]

def __getattr__(name):
    if name == "train_pdppo_multi_AR":
        from .train import train_pdppo_multi_AR
        return train_pdppo_multi_AR
    if name == "MultiDistrictDisasterEnv":
        from .env import MultiDistrictDisasterEnv
        return MultiDistrictDisasterEnv
    if name == "ARMaskedPPO_KRows_LSTM":
        from .agent import ARMaskedPPO_KRows_LSTM
        return ARMaskedPPO_KRows_LSTM
    if name == "build_masks_from_env":
        from .masks import build_masks_from_env
        return build_masks_from_env
    if name == "_qtybin_to_units":
        from .masks import _qtybin_to_units
        return _qtybin_to_units
    raise AttributeError(name)