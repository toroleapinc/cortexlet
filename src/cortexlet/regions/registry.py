"""Map brain region labels to their corresponding module classes."""

from __future__ import annotations

import warnings

from cortexlet.connectome.parcellations import classify_region
from cortexlet.regions.base import BrainRegionModule
from cortexlet.regions.cortical import CorticalModule
from cortexlet.regions.hippocampus import HippocampalModule
from cortexlet.regions.thalamus import ThalamicModule

_TYPE_TO_CLASS: dict[str, type[BrainRegionModule]] = {
    "cortical": CorticalModule,
    "thalamus": ThalamicModule,
    "hippocampus": HippocampalModule,
}


def get_module_for_region(
    label: str,
    state_dim: int = 64,
    input_dim: int = 64,
    **kwargs,
) -> BrainRegionModule:
    """Instantiate the appropriate module for a given brain region label."""
    region_type = classify_region(label)
    cls = _TYPE_TO_CLASS.get(region_type)
    if cls is None:
        if region_type != "cortical":
            warnings.warn(
                f"Region '{label}' classified as '{region_type}' but no specialized "
                f"module exists. Falling back to CorticalModule.",
                UserWarning,
                stacklevel=2,
            )
        cls = CorticalModule
    return cls(region_name=label, state_dim=state_dim, input_dim=input_dim, **kwargs)
