"""Client integration spec for physical OpenArm 2.0 hardware episodes."""

from evoab.embody.openarm import HARDWARE


def get_integration_spec():
    from evoab.embody.runtime.registration import build_hardware_integration_spec

    return build_hardware_integration_spec(HARDWARE)
