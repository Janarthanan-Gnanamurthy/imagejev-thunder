# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Failures of the lightning release gate. Training must stop, not skip them."""


class QualityError(RuntimeError):
    """The corpus or the sealed rules cannot support a release."""
