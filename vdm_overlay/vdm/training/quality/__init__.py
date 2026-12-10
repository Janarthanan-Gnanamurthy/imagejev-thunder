# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Lightning training release process for Visual Jev.

The paper's answer-supervised objective and LM-head readout stay as they are.
This package is the release process around that objective: sealed ship rules,
licence and label audits, dedup against evaluation data, a curriculum with
replay, and a calibrator that cannot change the chosen answer.
"""
