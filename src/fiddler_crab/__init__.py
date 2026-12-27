#!/usr/bin/env python3

"""
Fiddler crab pose tracking pipeline.

Stages: SLEAP predictions, tracklets (male body-first, female pilot),
score-based gap bridging, vision-model checks, and analysis. See
``docs/ARCHITECTURE.md`` for the data contract between stages.

Sam Dawley
12/2026
"""

__version__ = "0.2.0.dev0"
