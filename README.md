# Fiddler crab SLEAP

Pose estimation, tracking and gap bridging of fiddler crabs in field video:
SLEAP predictions -> tracklets (male body-first, female pilot) -> learned
gap bridging -> vision-model check -> analysis. Everything runs through one
command, `crab`, from the package in `src/fiddler_crab/`.

```bash
uv sync                                              # .venv with the package and dev tools
.venv/bin/crab run configs/pipeline/demo300_male_v001.yaml   # male path on the committed demo
.venv/bin/crab -h                                    # every command
```

- **[Documentation index](docs/README.md)**; start with
  [Architecture](docs/ARCHITECTURE.md), [Contributing](docs/CONTRIBUTING.md) and
  [Data policy](docs/DATA.md).
- [Testing](docs/TESTING.md) and [continuous integration](docs/CI.md).
- [Project overview](docs/PROJECT.md)
- [2,000-frame v007 collaborator demo](demo/crab_cam2_2_middle_2000/README.md)
- [300-frame v007 collaborator demo](demo/crab_cam2_2_middle_300/README.md) (gap-bridging reference set)
- [Paused training, saved models, and how to resume](docs/RESUME_V007_TRAINING.md)
- [Original-model dataset notes](docs/datasets/legacy_native_tracklets_v001/README.md)

This file is a navigation pointer; substantive notes live under `docs/`.
