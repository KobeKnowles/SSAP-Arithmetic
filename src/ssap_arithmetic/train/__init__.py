"""Added stages, checkpoints and restores, the curriculum controller (`curriculum.py`, of which
D0, the main curriculum, and D1, the staged curriculum, are configurations), the cost ledger
and the loss log.
"""

__all__ = ["register_components"]


def register_components() -> None:
    """Register this area's stages in SSAPling's stage registry: `track_best` and
    `restore_best`, `learn_from_teacher` and `monitoring_loss`, `learn_from_windows`,
    `store_parameters`, and `diagnose`. Safe to call more than once."""
    from ssapling.train import stages

    from .best import RestoreBest, TrackBest
    from .guards import Diagnose
    from .stages import LearnFromTeacher, MonitoringLoss
    from .stored import StoreParameters
    from .windows import LearnFromWindows

    stages.register("track_best", TrackBest)
    stages.register("restore_best", RestoreBest)
    stages.register("learn_from_teacher", LearnFromTeacher)
    stages.register("monitoring_loss", MonitoringLoss)
    stages.register("learn_from_windows", LearnFromWindows)
    stages.register("store_parameters", StoreParameters)
    stages.register("diagnose", Diagnose)
