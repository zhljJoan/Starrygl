from starrygl.interface.spec import *  # noqa: F401,F403
from starrygl.interface.spec import __all__


def __getattr__(name: str):
    if name in {"SharedHotNegativeSample", "MemShareNegativeSample"}:
        from starrygl.task import SharedHotNegativeSample

        return SharedHotNegativeSample
    raise AttributeError(name)
