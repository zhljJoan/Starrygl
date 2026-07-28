from __future__ import annotations

import os
from pathlib import Path


LEGACY_API_TEST_FILES = {
    "test_starrygl_compile_plan.py",
    "test_starrygl_public_api.py",
}


def pytest_ignore_collect(collection_path: Path, config) -> bool:  # type: ignore[no-untyped-def]
    path = Path(str(collection_path))
    if path.name not in LEGACY_API_TEST_FILES:
        return False
    return os.environ.get("STARRYGL_RUN_LEGACY_API_TESTS") != "1"
