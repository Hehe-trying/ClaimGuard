import importlib
import pkgutil

import pytest

import claimguard

MODULES = sorted(
    info.name for info in pkgutil.walk_packages(claimguard.__path__, prefix="claimguard.")
)


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_found_the_modules() -> None:
    assert "claimguard.config" in MODULES
