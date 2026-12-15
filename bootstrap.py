"""Load this checkout as a package regardless of its directory's spelling."""
import importlib.util
import sys
from pathlib import Path


def bootstrap():
    if 'nizhal' not in sys.modules:
        root = Path(__file__).resolve().parent
        spec = importlib.util.spec_from_file_location(
            'nizhal', root / '__init__.py', submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules['nizhal'] = module
        spec.loader.exec_module(module)
