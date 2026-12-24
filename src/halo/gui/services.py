"""The old address of `halo.workflows`. Sessions saved by earlier versions name their classes under it."""
import sys

from .. import workflows

sys.modules[__name__] = workflows
