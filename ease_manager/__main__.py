"""python -m ease_manager <command>   (install / update / rollback / start / add-shortcuts / status)

The desktop launchers run this with PYTHONPATH=<root>\\manager; see ease_manager.cli.
"""

import sys

from .cli import main

sys.exit(main())
