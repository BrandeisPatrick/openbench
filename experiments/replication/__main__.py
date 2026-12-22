"""One entry point for acquisition, local validation and offline replication."""

import sys

from . import analysis, run

if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        sys.argv = sys.argv[:1]
        analysis.main()
    else:
        run.main()
