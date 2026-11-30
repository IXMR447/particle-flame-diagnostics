# -*- coding: utf-8 -*-
"""项目入口: python src/main.py [analyze|video|all]。"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tailflame.cli import main

if __name__ == "__main__":
    main()
