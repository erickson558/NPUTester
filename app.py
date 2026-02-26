from __future__ import annotations

from pathlib import Path

from backend.logging_utils import create_app_logger
from frontend.main_window import NPUTesterApp


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    logger = create_app_logger(base_dir / "npu_tester.log")
    app = NPUTesterApp(logger=logger, base_dir=base_dir)
    app.mainloop()


if __name__ == "__main__":
    main()

