"""Application entry point for SignFlow."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from signflow.ui.main_window import SignFlowWindow


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("SignFlow")
    app.setOrganizationName("SignFlow")

    window = SignFlowWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
