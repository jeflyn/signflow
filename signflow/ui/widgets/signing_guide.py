"""Interactive ASL A-Z Signing Guide modal dialog."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from signflow.config import ASL_LETTERS, ASL_SIGN_HINTS
from signflow.ui.theme import PALETTE


class SigningGuideDialog(QDialog):
    """Modal reference card listing ASL A-Z hand-shape instructions."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("SignFlow — ASL Alphabet Signing Guide")
        self.resize(740, 560)
        self.setStyleSheet(
            f"QDialog {{ background-color: {PALETTE['bg_canvas']}; }}"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title = QLabel("ASL Alphabet Signing Guide")
        title.setStyleSheet(f"font-size: 18px; font-weight: 700; color: {PALETTE['text_primary']};")
        sub = QLabel(
            "Hold each hand shape steady in front of a clean background. Note: J and Z involve motion in standard ASL."
        )
        sub.setStyleSheet(f"font-size: 12px; color: {PALETTE['text_secondary']};")
        title_col.addWidget(title)
        title_col.addWidget(sub)
        header.addLayout(title_col)
        header.addStretch()
        root.addLayout(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        grid = QGridLayout(container)
        grid.setSpacing(10)
        grid.setContentsMargins(0, 0, 6, 0)

        for idx, letter in enumerate(ASL_LETTERS):
            card = QFrame()
            card.setObjectName("Card")
            card_lay = QHBoxLayout(card)
            card_lay.setContentsMargins(12, 10, 12, 10)
            card_lay.setSpacing(12)

            badge = QLabel(letter)
            badge.setFixedSize(40, 40)
            badge.setAlignment(Qt.AlignCenter)
            badge.setStyleSheet(
                f"background-color: {PALETTE['bg_nav_active']}; color: {PALETTE['primary']}; "
                "border-radius: 10px; font-size: 18px; font-weight: 800;"
            )

            hint = QLabel(ASL_SIGN_HINTS.get(letter, ""))
            hint.setWordWrap(True)
            hint.setStyleSheet(f"font-size: 12px; color: {PALETTE['text_secondary']};")

            card_lay.addWidget(badge)
            card_lay.addWidget(hint, 1)
            grid.addWidget(card, idx // 2, idx % 2)

        scroll.setWidget(container)
        root.addWidget(scroll, 1)

        footer = QHBoxLayout()
        footer.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setObjectName("PrimaryButton")
        close_btn.setCursor(Qt.PointingHandCursor)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)
