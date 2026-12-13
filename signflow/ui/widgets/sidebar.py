"""Left navigation sidebar matching the SignFlow screenshot layout."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from signflow.ui.theme import PALETTE, svg_icon, svg_pixmap


class Sidebar(QFrame):
    page_selected = Signal(str)

    NAV_ITEMS = [
        ("live", "Live translator", "camera"),
        ("history", "Session history", "history"),
        ("performance", "Performance", "chart"),
        ("settings", "Settings", "settings"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("Sidebar")
        self.setFixedWidth(232)

        self._nav_buttons: dict[str, QPushButton] = {}
        self._active_key = "live"

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 18, 14, 14)
        root.setSpacing(6)

        # Brand header
        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(6, 0, 6, 14)
        brand_row.setSpacing(10)

        logo_badge = QLabel()
        logo_badge.setFixedSize(34, 34)
        logo_badge.setAlignment(Qt.AlignCenter)
        logo_badge.setStyleSheet(
            f"background-color: {PALETTE['primary']}; border-radius: 9px;"
        )
        logo_badge.setPixmap(svg_pixmap("hand_logo", color="#FFFFFF", size=19))

        brand_title = QLabel("SignFlow")
        brand_title.setStyleSheet(
            f"font-size: 16px; font-weight: 700; color: {PALETTE['text_primary']};"
        )
        brand_row.addWidget(logo_badge)
        brand_row.addWidget(brand_title)
        brand_row.addStretch()
        root.addLayout(brand_row)

        # Navigation buttons
        for key, label, icon_name in self.NAV_ITEMS:
            btn = QPushButton(f"  {label}")
            btn.setObjectName("NavItem")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedHeight(40)
            btn.setProperty("icon_name", icon_name)
            btn.clicked.connect(lambda _checked=False, k=key: self.set_active_page(k, emit=True))
            self._nav_buttons[key] = btn
            root.addWidget(btn)

        root.addStretch()

        # Signing tip pinned to the bottom of the sidebar.
        tip_card = QFrame()
        tip_card.setObjectName("TipCard")

        tip_layout = QVBoxLayout(tip_card)
        tip_layout.setContentsMargins(14, 14, 14, 14)
        tip_layout.setSpacing(10)

        tip_header = QHBoxLayout()
        tip_header.setSpacing(8)

        tip_icon = QLabel()
        tip_icon.setFixedSize(30, 30)
        tip_icon.setAlignment(Qt.AlignCenter)
        tip_icon.setStyleSheet(
            f"background-color: {PALETTE['bg_tip_icon']};"
            "border-radius: 8px;"
        )
        tip_icon.setPixmap(
            svg_pixmap("hand_logo", color="#B45309", size=17)
        )

        tip_title = QLabel("Signing tip")
        tip_title.setStyleSheet(
            f"color: {PALETTE['text_primary']};"
            "font-size: 12.5px;"
            "font-weight: 700;"
        )

        tip_header.addWidget(tip_icon)
        tip_header.addWidget(tip_title)
        tip_header.addStretch()

        tip_body = QLabel(
            "Hold each sign steady for a moment. "
            "Keep your hand centered and well-lit, "
            "and avoid busy backgrounds."
        )
        tip_body.setWordWrap(True)
        tip_body.setStyleSheet(
            f"color: {PALETTE['text_secondary']};"
            "font-size: 11.5px;"
        )

        tip_layout.addLayout(tip_header)
        tip_layout.addWidget(tip_body)

        root.addWidget(tip_card)

        self.set_active_page("live", emit=False)

    def set_active_page(self, key: str, emit: bool = False) -> None:
        self._active_key = key
        for k, btn in self._nav_buttons.items():
            is_active = k == key
            btn.setProperty("active", "true" if is_active else "false")
            icon_name = btn.property("icon_name")
            color = PALETTE["primary"] if is_active else "#6B7280"
            btn.setIcon(svg_icon(icon_name, color=color, size=17))
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if emit:
            self.page_selected.emit(key)
