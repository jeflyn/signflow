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
    signing_guide_requested = Signal()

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

        # "Practice makes progress" promo card
        promo = QFrame()
        promo.setObjectName("PromoCard")
        promo_lay = QVBoxLayout(promo)
        promo_lay.setContentsMargins(14, 14, 14, 14)
        promo_lay.setSpacing(8)

        promo_icon_box = QLabel()
        promo_icon_box.setFixedSize(28, 28)
        promo_icon_box.setAlignment(Qt.AlignCenter)
        promo_icon_box.setStyleSheet(
            f"background-color: #FFFFFF; border: 1px solid {PALETTE['border_promo']}; border-radius: 7px;"
        )
        promo_icon_box.setPixmap(svg_pixmap("sparkles", color=PALETTE["primary"], size=15))

        promo_title = QLabel("Practice makes progress")
        promo_title.setStyleSheet(
            f"font-size: 12.5px; font-weight: 700; color: {PALETTE['text_primary']};"
        )

        promo_desc = QLabel(
            "Keep your hand centered and well-lit for the clearest results."
        )
        promo_desc.setWordWrap(True)
        promo_desc.setStyleSheet(
            f"font-size: 11.5px; color: {PALETTE['text_secondary']}; line-height: 1.35;"
        )

        guide_btn = QPushButton("View signing guide")
        guide_btn.setObjectName("LinkButton")
        guide_btn.setCursor(Qt.PointingHandCursor)
        guide_btn.clicked.connect(self.signing_guide_requested.emit)

        promo_lay.addWidget(promo_icon_box)
        promo_lay.addWidget(promo_title)
        promo_lay.addWidget(promo_desc)
        promo_lay.addSpacing(2)
        promo_lay.addWidget(guide_btn)
        root.addWidget(promo)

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
