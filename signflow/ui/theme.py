"""SignFlow visual theme, color tokens, crisp SVG icon factory, and QSS stylesheet."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

# Color tokens matching the SignFlow UI screenshot
PALETTE = {
    "bg_canvas": "#F7F9F8",
    "bg_surface": "#FFFFFF",
    "bg_subtle": "#F3F4F6",
    "bg_nav_active": "#E8F5F0",
    "bg_promo": "#EFF8F4",
    "bg_info": "#EFF7F4",
    "bg_tip": "#FEF9EC",
    "bg_tip_icon": "#FDE68A",
    "bg_viewport": "#141D1A",
    "border": "#E5E7EB",
    "border_subtle": "#EDF0EE",
    "border_promo": "#D1EAE0",
    "border_tip": "#FDE68A",
    "primary": "#0D7A5F",
    "primary_hover": "#0A644E",
    "primary_pressed": "#085240",
    "primary_light": "#10B981",
    "text_primary": "#111827",
    "text_secondary": "#6B7280",
    "text_muted": "#9CA3AF",
    "text_tip": "#78350F",
    "danger": "#DC2626",
}

SVG_ICONS: dict[str, str] = {
    "hand_logo": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2"
             stroke-linecap="round" stroke-linejoin="round">
          <path d="M18 11V6a2 2 0 0 0-4 0v5"/>
          <path d="M14 10V4a2 2 0 0 0-4 0v6"/>
          <path d="M10 10.5V6a2 2 0 0 0-4 0v8"/>
          <path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/>
        </svg>
    """,
    "camera": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round">
          <path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/>
          <circle cx="12" cy="13" r="3"/>
        </svg>
    """,
    "history": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>
          <path d="M3 3v5h5"/>
          <path d="M12 7v5l4 2"/>
        </svg>
    """,
    "chart": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 3v18h18"/>
          <path d="M18 17V9"/>
          <path d="M13 17V5"/>
          <path d="M8 17v-3"/>
        </svg>
    """,
    "settings": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="3"/>
          <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>
        </svg>
    """,
    "play": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2"
             stroke-linecap="round" stroke-linejoin="round">
          <polygon points="6 3 20 12 6 21 6 3"/>
        </svg>
    """,
    "stop": """
        <svg viewBox="0 0 24 24" fill="{color}" stroke="{color}" stroke-width="2">
          <rect x="6" y="6" width="12" height="12" rx="2"/>
        </svg>
    """,
    "clock": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"/>
          <polyline points="12 6 12 12 16 14"/>
        </svg>
    """,
    "info": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2"
             stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"/>
          <path d="M12 16v-4"/>
          <path d="M12 8h.01"/>
        </svg>
    """,
    "check": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.2"
             stroke-linecap="round" stroke-linejoin="round">
          <polyline points="20 6 9 17 4 12"/>
        </svg>
    """,
    "trash": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round">
          <polyline points="3 6 5 6 21 6"/>
          <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
        </svg>
    """,
    "copy": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round">
          <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
        </svg>
    """,
    "volume": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round">
          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>
          <path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>
          <path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>
        </svg>
    """,
    "sparkles": """
        <svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"
             stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="6" r="2"/>
          <circle cx="7" cy="17" r="2"/>
          <circle cx="17" cy="17" r="2"/>
          <path d="M10.8 7.7 8.2 15.2"/>
          <path d="M13.2 7.7 15.8 15.2"/>
          <path d="M9 17h6"/>
        </svg>
    """,
}


def svg_pixmap(name: str, color: str = "#111827", size: int = 18) -> QPixmap:
    """Render an embedded SVG icon cleanly at the requested pixel size."""
    template = SVG_ICONS.get(name, SVG_ICONS["info"])
    svg_bytes = QByteArray(template.format(color=color).encode("utf-8"))
    renderer = QSvgRenderer(svg_bytes)
    pm = QPixmap(QSize(size, size))
    pm.fill(Qt.transparent)
    painter = QPainter(pm)
    renderer.render(painter)
    painter.end()
    return pm


def svg_icon(name: str, color: str = "#111827", size: int = 18) -> QIcon:
    return QIcon(svg_pixmap(name, color=color, size=size))


def build_stylesheet() -> str:
    return f"""
    QMainWindow, QWidget#RootWindow {{
        background-color: {PALETTE['bg_canvas']};
        color: {PALETTE['text_primary']};
        font-family: "Segoe UI", "Inter", Arial, sans-serif;
    }}

    QFrame#Sidebar {{
        background-color: {PALETTE['bg_surface']};
        border-right: 1px solid {PALETTE['border']};
    }}

    QFrame#TopHeader {{
        background-color: {PALETTE['bg_surface']};
        border-bottom: 1px solid {PALETTE['border']};
    }}

    QFrame#Card {{
        background-color: {PALETTE['bg_surface']};
        border: 1px solid {PALETTE['border']};
        border-radius: 14px;
    }}

    QFrame#PromoCard {{
        background-color: {PALETTE['bg_promo']};
        border: 1px solid {PALETTE['border_promo']};
        border-radius: 12px;
    }}

    QFrame#TipCard {{
        background-color: {PALETTE['bg_tip']};
        border: 1px solid {PALETTE['border_tip']};
        border-radius: 14px;
    }}

    QFrame#InfoBanner {{
        background-color: {PALETTE['bg_info']};
        border: 1px solid {PALETTE['border_promo']};
        border-radius: 10px;
    }}

    QFrame#TranscriptBox {{
        background-color: {PALETTE['bg_subtle']};
        border: 1px solid {PALETTE['border_subtle']};
        border-radius: 10px;
    }}

    QFrame#PillBadge {{
        background-color: {PALETTE['bg_surface']};
        border: 1px solid {PALETTE['border']};
        border-radius: 15px;
    }}

    QFrame#EngineSelectorCard {{
        background-color: {PALETTE['bg_surface']};
        border: 1px solid {PALETTE['border']};
        border-radius: 10px;
    }}

    QPushButton#NavItem {{
        text-align: left;
        padding: 10px 14px;
        border-radius: 10px;
        border: none;
        background-color: transparent;
        color: #4B5563;
        font-size: 13px;
        font-weight: 500;
    }}
    QPushButton#NavItem:hover {{
        background-color: #F3F4F6;
        color: {PALETTE['text_primary']};
    }}
    QPushButton#NavItem[active="true"] {{
        background-color: {PALETTE['bg_nav_active']};
        color: {PALETTE['primary']};
        font-weight: 600;
    }}

    QPushButton#PrimaryButton {{
        background-color: {PALETTE['primary']};
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        padding: 10px 18px;
        font-size: 13px;
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:hover {{
        background-color: {PALETTE['primary_hover']};
    }}
    QPushButton#PrimaryButton:pressed {{
        background-color: {PALETTE['primary_pressed']};
    }}
    QPushButton#PrimaryButton:disabled {{
        background-color: #F3F4F6;
        color: #9CA3AF;
        border: 1px solid {PALETTE['border']};
    }}

    QPushButton#SecondaryButton {{
        background-color: {PALETTE['bg_surface']};
        color: {PALETTE['text_primary']};
        border: 1px solid {PALETTE['border']};
        border-radius: 9px;
        padding: 8px 14px;
        font-size: 12.5px;
        font-weight: 500;
    }}
    QPushButton#SecondaryButton:hover {{
        background-color: #F9FAFB;
        border-color: #D1D5DB;
    }}
    QPushButton#SecondaryButton:disabled {{
        color: #9CA3AF;
        background-color: #F9FAFB;
    }}

    QPushButton#IconButton {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 5px;
    }}
    QPushButton#IconButton:hover {{
        background-color: #F3F4F6;
    }}

    QPushButton#LinkButton {{
        background-color: transparent;
        border: none;
        color: {PALETTE['primary']};
        font-size: 12px;
        font-weight: 600;
        text-align: left;
        padding: 0px;
    }}
    QPushButton#LinkButton:hover {{
        color: {PALETTE['primary_hover']};
        text-decoration: underline;
    }}

    QProgressBar#ConfidenceBar {{
        background-color: #E5E7EB;
        border: none;
        border-radius: 3px;
        height: 6px;
        text-align: center;
    }}
    QProgressBar#ConfidenceBar::chunk {{
        background-color: {PALETTE['primary']};
        border-radius: 3px;
    }}

    QComboBox#EngineCombo {{
        border: none;
        background-color: transparent;
        color: {PALETTE['text_primary']};
        font-size: 12.5px;
        font-weight: 600;
        padding: 0px 4px 0px 0px;
    }}
    QComboBox#EngineCombo::drop-down {{
        border: none;
        width: 18px;
    }}
    QComboBox QAbstractItemView {{
        background-color: #FFFFFF;
        border: 1px solid {PALETTE['border']};
        border-radius: 8px;
        selection-background-color: {PALETTE['bg_nav_active']};
        selection-color: {PALETTE['primary']};
        padding: 4px;
    }}

    QScrollArea {{
        border: none;
        background: transparent;
    }}
    """
