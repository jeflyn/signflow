"""Collapsible illustrated ASL guide for the Live translator."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from signflow.config import ASL_LETTERS, ASL_SIGN_HINTS
from signflow.ui.theme import PALETTE


ASL_IMAGE_DIR = Path(__file__).resolve().parents[2] / "assets" / "asl"


class SignIllustration(QStackedWidget):
    """Render an offline vector illustration, with a fallback for missing assets."""

    def __init__(self):
        super().__init__()
        self.setStyleSheet("QStackedWidget { background: white; border-radius: 8px; }")
        self.setContentsMargins(10, 10, 10, 10)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.image = QSvgWidget()
        self.image.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.addWidget(self.image)
        self.unavailable = QLabel("Image unavailable")
        self.unavailable.setAlignment(Qt.AlignCenter)
        self.unavailable.setStyleSheet("color: #4B5563; background: transparent;")
        self.addWidget(self.unavailable)

    def show_letter(self, letter):
        path = ASL_IMAGE_DIR / f"{letter}.svg"
        self.image.setAccessibleName(f"ASL letter {letter}")
        self.image.setAccessibleDescription(ASL_SIGN_HINTS.get(letter, ""))
        renderer = self.image.renderer()
        if path.is_file() and renderer.load(str(path)):
            renderer.setAspectRatioMode(Qt.KeepAspectRatio)
            self.setCurrentWidget(self.image)
            self.image.update()
        else:
            self.setCurrentWidget(self.unavailable)


class SigningGuidePanel(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setObjectName("SigningGuidePanel")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

        self.selected_letter = ASL_LETTERS[0]
        self._large_dialog = None

        self.setStyleSheet(f"""
            QFrame#SigningGuidePanel {{
                background: {PALETTE['bg_surface']};
                border: 1px solid {PALETTE['border']};
                border-radius: 12px;
            }}

            QToolButton#GuideToggle {{
                background: transparent;
                border: none;
                color: {PALETTE['text_primary']};
                font-size: 13px;
                font-weight: 600;
                padding: 5px 0;
            }}

            QPushButton#GuideLetter {{
                background: {PALETTE['bg_subtle']};
                color: {PALETTE['text_primary']};
                border: 1px solid transparent;
                border-radius: 6px;
                font-size: 12px;
                font-weight: 600;
            }}

            QPushButton#GuideLetter:hover {{
                border-color: {PALETTE['primary']};
            }}

            QPushButton#GuideLetter:checked {{
                background: {PALETTE['primary']};
                color: white;
            }}

            QPushButton#GuideLetter:focus {{
                border: 2px solid #111827;
            }}
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 12)
        root.setSpacing(10)

        # Collapsible header.
        self.toggle_btn = QToolButton()
        self.toggle_btn.setObjectName("GuideToggle")
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_btn.setAccessibleName(
            "Expand or collapse the signing guide"
        )
        root.addWidget(self.toggle_btn)

        self.content = QWidget()
        body = QVBoxLayout(self.content)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)
        root.addWidget(self.content)

        intro = QLabel("Choose a letter to keep beside your camera.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #6B7280; font-size: 11px;")
        body.addWidget(intro)

        # A-Z selection.
        self.letter_group = QButtonGroup(self)
        self.letter_group.setExclusive(True)
        self.letter_buttons = {}

        grid = QGridLayout()
        grid.setSpacing(5)

        for index, letter in enumerate(ASL_LETTERS):
            button = QPushButton(letter)
            button.setObjectName("GuideLetter")
            button.setCheckable(True)
            button.setMinimumSize(28, 29)
            button.setCursor(Qt.PointingHandCursor)
            button.setAccessibleName(
                f"Show signing instructions for {letter}"
            )

            button.clicked.connect(
                lambda checked=False, value=letter:
                self.select_letter(value)
            )

            self.letter_group.addButton(button)
            self.letter_buttons[letter] = button
            grid.addWidget(button, index // 7, index % 7)

        body.addLayout(grid)

        # Selected letter, handshape and written instructions.
        self.reference = reference = QFrame()
        reference.setObjectName("SignReference")
        reference.setStyleSheet(
            "QFrame#SignReference { background: #EFF8F4; border-radius: 9px; }"
        )

        reference_layout = QVBoxLayout(reference)
        reference_layout.setContentsMargins(12, 10, 12, 10)

        header = QHBoxLayout()

        self.letter_label = QLabel()
        self.letter_label.setStyleSheet(
            f"font-size: 30px; font-weight: 800;"
            f"color: {PALETTE['primary']};"
        )

        enlarge_btn = QPushButton("Enlarge")
        enlarge_btn.setObjectName("SecondaryButton")
        enlarge_btn.setCursor(Qt.PointingHandCursor)
        enlarge_btn.clicked.connect(self.open_large_reference)

        header.addWidget(self.letter_label)
        header.addStretch()
        header.addWidget(enlarge_btn)
        reference_layout.addLayout(header)

        self.illustration = SignIllustration()
        self.illustration.setFixedHeight(152)
        reference_layout.addWidget(self.illustration)

        self.description_label = QLabel()
        self.description_label.setWordWrap(True)
        self.description_label.setTextFormat(Qt.PlainText)
        self.description_label.setTextInteractionFlags(
            Qt.TextSelectableByMouse
        )
        self.description_label.setStyleSheet(
            "color: #111827; font-size: 12px;"
        )
        reference_layout.addWidget(self.description_label)

        self.motion_label = QLabel(
            "This letter involves movement in standard ASL. "
            "Displaying this guide does not add movement "
            "recognition to the model."
        )
        self.motion_label.setWordWrap(True)
        self.motion_label.setStyleSheet(
            "color: #92400E; font-size: 11px;"
        )
        reference_layout.addWidget(self.motion_label)

        body.addWidget(reference)

        self.toggle_btn.toggled.connect(self.set_expanded)
        self.select_letter(self.selected_letter)
        self.set_expanded(False)

    def set_expanded(self, expanded):
        self.toggle_btn.blockSignals(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.blockSignals(False)

        self.toggle_btn.setArrowType(
            Qt.DownArrow if expanded else Qt.RightArrow
        )
        self.content.setVisible(expanded)

    def select_letter(self, letter):
        if letter not in self.letter_buttons:
            return

        self.selected_letter = letter
        self.letter_buttons[letter].setChecked(True)

        self.toggle_btn.setText(f"Signing Guide - {letter}")
        self.letter_label.setText(letter)
        self.illustration.show_letter(letter)
        self.description_label.setText(
            ASL_SIGN_HINTS.get(letter, "Instructions unavailable.")
        )
        self.motion_label.setVisible(letter in ("J", "Z"))

        self._refresh_large_reference()

    def open_large_reference(self):
        if self._large_dialog is None:
            self._large_dialog = QDialog(self.window())
            self._large_dialog.setModal(False)
            self._large_dialog.setWindowModality(Qt.NonModal)
            self._large_dialog.resize(480, 580)
            self._large_dialog.setMinimumSize(340, 520)
            self._large_dialog.setStyleSheet("QDialog { background: #F4FAF7; }")

            layout = QVBoxLayout(self._large_dialog)
            layout.setContentsMargins(24, 20, 24, 20)
            layout.setSpacing(16)

            self._large_letter = QLabel()
            self._large_letter.setAlignment(Qt.AlignCenter)
            self._large_letter.setStyleSheet(
                f"font-size: 48px; font-weight: 800;"
                f"color: {PALETTE['primary']};"
            )

            self._large_illustration = SignIllustration()
            self._large_illustration.setMinimumHeight(200)

            self._large_description = QLabel()
            self._large_description.setWordWrap(True)
            self._large_description.setTextFormat(Qt.PlainText)
            self._large_description.setTextInteractionFlags(
                Qt.TextSelectableByMouse
            )
            self._large_description.setStyleSheet(
                "font-size: 20px; color: #111827;"
            )

            self._large_motion = QLabel()
            self._large_motion.setWordWrap(True)
            self._large_motion.setStyleSheet(
                "font-size: 12px; color: #92400E;"
            )

            close_btn = QPushButton("Close")
            close_btn.setObjectName("SecondaryButton")
            close_btn.clicked.connect(self._large_dialog.close)

            layout.addWidget(self._large_letter)
            layout.addWidget(self._large_illustration, 1)
            layout.addWidget(self._large_description)
            layout.addWidget(self._large_motion)
            layout.addWidget(close_btn, 0, Qt.AlignRight)

        self._refresh_large_reference()

        # Nonmodal: the Live tab remains usable.
        self._large_dialog.show()
        self._large_dialog.raise_()
        self._large_dialog.activateWindow()

    def _refresh_large_reference(self):
        if self._large_dialog is None:
            return

        self._large_dialog.setWindowTitle(
            f"SignFlow - ASL letter {self.selected_letter}"
        )
        self._large_letter.setText(self.selected_letter)
        self._large_illustration.show_letter(self.selected_letter)
        self._large_description.setText(
            self.description_label.text()
        )
        self._large_motion.setText(self.motion_label.text())
        self._large_motion.setVisible(
            self.selected_letter in ("J", "Z")
        )
        layout = self._large_dialog.layout()
        # Reserve enough room for wrapped instructions, including the J/Z note.
        self._large_dialog.setMinimumHeight(max(520, layout.minimumHeightForWidth(340)))
