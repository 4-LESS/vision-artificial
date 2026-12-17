"""Punto de entrada de la app de escritorio GPU para Windows."""

from pathlib import Path
import sys
from PySide6.QtWidgets import QApplication
from main_window import MainWindow


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    models_dir = repo_root / "dist" / "models"
    app = QApplication(sys.argv)
    win = MainWindow(models_dir)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
