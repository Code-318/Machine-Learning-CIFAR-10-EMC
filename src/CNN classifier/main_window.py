from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from classifier_page import ClassifierPage


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("CNN Image Classifier")
        self.resize(1100, 700)
        self.setMinimumWidth(850)
        self.setMinimumHeight(600)

        self.sidebar = QListWidget()
        self.sidebar.addItems(["Classifier", "CNN Explorer", "Model Analytics"])
        self.sidebar.setFixedWidth(150)

        self.stack = QStackedWidget()
        self.stack.addWidget(ClassifierPage())
        self.stack.addWidget(self.create_page("CNN Explorer", "explore the cnn"))
        self.stack.addWidget(self.create_page("Model Analytics", "View stats and stuff."))

        # connect sidebar row changes to the stacked widget index
        self.sidebar.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.sidebar.setCurrentRow(0)  # start with first item

        # place both widgets inside a horizontal layout
        main_layout = QHBoxLayout(self)
        main_layout.addWidget(self.sidebar)
        main_layout.addWidget(self.stack)

    def create_page(self, title: str, body: str) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        content = QLabel(body)
        layout.addWidget(content)
        layout.addStretch()  # push content to the top
        return page