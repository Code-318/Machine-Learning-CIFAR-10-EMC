from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QProgressBar,
    QFileDialog,
    QMessageBox,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage
import os
import numpy as np
from PIL import Image
import time

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "official_cnn.keras")


class ModelLoader(QThread):
    loaded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def run(self):
        try:
            from tensorflow import keras  # type: ignore
            model = keras.models.load_model(MODEL_PATH, compile=False)
            model(np.zeros((1, 32, 32, 3), dtype=np.float32), training=False)
            self.loaded.emit(model)
            
        except Exception as e:
            self.failed.emit(str(e))

class ClassifierPage(QWidget):
    def __init__(self):
        super().__init__()
        self.model = None

        self.class_names = [
            "Airplane", "Automobile", "Bird", "Cat", "Deer",
            "Dog", "Frog", "Horse", "Ship", "Truck"
        ]

        self.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: 600;
            }
        """)

        self.original_image = None
        self.original_pixmap = None
        self.true_label = None
        self._cifar_test = None

        self.layout = QGridLayout(self)
        self.layout.setSpacing(12)

        image_panel = self.create_image_panel()
        prediction_panel = self.create_prediction_panel()
        heatmap_panel = self.create_heatmap_panel()
        probabilities_panel = self.create_probabilities_panel()
        processing_panel = self.create_processing_panel()
        info_panel = self.create_info_panel()

        self.layout.addWidget(image_panel, 0, 0)
        self.layout.addWidget(prediction_panel, 0, 1, 1, 1)
        self.layout.addWidget(info_panel, 0, 2, 1, 1)

        self.layout.addWidget(heatmap_panel, 1, 0)
        self.layout.addWidget(probabilities_panel, 1, 1)
        self.layout.addWidget(processing_panel, 1, 2)

        self.layout.setColumnStretch(0, 1)
        self.layout.setColumnStretch(1, 1)
        self.layout.setColumnStretch(2, 1)

        self.layout.setRowStretch(0, 1)
        self.layout.setRowStretch(1, 1)

        self.predict_button.setEnabled(False)
        self.random_button.setEnabled(False)
        self.loader = ModelLoader()
        self.loader.loaded.connect(self.on_model_loaded)
        self.loader.failed.connect(
            lambda msg: QMessageBox.critical(self, "Model Error", msg)
        )
        self.loader.start()

    def on_model_loaded(self, model):
        from tensorflow import keras #type: ignore
        self.model = model
        #get model info for metric box
        self.total_params = self.model.count_params()
        self.num_layers = len(self.model.layers)
        self.num_conv_layers = sum(
            isinstance(layer, keras.layers.Conv2D)
            for layer in self.model.layers
        )
        self.predict_button.setEnabled(True)
        self.random_button.setEnabled(True)
        self.show_placeholder()
    
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_image()
        self.update_heatmap()

    def pil_to_pixmap(self, pil_image: Image.Image) -> QPixmap:
        rgb_image = pil_image.convert("RGB")
        arr = np.ascontiguousarray(np.array(rgb_image))
        height, width, channels = arr.shape
        bytes_per_line = channels * width
        q_image = QImage(
            arr.data, 
            width, 
            height, 
            bytes_per_line, 
            QImage.Format.Format_RGB888
        )
        return QPixmap.fromImage(q_image.copy())

    def open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select an Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )

        if not file_path:
            return

        try:
            image = Image.open(file_path).convert("RGB")

            self.original_image = image
            self.original_pixmap = self.pil_to_pixmap(image)

            self.true_label = None

            self.update_image()
            self.update_processing(1)

        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                f"Could not open image:\n{e}"
            )

    def update_image(self):
        if self.original_pixmap is None:
            return

        if self.image_display.width() <= 0 or self.image_display.height() <= 0:
            return

        scaled_pixmap = self.original_pixmap.scaled(
            self.image_display.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation
        )

        self.image_display.setPixmap(scaled_pixmap)

    def load_random_image(self):
        try:
            from tensorflow import keras #type: ignore
            if self._cifar_test is None:
                (_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()

                self._cifar_test = (x_test, y_test.flatten())

            x, y = self._cifar_test

            i = np.random.randint(len(x))

            self.original_image = Image.fromarray(x[i])
            self.original_pixmap = self.pil_to_pixmap(self.original_image)

            self.true_label = int(y[i])
            self.update_image()
            self.update_processing(1)

        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to load CIFAR-10 image:\n{e}"
            )
            
    def predict(self, img):
        self.input_shape = self.model.input_shape
        img = img.resize((32, 32))
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = np.expand_dims(x, axis=0)

        logits = self.model(x, training=False).numpy()[0]
        e = np.exp(logits - logits.max())
        return e / e.sum()
    
    def run_predict(self):
        if self.original_image is None:
            QMessageBox.warning(
                self, "No Image", "Please load an image first."
            )
            return

        try:
            start_time = time.perf_counter()
            self.update_processing(2)
            probs = self.predict(self.original_image)
            top_indices = np.argsort(probs)[::-1]

            top_1 = top_indices[0]
            top_2 = top_indices[1]

            top_1_probability = probs[top_1]
            top_2_probability = probs[top_2]
            self.margin = top_1_probability - top_2_probability

            self.entropy = -np.sum(
                probs * np.log(probs + 1e-10)
            )

            self.update_processing(3)

            predicted_class = int(np.argmax(probs))
            confidence = probs[predicted_class] * 100

            actual = self.class_names[self.true_label] if self.true_label is not None else None
            self.prediction_display.setText(
                self.format_result(self.class_names[predicted_class], confidence, actual)
            )

            if actual is None:
                self.set_result_accent(None)
            else:
                self.set_result_accent(
                    "correct" if actual == self.class_names[predicted_class] else "wrong"
                )

            self.update_bars(probs)
            end_time = time.perf_counter()

            self.inference_time = int((end_time - start_time) * 1000)
            self.update_processing(4)
            self.show_heatmap(predicted_class)
            self.update_technical()
            self.update_processing(5)  

        except Exception as e:
            QMessageBox.critical(
                self, "Prediction Error", str(e)
            )
    def update_bars(self, probs):
        sorted_indices = np.argsort(probs)[::-1]

        for i in sorted_indices:
            bar, percentage_label = self.probability_bars[i]

            percentage = probs[i] * 100

            bar.setValue(round(percentage))
            percentage_label.setText(f"{percentage:.1f}%")

            row = self.probability_rows[i]
            self.probabilities_layout.removeItem(row)
            self.probabilities_layout.addLayout(row)
    def update_technical(self):
        self.info_display2.setText(f"""
            <h2 align="center">Technical Information</h2>
            <center>
            <table width="70%" cellspacing="2">
                <tr>
                    <td align="left">Inference Time:</td>
                    <td align="right"><b>{self.inference_time} ms</b></td>
                </tr>
                <tr>
                    <td align="left">Confidence Margin:</td>
                    <td align="right"><b>{self.margin:.2f}</b></td>
                </tr>
                <tr>
                    <td align="left">Entropy:</td>
                    <td align="right"><b>{self.entropy:.3g}</b></td>
                </tr>
                <tr>
                    <td align="left">Input Size:</td>
                    <td align="right"><b>{self.input_shape[1:]}</b></td>
                </tr>
            </table>
            </center>
        """)

    def create_image_panel(self):
        panel = QGroupBox("Image Input")
        layout = QVBoxLayout(panel)

        self.image_display = QLabel("No image loaded")
        self.image_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_display.setMinimumSize(200, 200)

        buttons = QHBoxLayout()
        self.load_button = QPushButton("Load Image...")
        self.random_button = QPushButton("Random CIFAR-10")

        buttons.addWidget(self.load_button)
        buttons.addWidget(self.random_button)

        self.load_button.clicked.connect(self.open_image)
        self.random_button.clicked.connect(self.load_random_image)

        layout.addWidget(self.image_display, 1)
        layout.addLayout(buttons)

        return panel

    def create_prediction_panel(self):
        panel = QGroupBox("Prediction Result")
        layout = QVBoxLayout(panel)

        self.prediction_display = QLabel()
        self.prediction_display.setTextFormat(Qt.TextFormat.RichText)
        self.prediction_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.prediction_display.setWordWrap(True)
        self.prediction_display.setStyleSheet("""
            QLabel {
                background-color: rgba(128, 128, 128, 0.12);
                border-radius: 8px;
                padding: 16px;
            }
        """)
        self.prediction_display.setText(
            "<span style='font-size:15px; color:#888;'>Loading model...</span>"
        )

        self.predict_button = QPushButton("Predict")
        self.predict_button.setMinimumHeight(36)
        self.predict_button.clicked.connect(self.run_predict)

        layout.addWidget(self.prediction_display, 1)
        layout.addWidget(self.predict_button)
        return panel

    def show_placeholder(self):
        self.prediction_display.setText(
            "<span style='font-size:15px; color:#888;'>"
            "Press &quot;Predict&quot; to see the result!</span>"
        )
        self.info_display1.setText(f"""
            <h2 align="center">Model Metrics</h2>
            <center>
            <table width="70%" cellspacing="2">
                <tr>
                    <td align="left">Architecture:</td>
                    <td align="right"><b>Custom CNN</b></td>
                </tr>
                <tr>
                    <td align="left">Total Parameters:</td>
                    <td align="right"><b>{self.total_params:,}</b></td>
                </tr>
                <tr>
                    <td align="left">Convolutional Layers:</td>
                    <td align="right"><b>{self.num_conv_layers}</b></td>
                </tr>
                <tr>
                    <td align="left">Total Layers:</td>
                    <td align="right"><b>{self.num_layers}</b></td>
                </tr>
            </table>
            </center>
        """)
        self.info_display2.setText("<span style='font-size:15px; color:#888;'>Press Predict to see Technical Details</span>")

    def format_result(self, name, confidence, actual=None):
        html = (
            f"<p style='margin:0; font-size:30px; font-weight:700;'>{name}</p>"
            f"<p style='margin:4px 0 0 0; font-size:16px; color:#888;'>"
            f"{confidence:.1f}% confidence</p>"
        )
        if actual:
            correct = actual == name
            color = "#2e9e5b" if correct else "#d64545"
            mark = "Correct" if correct else f"Actual: {actual}"
            html += (
                f"<p style='margin:12px 0 0 0; font-size:14px; "
                f"font-weight:600; color:{color};'>{mark}</p>"
            )
        return html

    def set_result_accent(self, state):
        border = {
            "correct": "2px solid #2e9e5b",
            "wrong": "2px solid #d64545",
            None: "2px solid transparent",
        }[state]
        self.prediction_display.setStyleSheet(f"""
            QLabel {{
                background-color: rgba(128, 128, 128, 0.12);
                border: {border};
                border-radius: 8px;
                padding: 16px;
            }}
        """)
    def create_info_panel(self):
        panel = QGroupBox("Technical Metrics")
        layout = QVBoxLayout(panel)
        self.info_display1 = QLabel()
        self.info_display2 = QLabel()
        self.info_display1.setText(
            "<span style='font-size:15px; color:#888;'>Loading model...</span>"
        )
        self.info_display1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info_display2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_display1, 1)
        layout.addWidget(self.info_display2, 1)
        return panel
        
    def create_heatmap_panel(self):
        panel = QGroupBox("Grad-CAM Heatmap")
        layout = QVBoxLayout(panel)

        self.heatmap_display = QLabel(
            "Heatmap will appear after prediction..."
        )
        self.heatmap_display.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(self.heatmap_display, 1)

        return panel

    def create_probabilities_panel(self):
        panel = QGroupBox("Class Probabilities")
        layout = QVBoxLayout(panel)

        self.probabilities_layout = layout

        self.probability_bars = []
        self.probability_rows = []

        classes = [
            "Airplane", "Automobile", "Bird", "Cat", "Deer",
            "Dog", "Frog", "Horse", "Ship", "Truck"
        ]

        for class_name in classes:
            row = QHBoxLayout()

            name = QLabel(class_name)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)

            percentage = QLabel("0.0%")

            row.addWidget(name)
            row.addWidget(bar, 1)
            row.addWidget(percentage)

            layout.addLayout(row)

            self.probability_bars.append((bar, percentage))
            self.probability_rows.append(row)
        
        return panel
    def update_processing(self, current_step):
        for i, label in enumerate(self.processing_labels):

            if i < current_step:
                label.setText("◉  " + self.steps[i])

            elif i == current_step:
                label.setText("◯  " + self.steps[i])

            else:
                label.setText("◯  " + self.steps[i])

        self.progress_bar.setValue(current_step)

    def create_processing_panel(self):
        panel = QGroupBox("Processing Steps")
        layout = QVBoxLayout(panel)
        

        self.steps = [
            "Image loaded",
            "Preprocessing...",
            "Running inference...",
            "Generating heatmap...",
            "Done!"
        ]

        self.processing_labels = []

        for step in self.steps:
            label = QLabel("◯  " + step)
            #label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
            self.processing_labels.append(label)

        layout.addStretch()

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 5)
        self.progress_bar.setValue(0)

        layout.addWidget(self.progress_bar)

        return panel
    def make_gradcam(self, img, class_index):
        import tensorflow as tf
        from tensorflow import keras  # type: ignore

        x = np.asarray(img.resize((32, 32)), dtype=np.float32) / 255.0
        x = tf.convert_to_tensor(x[None])

        if getattr(self, "_grad_model", None) is None:
            last_conv = next(
                l for l in reversed(self.model.layers)
                if isinstance(l, keras.layers.Conv2D)
            )
            self._grad_model = keras.Model(
                self.model.inputs, [last_conv.output, self.model.output]
            )

        with tf.GradientTape() as tape:
            conv_out, preds = self._grad_model(x, training=False)
            score = preds[0, class_index]

        grads = tape.gradient(score, conv_out)
        weights = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
        cam = tf.nn.relu(cam).numpy()
        cam /= cam.max() + 1e-8
        return cam

    def overlay_heatmap(self, img, cam, alpha=0.45, max_side=256):
        scale = max_side / max(img.size)
        base = img.convert("RGB").resize(
            (round(img.width * scale), round(img.height * scale)), Image.BICUBIC
        )

        cam_img = Image.fromarray(np.uint8(cam * 255)).resize(base.size, Image.BILINEAR)
        c = np.asarray(cam_img, dtype=np.float32) / 255.0

        r = np.clip(1.5 - np.abs(4 * c - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * c - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * c - 1), 0, 1)
        colored = np.stack([r, g, b], axis=-1) * 255

        out = (1 - alpha) * np.asarray(base, dtype=np.float32) + alpha * colored
        return Image.fromarray(out.astype(np.uint8))

    def show_heatmap(self, class_index):
        cam = self.make_gradcam(self.original_image, class_index)
        overlay = self.overlay_heatmap(self.original_image, cam)
        self.heatmap_pixmap = self.pil_to_pixmap(overlay)
        self.update_heatmap()

    def update_heatmap(self):
        if getattr(self, "heatmap_pixmap", None) is None:
            return
        self.heatmap_display.setPixmap(
            self.heatmap_pixmap.scaled(
                self.heatmap_display.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )