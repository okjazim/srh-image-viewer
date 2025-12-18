from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QSlider, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox, QGridLayout
from PySide6.QtCore import Qt, Signal
import numpy as np
import imageio

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore

class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError

class LogTransformationParamsWidget(BaseParamsWidget):
    """A widget for Log Transformation parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Log Transformation Factor:"))
        self.c_spinbox = QDoubleSpinBox()
        self.c_spinbox.setMinimum(10.0)
        self.c_spinbox.setMaximum(100.0)
        self.c_spinbox.setValue(46.0)
        layout.addWidget(self.c_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {"c": self.c_spinbox.value()}

class LaplacianSharpeningParamsWidget(BaseParamsWidget):
    """A widget for Laplacian Sharpening parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Laplacian Sharpening Factor:"))
        self.alpha_spinbox = QDoubleSpinBox()
        self.alpha_spinbox.setMinimum(0.0)
        self.alpha_spinbox.setMaximum(2.0)
        self.alpha_spinbox.setValue(1.0)
        layout.addWidget(self.alpha_spinbox)
        layout.addWidget(QLabel("Kernel Type:"))
        self.kernel_combo = QComboBox()
        self.kernel_combo.addItems(["4-neighbor", "8-neighbor"])
        layout.addWidget(self.kernel_combo)
        layout.addStretch()

    def get_params(self) -> dict:
        return {"alpha": self.alpha_spinbox.value(), "kernel_type": self.kernel_combo.currentText()}

class JasimControlsWidget(QWidget):

    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Control Panel</h3>"))

        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        # Stacked widget to hold the parameter UIs
        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        # Define operations and their corresponding parameter widgets
        operations = {
            "Log Transformation": LogTransformationParamsWidget,
            "Laplacian Sharpening": LaplacianSharpeningParamsWidget,
        }

        for name, widget_class in operations.items():
            widget = widget_class()
            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget
            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)

        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentTextChanged.connect(self._on_operation_changed)

    def _on_apply_clicked(self):
        operation_name = self.operation_selector.currentText()
        active_widget = self.param_widgets[operation_name]
        params = active_widget.get_params()
        params['operation'] = operation_name # Add operation name to params
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])

class JasimImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Jasim Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = JasimControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget
    
    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            # Ensure 2D images are correctly shaped (e.g., handle grayscale vs RGB)
            if image_data.ndim == 3 and image_data.shape[2] in [3, 4]: # RGB or RGBA
                # napari handles this well, but for processing, sometimes a single channel is needed
                pass
            elif image_data.ndim == 2: # Grayscale
                image_data = image_data[np.newaxis, :] # Add a channel dimension for consistency if desired
            else:
                print(f"Warning: Unexpected image dimensions {image_data.shape}")

            metadata = {'name': file_path.split('/')[-1]}
            # Add more metadata: original_shape, file_size, etc.
            return True, image_data, metadata, None # Session ID generated by store
        except Exception as e:
            print(f"Error loading 2D image {file_path}: {e}")
            return False, None, {}, None

    def _convolve2d(self, image, kernel):
        # Get dimensions
        image_height, image_width = image.shape
        kernel_height, kernel_width = kernel.shape

        # Create output array with same size as input
        output = np.zeros_like(image)

        # Calculate padding needed (assuming kernel is odd-sized)
        pad_h = kernel_height // 2
        pad_w = kernel_width // 2

        # Loop over each pixel (skip borders to avoid padding issues)
        for i in range(pad_h, image_height - pad_h):
            for j in range(pad_w, image_width - pad_w):
                # For each pixel, multiply kernel with neighborhood and sum
                sum_val = 0.0
                for ki in range(kernel_height):
                    for kj in range(kernel_width):
                        sum_val += image[i - pad_h + ki, j - pad_w + kj] * kernel[ki, kj]
                output[i, j] = sum_val

        return output
    


    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        processed_data = image_data.copy()

        operation = params.get('operation')

        if operation == "Log Transformation":
            img_float = processed_data.astype(float)
            c = params.get('c', 46.0)
            
            #apply log transformation directly: c * log(1 + pixel_value)
            processed_data = c * np.log(1 + img_float)
            
            # Clip to 0-255 range
            processed_data = np.clip(processed_data, 0, 255)
            
        elif operation == "Laplacian Sharpening":
            # Ensure we are working with a floating point image for calculations
            img_float = processed_data.astype(float)

            # Get parameters from the UI
            alpha = params.get('alpha', 1.0)
            kernel_type = params.get('kernel_type', '4-neighbor')

            # Define Laplacian kernels
            if kernel_type == "4-neighbor":
                # 4-neighbor Laplacian kernel
                kernel = np.array([[0, 1, 0],
                                   [1, -4, 1],
                                   [0, 1, 0]], dtype=float)
            else:  # 8-neighbor
                # 8-neighbor Laplacian kernel
                kernel = np.array([[1, 1, 1],
                                   [1, -8, 1],
                                   [1, 1, 1]], dtype=float)

            # Handle different image dimensions
            if img_float.ndim == 3:  # RGB image
                # Apply Laplacian to each channel separately
                sharpened = np.zeros_like(img_float)
                for channel in range(img_float.shape[2]):
                    # Apply convolution with the Laplacian kernel
                    laplacian = self._convolve2d(img_float[:, :, channel], kernel)
                    # Sharpen: original + alpha * laplacian
                    sharpened[:, :, channel] = img_float[:, :, channel] + alpha * laplacian
                processed_data = sharpened
            else:  # Grayscale image
                laplacian = self._convolve2d(img_float, kernel)
                # Sharpen: original + alpha * laplacian
                processed_data = img_float + alpha * laplacian

            # Clip values to valid range
            processed_data = np.clip(processed_data, 0, 255)

        # Ensure output data type is consistent (e.g., convert back to uint8 if processing changed it)
        processed_data = processed_data.astype(image_data.dtype)

        return processed_data