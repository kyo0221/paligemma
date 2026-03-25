import numpy as np
import pyzed.sl as sl


class ZedApiUtils:
    """ZED camera helper for PaliGemma image preprocessing."""

    INPUT_SIZE = 224
    RESIZED_WIDTH = 398
    RESIZED_HEIGHT = 224

    def __init__(self):
        self.zed = sl.Camera()
        self.runtime = sl.RuntimeParameters()
        self.image = sl.Mat()

        self.init_param()

    def __del__(self):
        if hasattr(self, "zed"):
            self.zed.close()

    def init_param(self):
        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.HD720
        init.camera_fps = 15
        init.coordinate_units = sl.UNIT.METER
        init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD

        err = self.zed.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"failed to open ZED camera: {err}")

    def grab(self):
        return self.zed.grab(self.runtime) == sl.ERROR_CODE.SUCCESS

    def get_image(self):
        """Return a center-cropped RGB image with shape (224, 224, 3)."""
        self.zed.retrieve_image(
            self.image,
            sl.VIEW.RIGHT,
            sl.MEM.CPU,
            sl.Resolution(self.RESIZED_WIDTH, self.RESIZED_HEIGHT),
        )
        img = self.image.get_data().copy()
        img = self._convert_bgra_to_rgb(img)
        img = self._center_crop_square(img, self.INPUT_SIZE)
        return img

    @staticmethod
    def _convert_bgra_to_rgb(img):
        if img.ndim != 3:
            raise ValueError(f"unexpected image ndim: {img.ndim}")
        return img[:, :, [2, 1, 0]]

    @staticmethod
    def _center_crop_square(img, size):
        height, width = img.shape[:2]
        if height < size or width < size:
            raise ValueError(
                f"image is smaller than crop size: ({width}, {height}) < {size}"
            )

        top = (height - size) // 2
        left = (width - size) // 2
        cropped = img[top : top + size, left : left + size]

        if cropped.shape[0] != size or cropped.shape[1] != size:
            raise ValueError(
                f"cropped image size is invalid: {cropped.shape[:2]}, expected {(size, size)}"
            )

        return np.ascontiguousarray(cropped)
