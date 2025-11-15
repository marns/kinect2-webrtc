from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Optional
from fractions import Fraction

import numpy as np
from av import VideoFrame
from aiortc import MediaStreamTrack

try:
    import cv2  # type: ignore
    _cv2_import_error: Optional[Exception] = None
except Exception as e:  # pragma: no cover - optional dependency on some platforms
    # Preserve the original import error for better diagnostics during runtime.
    cv2 = None  # type: ignore
    _cv2_import_error = e


logger = logging.getLogger(__name__)


class FrameSource:
    """Abstract frame source for video.

    Implementations should return RGB frames as numpy arrays (H, W, 3), dtype=uint8.
    """

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def read(self) -> Optional[np.ndarray]:
        raise NotImplementedError


class OpenCVSource(FrameSource):
    def __init__(
        self,
        device: int = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None,
        stream: str = "color",
        depth_model: str = "midas_small",
        depth_device: str = "auto",
        depth_downscale: float = 1.0,
        depth_upscale_output: bool = True,
    ):
        if cv2 is None:
            details = f" Import error: {_cv2_import_error!r}" if '_cv2_import_error' in globals() and _cv2_import_error else ""
            raise RuntimeError(
                "OpenCV is not available. Install opencv-python (or opencv-python-headless)." + details
            )
        normalized_stream = stream.lower()
        if normalized_stream not in ("color", "depth"):
            raise ValueError(f"Unsupported OpenCV stream: {stream}")
        self.device_index = device
        self.width = width
        self.height = height
        self.fps = fps
        self.stream = normalized_stream
        self.depth_model = depth_model
        self.depth_device = depth_device
        self.depth_downscale = float(depth_downscale or 1.0)
        if self.depth_downscale <= 0:
            raise ValueError("depth_downscale must be greater than 0")
        if self.depth_downscale > 1.0:
            self.depth_downscale = 1.0
        self.depth_upscale_output = bool(depth_upscale_output)
        self.cap = None
        self._depth_estimator = None

    async def start(self) -> None:
        self.cap = cv2.VideoCapture(self.device_index)
        if self.width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps:
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        if self.stream == "depth":
            self._ensure_depth_estimator()

    async def stop(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def read(self) -> Optional[np.ndarray]:
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok:
            return None
        # BGR -> RGB
        frame = frame[:, :, ::-1]
        if self.stream == "color":
            return frame
        return self._read_depth_frame(frame)

    def _read_depth_frame(self, rgb_frame: np.ndarray) -> Optional[np.ndarray]:
        estimator = self._ensure_depth_estimator()
        if estimator is None:
            return None
        input_frame = rgb_frame
        if self.depth_downscale < 0.999:
            h, w, _ = rgb_frame.shape
            scaled_w = max(1, int(w * self.depth_downscale))
            scaled_h = max(1, int(h * self.depth_downscale))
            input_frame = cv2.resize(rgb_frame, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)

        depth_map = estimator.estimate(input_frame)
        if depth_map is None:
            return None
        if self.depth_upscale_output and input_frame is not rgb_frame:
            depth_map = cv2.resize(depth_map, (rgb_frame.shape[1], rgb_frame.shape[0]), interpolation=cv2.INTER_CUBIC)

        depth_min = float(depth_map.min())
        depth_max = float(depth_map.max())
        denom = depth_max - depth_min
        if not np.isfinite(denom) or denom < 1e-6:
            normalized = np.zeros_like(depth_map, dtype=np.float32)
        else:
            normalized = (depth_map - depth_min) / denom
        # Invert so nearer (larger MiDaS values) appear white similar to Kinect depth mapping
        gray = np.clip(1.0 - normalized, 0.0, 1.0)
        gray_u8 = (gray * 255.0).astype(np.uint8)
        arr = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
        return arr

    def _ensure_depth_estimator(self):
        if self._depth_estimator is not None:
            return self._depth_estimator
        model_key = (self.depth_model or "").lower()
        if model_key != "midas_small":
            raise ValueError(f"Unsupported OpenCV depth model: {self.depth_model}")
        self._depth_estimator = MiDaSSmallEstimator(device=self.depth_device)
        return self._depth_estimator


class MiDaSSmallEstimator:
    """Thin wrapper around the MiDaS small model loaded via torch.hub."""

    _HUB_REPO = "intel-isl/MiDaS"
    _MODEL_NAME = "MiDaS_small"

    def __init__(self, device: str = "auto"):
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "PyTorch is required for OpenCV depth mode (install torch>=2.0)."
            ) from exc

        self._torch = torch
        self.device = self._resolve_device(device)
        logger.info("Loading MiDaS small depth model (%s)", self.device)
        self.model = torch.hub.load(self._HUB_REPO, self._MODEL_NAME, trust_repo=True)
        transforms = torch.hub.load(self._HUB_REPO, "transforms", trust_repo=True)
        self.transform = transforms.small_transform
        self.model.to(self.device)
        self.model.eval()
        self._lock = threading.Lock()

    def _resolve_device(self, device: str):
        requested = (device or "auto").lower()
        torch = self._torch
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dev = torch.device(requested)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but no GPU is available.")
        return dev

    def estimate(self, frame: np.ndarray) -> Optional[np.ndarray]:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Depth estimator expects HxWx3 RGB input")
        torch = self._torch
        input_batch = self.transform(frame).to(self.device)
        with self._lock:
            with torch.no_grad():
                prediction = self.model(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=frame.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
        depth_map = prediction.cpu().numpy().astype(np.float32, copy=False)
        return depth_map


class LibFreenect2Source(FrameSource):
    """libfreenect2-backed Kinect v2 frames via a tiny C shim loaded with ctypes.

    - Streams: `color`, `depth` (IR not yet exposed here).
    - Depth mapping: the native shim receives a depth frame from libfreenect2
      as 32-bit floats in millimeters and maps a chosen meter range to 8-bit grayscale.
      Near (min) maps to white (255), far (max) maps to black (0). Values outside
      [min,max] and invalid samples map to 0 (black).
    - Units: `min_depth_m` and `max_depth_m` are in meters.
    - Automatically attempts to recover from USB/power loss by resetting the
      libfreenect2 device with exponential backoff when frames stop arriving.
    """

    _INITIAL_RETRY_DELAY = 2.0
    _MAX_RETRY_DELAY = 30.0
    _FAILURE_THRESHOLD = 30  # ~1s at 30 FPS before forcing a reset

    def __init__(
        self,
        stream: str = "color",
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None,
        lib_path: Optional[str] = None,
        min_depth_m: float = 0.25,
        max_depth_m: float = 1.0,
    ):
        import ctypes

        normalized_stream = stream.lower()
        if normalized_stream not in ("color", "depth"):
            raise ValueError(f"Unsupported stream: {stream}")

        self.stream = normalized_stream
        self.width = width
        self.height = height
        self.fps = fps
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)

        if lib_path is None:
            # Default to native/build output inside project (repository root)
            from pathlib import Path

            # __file__ = <repo>/src/kinect2_webrtc/media.py
            # repo_root = <repo>
            repo_root = Path(__file__).resolve().parent.parent.parent
            candidate = list((repo_root / "native" / "build").glob("libkinect2shim*"))
            if not candidate:
                raise RuntimeError("kinect2shim library not found. Build native shim under kinect2-webrtc/native.")
            lib_path = str(candidate[0])

        self.ctypes = ctypes
        self.lib = ctypes.CDLL(lib_path)

        # typedefs
        self.K2Handle = ctypes.c_void_p
        self.c_uint8_p = ctypes.POINTER(ctypes.c_uint8)

        # signatures
        self.lib.k2_open.argtypes = [ctypes.c_int]
        self.lib.k2_open.restype = self.K2Handle

        self.lib.k2_close.argtypes = [self.K2Handle]
        self.lib.k2_close.restype = None

        self.lib.k2_get_color.argtypes = [self.K2Handle, ctypes.POINTER(self.c_uint8_p), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        self.lib.k2_get_color.restype = ctypes.c_int

        self.lib.k2_get_depth_u8.argtypes = [
            self.K2Handle,
            ctypes.POINTER(self.c_uint8_p),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_float,
            ctypes.c_float,
        ]
        self.lib.k2_get_depth_u8.restype = ctypes.c_int

        self.lib.k2_free.argtypes = [self.ctypes.c_void_p]
        self.lib.k2_free.restype = None

        self.handle = None
        self._flags = 1 if self.stream == "color" else 2
        self._consecutive_failures = 0
        self._retry_delay = self._INITIAL_RETRY_DELAY
        self._next_retry_ts = 0.0
        self._stopped = True

    async def start(self) -> None:
        self._stopped = False
        if not self._attempt_open(initial=True):
            raise RuntimeError("Failed to open Kinect v2 via libfreenect2.")

    async def stop(self) -> None:
        self._stopped = True
        self._next_retry_ts = 0.0
        self._retry_delay = self._INITIAL_RETRY_DELAY
        self._close_handle()

    def _get_color(self) -> Optional[np.ndarray]:
        if not self.handle:
            return None
        data_pp = self.c_uint8_p()
        w = self.ctypes.c_int(0)
        h = self.ctypes.c_int(0)
        ok = self.lib.k2_get_color(self.handle, self.ctypes.byref(data_pp), self.ctypes.byref(w), self.ctypes.byref(h))
        if not ok:
            return None
        width, height = int(w.value), int(h.value)
        size = width * height * 3
        # Copy into numpy and free C buffer
        buf = self.ctypes.cast(data_pp, self.ctypes.POINTER(self.ctypes.c_uint8 * size)).contents
        arr = np.frombuffer(buf, dtype=np.uint8).copy().reshape((height, width, 3))
        self.lib.k2_free(data_pp)
        return arr

    def _get_depth_u8(self) -> Optional[np.ndarray]:
        if not self.handle:
            return None
        data_pp = self.c_uint8_p()
        w = self.ctypes.c_int(0)
        h = self.ctypes.c_int(0)
        ok = self.lib.k2_get_depth_u8(self.handle, self.ctypes.byref(data_pp), self.ctypes.byref(w), self.ctypes.byref(h), self.min_depth_m, self.max_depth_m)
        if not ok:
            return None
        width, height = int(w.value), int(h.value)
        size = width * height
        buf = self.ctypes.cast(data_pp, self.ctypes.POINTER(self.ctypes.c_uint8 * size)).contents
        gray = np.frombuffer(buf, dtype=np.uint8).copy().reshape((height, width))
        self.lib.k2_free(data_pp)
        # Convert to RGB for WebRTC pipeline by stacking
        arr = np.stack([gray, gray, gray], axis=-1)
        return arr

    def read(self) -> Optional[np.ndarray]:
        if not self._ensure_handle():
            return None

        frame = self._get_color() if self.stream == "color" else self._get_depth_u8()
        if frame is None:
            self._record_failure(f"{self.stream} frame unavailable")
        else:
            self._record_success()
        return frame

    def _attempt_open(self, *, initial: bool = False) -> bool:
        handle = self.lib.k2_open(self._flags)
        if handle:
            self.handle = handle
            self._consecutive_failures = 0
            self._retry_delay = self._INITIAL_RETRY_DELAY
            self._next_retry_ts = 0.0
            if not initial:
                logger.info("Reopened Kinect v2 stream (%s)", self.stream)
            return True
        return False

    def _close_handle(self) -> None:
        if not self.handle:
            return
        try:
            self.lib.k2_close(self.handle)
        except Exception as exc:  # pragma: no cover - cleanup best effort
            logger.debug("Error while closing Kinect handle: %s", exc)
        finally:
            self.handle = None

    def _ensure_handle(self) -> bool:
        if self.handle:
            return True
        if self._stopped:
            return False

        now = time.monotonic()
        if now < self._next_retry_ts:
            return False
        if self._attempt_open():
            return True

        delay = self._schedule_next_retry(now)
        logger.warning("Failed to reopen Kinect v2 (%s); retrying in %.1fs", self.stream, delay)
        return False

    def _schedule_next_retry(self, now: float) -> float:
        delay = self._retry_delay
        self._next_retry_ts = now + delay
        self._retry_delay = min(self._retry_delay * 2.0, self._MAX_RETRY_DELAY)
        return delay

    def _record_failure(self, reason: str) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures < self._FAILURE_THRESHOLD:
            return
        self._consecutive_failures = 0
        self._reset_connection(reason)

    def _record_success(self) -> None:
        if self._consecutive_failures:
            self._consecutive_failures = 0
        self._retry_delay = self._INITIAL_RETRY_DELAY
        self._next_retry_ts = 0.0

    def _reset_connection(self, reason: str) -> None:
        if self._stopped:
            return
        self._close_handle()
        delay = self._schedule_next_retry(time.monotonic())
        logger.warning("Kinect connection reset (%s): %s. Next retry in %.1fs", self.stream, reason, delay)


class SourceVideoTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, source: FrameSource, fps: int = 30):
        super().__init__()
        self.source = source
        self._fps = fps
        self._frame_interval = 1.0 / float(fps)
        self._next_timestamp = time.time()
        self._time_base = Fraction(1, int(fps) if fps else 30)
        self._pts = 0

    async def recv(self) -> VideoFrame:
        # Throttle to target FPS
        now = time.time()
        delay = self._next_timestamp - now
        if delay > 0:
            await asyncio.sleep(delay)
        self._next_timestamp = time.time() + self._frame_interval

        frame = None
        # Try until we get a frame
        for _ in range(3):
            arr = self.source.read()
            if arr is not None:
                frame = VideoFrame.from_ndarray(arr, format="rgb24")
                frame.pts = self._pts
                frame.time_base = self._time_base
                self._pts += 1
                break
            await asyncio.sleep(0)

        if frame is None:
            # Produce a blank frame rather than raising
            arr = np.zeros((480, 640, 3), dtype=np.uint8)
            frame = VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = self._pts
            frame.time_base = self._time_base
            self._pts += 1
        return frame
