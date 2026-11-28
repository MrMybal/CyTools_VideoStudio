"""Independent VSR instances per eye, with one eye uploaded at a time."""
from ..i18n import tr
from contextlib import ExitStack
import numpy as np

from .dimensions import plan_dimensions
from .jobspec import is_same_size_mode
from .vr import StereoGeometry
from .vsr_engine import VsrEngine


class StereoEngine:
    def __init__(self, backend, plan, quality="HIGH", *, layout="mono", swap_eyes=False, resize_only=False, resize_filter="lanczos"):
        self.backend, self.plan, self.quality = backend, plan, quality
        self.layout, self.swap_eyes = layout, swap_eyes
        self.resize_only, self.resize_filter = resize_only, resize_filter
        self.stack = ExitStack()
        self.engines = []
        self.input_size = None
        self._gpu_output = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stack.__exit__(*exc)

    def _configure(self, in_height, in_width):
        source = StereoGeometry(self.layout, in_width, in_height)
        target = StereoGeometry(self.layout, self.plan.output_width, self.plan.output_height)
        if self.input_size != (in_width, in_height):
            if self.engines:
                raise ValueError(tr('La résolution source a changé pendant le traitement.'))
            iw, ih = source.eye_size
            ow, oh = target.eye_size
            if self.resize_only:
                from .resize_engine import ResizeEngine
                for _ in range(source.rows * source.columns):
                    self.engines.append(self.stack.enter_context(ResizeEngine(self.backend, (iw, ih), (ow, oh), self.resize_filter)))
            else:
                eye_plan = plan_dimensions(input_width=iw, input_height=ih,
                    requested_width=ow, requested_height=oh,
                    allow_same_size=is_same_size_mode(self.quality))
                for _ in range(source.rows * source.columns):
                    self.engines.append(self.stack.enter_context(VsrEngine(self.backend, eye_plan, self.quality)))
            self.input_size = in_width, in_height
        return source, target

    def run_rgb24_buffer(self, buf, in_height, in_width):
        source, target = self._configure(in_height, in_width)
        if getattr(self.backend, "supports_frame_packing", False):
            b = self.backend
            packed = b.upload_rgb24(buf, in_height, in_width)
            if self._gpu_output is None:
                self._gpu_output = b.cp.empty(target.width * target.height * 3, b.cp.uint8)
            iw, ih = source.eye_size
            ow, oh = target.eye_size
            for index, engine in enumerate(self.engines):
                eye_index = len(self.engines)-1-index if self.swap_eyes else index
                sy, sx = divmod(eye_index, source.columns)
                dy, dx = divmod(index, target.columns)
                eye = b.unpack_rgb_eye(packed, in_width, iw, ih, sx*iw, sy*ih)
                out = engine.run_frame(eye)
                b.pack_rgb_eye(out, self._gpu_output, target.width, ow, oh, dx*ow, dy*oh)
            return b.download_rgb24_buffer(self._gpu_output)
        frame = np.frombuffer(buf, np.uint8).reshape(in_height, in_width, 3)
        eyes = source.split(frame)
        if self.swap_eyes and len(eyes) == 2:
            eyes.reverse()
        iw, ih = source.eye_size
        ow, oh = target.eye_size
        output = np.empty((target.height, target.width, 3), np.uint8)
        for index, (engine, eye) in enumerate(zip(self.engines, eyes)):
            raw = engine.run_rgb24(eye.tobytes(), ih, iw)
            y, x = divmod(index, target.columns)
            output[y*oh:(y+1)*oh, x*ow:(x+1)*ow] = np.frombuffer(raw, np.uint8).reshape(oh, ow, 3)
        return output.tobytes()

    def run_rgb24(self, buf, in_height, in_width):
        result = self.run_rgb24_buffer(buf, in_height, in_width)
        return result if isinstance(result, bytes) else result.tobytes()

    def run_cuda_rgb24(self, buf, in_height, in_width):
        packed = self.backend.upload_rgb24(buf, in_height, in_width)
        return self.run_cuda_frame(packed, in_height, in_width)

    def run_cuda_frame(self, packed, in_height, in_width):
        """Input RGB uint8 and output RGBA uint8 both stay on the GPU."""
        source, target = self._configure(in_height, in_width)
        b = self.backend
        output = b.cp.empty((target.height, target.width, 4), b.cp.uint8)
        iw, ih = source.eye_size
        ow, oh = target.eye_size
        for index, engine in enumerate(self.engines):
            eye_index = len(self.engines)-1-index if self.swap_eyes else index
            sy, sx = divmod(eye_index, source.columns)
            dy, dx = divmod(index, target.columns)
            if self.resize_only:
                engine.run_packed(packed, output, in_width, target.width, sx*iw, sy*ih, dx*ow, dy*oh)
                continue
            eye = b.unpack_rgb_eye(packed, in_width, iw, ih, sx*iw, sy*ih)
            out = engine.run_frame(eye)
            b.pack_rgba_eye(out, output, target.width, ow, oh, dx*ow, dy*oh)
        b.synchronize()
        return output
