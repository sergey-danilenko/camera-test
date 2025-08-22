import logging
import time
import argparse
import multiprocessing as mp
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, NamedTuple

import cv2
import numpy as np
from cv2.typing import MatLike

logger = logging.getLogger(__name__)


def cv2_none(frame: MatLike) -> MatLike:
    return frame


def cv2_gray_frame(frame: MatLike) -> MatLike:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def cv2_blur_frame(frame: MatLike, k: int = 5) -> MatLike:
    k = max(1, k | 1)
    return cv2.GaussianBlur(frame, (k, k), 0)


def cv2_edges_frame(frame: MatLike) -> MatLike:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(g, 100, 200)
    return cv2.cvtColor(e, cv2.COLOR_GRAY2BGR)


def cv2_sharpen(frame: MatLike) -> MatLike:
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(frame, -1, kernel)


def cv2_adjusted_frame(
    frame: MatLike, alpha: float = 1.3, beta: float = 0,
) -> MatLike:
    return cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)


class FilterType(Enum):
    NONE = (cv2_none, "No filter")
    GRAY = (cv2_gray_frame, "Shades of gray")
    BLUR = (cv2_blur_frame, "GaussianBlur")
    EDGES = (cv2_edges_frame, "Edges")
    SHARPEN = (cv2_sharpen, "Sharpening")
    CONTRASTED = (cv2_adjusted_frame, "Contrasting")

    def __init__(self, func: Callable[[MatLike], MatLike], description: str):
        self.func = func
        self.description = description

    def apply(self, frame: MatLike) -> MatLike:
        return self.func(frame)


Filters = List[FilterType]


def _get_filters() -> Filters:
    return list(FilterType)


class FilterManager:
    def __init__(self) -> None:
        self.index = 0
        self._filters = _get_filters()

    @property
    def filters(self) -> Filters:
        return self._filters

    def set_filter(self, idx: int) -> None:
        if 0 <= idx < len(self._filters):
            self.index = idx

    def apply(self, frame: MatLike) -> MatLike:
        return self._filters[self.index].apply(frame)

    def name(self) -> str:
        return self._filters[self.index].name

    def description(self) -> str:
        return self._filters[self.index].description


class FPS:
    def __init__(self):
        self.last = time.time()
        self.frames = 0
        self.fps = 0.0

    def tick(self) -> float:
        self.frames += 1
        now = time.time()
        dt = now - self.last
        if dt >= 0.5:
            self.fps = self.frames / dt
            self.frames = 0
            self.last = now
        return self.fps


class Colors(NamedTuple):
    black = (0, 0, 0)
    red = (0, 0, 255)
    green = (0, 255, 0)


class HUD:
    def __init__(
        self,
        font: int = cv2.FONT_HERSHEY_SIMPLEX,
        font_thickness: int = 1,
        font_scale_fps: int = 0.3,
        font_scale_list: int = 0.3,
        color: Colors = Colors.black,
        selected_color: Colors = Colors.red,
        fps_color: Colors = Colors.green,
        line: int = cv2.FILLED,
    ):
        self._font = font
        self._font_thickness = font_thickness
        self._font_scale_fps = font_scale_fps
        self._font_scale_list = font_scale_list
        self._color = color
        self._selected_color = selected_color
        self._fps_color = fps_color
        self._line = line

    def draw(
        self,
        img: np.ndarray,
        fps: float,
        manager: FilterManager,
    ) -> np.ndarray:
        h, w = img.shape[:2]
        self._put_text(
            img,
            text=f"{w}x{h} | {fps:.1f} FPS",
            org=(20, 35),
        )

        y0 = 50
        for i, flt in enumerate(manager.filters):
            txt = f"{i + 1}: {flt.description}"
            color = self._selected_color if i == manager.index else self._color
            self._put_text(
                img,
                text=txt,
                org=(20, y0),
                color=color,
                scale=self._font_scale_list,
            )
            y0 += 10
        return img

    def _put_text(
        self,
        img: np.ndarray,
        text: str,
        org: tuple[int, int],
        color: Colors = None,
        scale: float = None,
    ):
        cv2.putText(
            img,
            text,
            org,
            self._font,
            scale or self._font_scale_fps,
            color or self._fps_color,
            self._font_thickness,
            self._line,
        )


class Worker:
    def __init__(self, filters: Filters):
        self._filters = filters

    def process(
        self,
        q_in: mp.Queue,
        q_out: mp.Queue,
        filter_idx: mp.Value,
    ) -> None:
        while True:
            frame = q_in.get()
            if frame is None:
                break
            idx = filter_idx.value
            out = self._filters[idx].apply(frame)
            q_out.put((out, idx))


def _show_in_console(filters: Filters) -> None:
    print("Доступные фильтры:")
    for i, flt in enumerate(filters):
        print(f"  {i + 1}: {flt.description}")
    print(
        f"Нажмите 1..{len(filters)} для переключения фильтров, q для выхода")


@dataclass
class Camera:
    id: int = 0
    width: int = 640
    height: int = 480


class VideoPipeline:
    def __init__(
        self,
        camera: Camera,
        name: str = "Test VideoPipeline"
    ):
        self.camera = camera
        self.name = name
        self._ctx = mp.get_context("spawn")
        self._q_in = self._ctx.Queue(maxsize=3)
        self._q_out = self._ctx.Queue(maxsize=3)

        self._filter_idx = mp.Value('i', 0)
        self._manager = FilterManager()
        self._hud = HUD()
        self._worker = Worker(self._manager.filters)

        self._proc = self._ctx.Process(
            target=self._worker.process,
            args=(self._q_in, self._q_out, self._filter_idx),
            daemon=True,
        )

    def _show(self, cap: cv2.VideoCapture):
        fps = FPS()
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            try:
                self._q_in.put_nowait(frame)
            except Exception as e:
                logger.warning("Не удалось положить кадр в очередь: %s", e)

            try:
                out, idx = self._q_out.get_nowait()
                self._manager.set_filter(idx)
            except Exception as e:
                logger.warning(
                    "Не удалось получить кадр из очереди q_out: %s", e,
                )
                continue

            f = fps.tick()
            out = self._hud.draw(out, f, self._manager)
            cv2.imshow(self.name, out)

            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                logger.info("Выход 'q'")
                break
            elif 49 <= k <= 49 + len(self._manager.filters) - 1:
                new_idx = k - 49
                self._filter_idx.value = new_idx
                logger.info(
                    "Выбран фильтр: %s",
                    self._manager.filters[new_idx].description,
                )
                self._manager.set_filter(new_idx)

    def run(self):
        try:
            cap = cv2.VideoCapture(self.camera.id, cv2.CAP_ANY)
            if self.camera.width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera.width)
            if self.camera.height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera.height)

            if not cap.isOpened():
                logger.error("Не удалось открыть камеру")
                return 1
        except Exception as e:
            logger.exception("Ошибка при инициализации камеры: %s", e)
            return 1

        _show_in_console(self._manager.filters)

        self._proc.start()
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)

        try:
            self._show(cap)
        except KeyboardInterrupt:
            logger.info("Exit with: (Ctrl+C)")
        finally:
            try:
                self._q_in.put_nowait(None)
            except Exception as e:
                logger.warning(
                    "Не удалось положить сигнал завершения в очередь q_in: %s",
                    e,
                )
            cap.release()
            cv2.destroyAllWindows()
            self._proc.join(timeout=1)
            if self._proc.is_alive():
                self._proc.terminate()
        return 0


def get_camera(argv: List[str]) -> Camera:
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0, help="Индекс камеры (по умолчанию 0)")
    p.add_argument("--width", type=int, default=0, help="Ширина кадра")
    p.add_argument("--height", type=int, default=0, help="Высота кадра")

    args = p.parse_args(argv)
    return Camera(
        id=args.camera,
        width=args.width,
        height=args.height,
    )


def main(argv: List[str]) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] [%(levelname)s] %(message)s',
    )

    pipeline = VideoPipeline(camera=get_camera(argv))
    logger.info("App started...\n")
    res = pipeline.run()
    logger.info("\n\nApp stopped...")

    return res


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
