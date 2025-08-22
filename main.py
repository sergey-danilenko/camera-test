import logging
import time
import argparse
import multiprocessing as mp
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

    def __init__(self, func: Callable[[np.ndarray], np.ndarray], description: str):
        self.func = func
        self.description = description

    def apply(self, frame: np.ndarray) -> np.ndarray:
        return self.func(frame)


FILTERS: List[FilterType] = list(FilterType)


class FilterManager:
    def __init__(self):
        self.index = 0

    def set_filter(self, idx: int):
        if 0 <= idx < len(FILTERS):
            self.index = idx

    def apply(self, frame: np.ndarray) -> np.ndarray:
        return FILTERS[self.index].apply(frame)

    def name(self) -> str:
        return FILTERS[self.index].name

    def description(self) -> str:
        return FILTERS[self.index].description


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
    def __init__(self):
        self._font = cv2.FONT_HERSHEY_SIMPLEX
        self._font_thickness = 1
        self._font_scale_fps = 0.3
        self._font_scale_list = 0.3
        self._color = Colors.black
        self._selected_color = Colors.red
        self._fps_color = Colors.green
        self._line = cv2.FILLED

    def draw(self, img: np.ndarray, fps: float, manager) -> np.ndarray:
        h, w = img.shape[:2]
        self._put_text(
            img,
            text=f"{w}x{h} | {fps:.1f} FPS",
            org=(20, 35),
        )

        y0 = 50
        for i, flt in enumerate(FILTERS):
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
        color: tuple[int, int, int] = None,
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
            self._line
        )


def process_worker(q_in: mp.Queue, q_out: mp.Queue, filter_idx: mp.Value):
    while True:
        frame = q_in.get()
        if frame is None:
            break
        idx = filter_idx.value
        out = FILTERS[idx].apply(frame)
        q_out.put((out, idx))


class VideoPipeline:
    def __init__(self, camera: int = 0, width: int = 0, height: int = 0):
        self.camera = camera
        self.width = width
        self.height = height

        self.ctx = mp.get_context("spawn")
        self.q_in = self.ctx.Queue(maxsize=3)
        self.q_out = self.ctx.Queue(maxsize=3)

        self.filter_idx = mp.Value('i', 0)
        self.proc = self.ctx.Process(
            target=process_worker,
            args=(self.q_in, self.q_out, self.filter_idx),
            daemon=True,
        )
        self.manager = FilterManager()
        self.hud = HUD()

    def run(self):
        try:
            cap = cv2.VideoCapture(self.camera, cv2.CAP_ANY)
            if self.width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            if self.height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

            if not cap.isOpened():
                logger.error("Не удалось открыть камеру")
                return 1
        except Exception as e:
            logger.exception("Ошибка при инициализации камеры: %s", e)
            return 1

        print("Доступные фильтры:")
        for i, flt in enumerate(FILTERS):
            print(f"  {i+1}: {flt.description}")
        print(f"Нажмите 1..{len(FILTERS)} для переключения фильтров, q для выхода")

        self.proc.start()
        fps = FPS()
        win = "OpenCV Pipeline (multiprocess)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                try:
                    self.q_in.put_nowait(frame)
                except Exception as e:
                    logger.warning("Не удалось положить кадр в очередь: %s", e)

                try:
                    out, idx = self.q_out.get_nowait()
                    self.manager.set_filter(idx)
                except Exception as e:
                    logger.warning(
                        "Не удалось получить кадр из очереди q_out: %s", e,
                    )
                    continue

                f = fps.tick()
                out = self.hud.draw(out, f, self.manager)
                cv2.imshow(win, out)

                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'):
                    logger.info("Выход 'q'")
                    break
                elif 49 <= k <= 49 + len(FILTERS) - 1:
                    new_idx = k - 49
                    self.filter_idx.value = new_idx
                    logger.info(
                        "Выбран фильтр: %s",
                        FILTERS[new_idx].description,
                    )
                    self.manager.set_filter(new_idx)

        except KeyboardInterrupt:
            logger.info("Exit with: (Ctrl+C)")
        finally:
            try:
                self.q_in.put_nowait(None)
            except Exception as e:
                logger.warning(
                    "Не удалось положить сигнал завершения в очередь q_in: %s",
                    e,
                )
            cap.release()
            cv2.destroyAllWindows()
            self.proc.join(timeout=1)
            if self.proc.is_alive():
                self.proc.terminate()
        return 0


def parse_args(argv: List[str]):
    p = argparse.ArgumentParser(description="OpenCV мультипроцессный видеопайплайн с фильтрами")
    p.add_argument("--camera", type=int, default=0, help="Индекс камеры (по умолчанию 0)")
    p.add_argument("--width", type=int, default=0, help="Желаемая ширина кадра")
    p.add_argument("--height", type=int, default=0, help="Желаемая высота кадра")
    return p.parse_args(argv)


def main(argv: List[str]) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] [%(levelname)s] %(message)s',
    )

    args = parse_args(argv)
    pipeline = VideoPipeline(args.camera, args.width, args.height)
    logger.info("App started...\n")
    res = pipeline.run()
    logger.info("\n\nApp stopped...")

    return res


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))
