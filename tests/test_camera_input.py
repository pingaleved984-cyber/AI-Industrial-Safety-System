"""Large input frames are shrunk before processing (4K video stays fast)."""

import numpy as np

from yolo_camera import fit_width


def test_4k_frame_is_shrunk_keeping_aspect_ratio():
    assert fit_width(np.zeros((2160, 3840, 3), np.uint8), 1280).shape == (720, 1280, 3)


def test_small_frame_and_zero_limit_are_untouched():
    small = np.zeros((720, 960, 3), np.uint8)
    assert fit_width(small, 1280) is small
    big = np.zeros((2160, 3840, 3), np.uint8)
    assert fit_width(big, 0) is big
