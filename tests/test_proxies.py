import subprocess
from pathlib import Path

import numpy as np

from videobrowser import proxies
from videobrowser.decode import FrameDecoder
from videobrowser.probe import probe


def test_a_proxy_is_small_local_and_read_instead_of_the_original(tmp_path: Path):
    src = tmp_path / "cards" / "GX010001.MP4"
    src.parent.mkdir()
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=1280x720:d=3:r=25",
         "-pix_fmt", "yuv420p", str(src)],
        check=True,
    )
    info = probe(src)
    folder = tmp_path / "out" / proxies.FOLDER
    proxies.use(folder)
    try:
        assert proxies.proxy_for(src) == src  # none made yet
        made = proxies.make(src, info, folder)
        assert made is not None and made.parent == folder
        small = probe(made)
        assert (small.width, small.height) == (640, 360) and abs(small.duration - info.duration) < 0.1
        assert proxies.proxy_for(src) == made
        assert proxies.make(src, info, folder) == made  # made once
        with FrameDecoder(src, info, fps=1, max_side=320) as dec:
            assert dec.path == made
            frames = list(dec.frames())
        assert [f.t for f in frames[:3]] == [0.0, 1.0, 2.0] and frames[0].image.shape == (180, 320, 3)
        proxies.use(None)
        with FrameDecoder(src, info, fps=1, max_side=320) as dec:
            original = list(dec.frames())
        assert dec.path == src
        assert np.abs(original[1].image.astype(int) - frames[1].image.astype(int)).mean() < 12
    finally:
        proxies.use(None)
    # Two files of one name in two folders get two proxies.
    assert proxies.name_for(r"\nas\a\GX010001.MP4") != proxies.name_for(r"\nas\b\GX010001.MP4")
    assert proxies.scale_filter(2160, 3840) == "scale=-2:640"
