'''Entropy Encoding of images using PNG (Portable Network Graphics). '''

import io
from skimage import io as skimage_io # pip install scikit-image
import imageio.v3 as iio
import logging
import numpy as np
import cv2 as cv # pip install opencv-python
import parser
import main
import entropy_image_coding as EIC
#import png

COMPRESSION_LEVEL = 9
class CoDec(EIC.CoDec):
    def __init__(self, args):
        logging.debug(f"trace args={args}")
        super().__init__(args)
        self.file_extension = ".png"

    def compress_fn(self, img, fn):
        logging.debug(f"trace img={img}")
        logging.debug(f"trace fn={fn}")
        logging.debug(f"Input to io.BytesIO() witn range [{np.min(img)}, {np.max(img)}]")
        assert (img.dtype == np.uint8) or (img.dtype == np.uint16), f"current type = {img.dtype}"
        compressed_img = io.BytesIO()
        if img.dtype == np.uint16 and img.ndim == 3:
            # Pillow cannot write (nor read) 16-bit color PNG images.
            if img.shape[2] == 3:
                img = cv.cvtColor(img, cv.COLOR_RGB2BGR)
            elif img.shape[2] == 4:
                img = cv.cvtColor(img, cv.COLOR_RGBA2BGRA)
            ok, buf = cv.imencode(".png", img, [cv.IMWRITE_PNG_COMPRESSION, COMPRESSION_LEVEL])
            assert ok, "cv.imencode() failed"
            compressed_img.write(buf.tobytes())
        else:
            # https://imageio.readthedocs.io/en/stable/examples.html#writing-to-bytes-encoding
            iio.imwrite(compressed_img, img, plugin="pillow", extension=".png", compress_level=COMPRESSION_LEVEL)
        return compressed_img

    def compress(self, img, fn="/tmp/encoded"):
        return self.compress_fn(img, fn)

    # pip install imageio-freeimage (not necessary now)
    def decompress_fn(self, compressed_img, fn):
        logging.debug(f"trace compressed_img={compressed_img[10]}")
        logging.debug(f"trace fn={fn}")
        # IHDR: bit depth at byte 24, color type (2=RGB, 6=RGBA) at byte 25.
        if compressed_img[24] == 16 and compressed_img[25] in (2, 6):
            img = cv.imdecode(np.frombuffer(compressed_img, np.uint8), cv.IMREAD_UNCHANGED)
            if img.shape[2] == 3:
                img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
            else:
                img = cv.cvtColor(img, cv.COLOR_BGRA2RGBA)
        else:
            compressed_img = io.BytesIO(compressed_img)
            img = skimage_io.imread(fname=compressed_img)
        logging.debug(f"Output from skimage_io.imread() witn range [{np.min(img)}, {np.max(img)}]")
        logging.debug(f"img.dtype={img.dtype}")
        return img

    def decompress(self, compressed_img, fn="/tmp/encoded"):
        return self.decompress_fn(compressed_img, fn)

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
