'''Fake entropy coding using Portable aNy Map (PNM). '''

import io
import netpbmfile
import main
import logging
import numpy as np
import cv2 as cv
import entropy_image_coding as EIC
import parser

class CoDec(EIC.CoDec):

    def __init__(self, args):
        logging.debug(f"trace args={args}")
        super().__init__(args)
        self.file_extension = ".pnm"

    def compress(self, img):
        logging.debug(f"trace img={img}")
        logging.debug(f"img.dtype={img.dtype}")
        assert (img.dtype == np.uint8) or (img.dtype == np.uint16), f"current type = {img.dtype}"
        compressed_img = io.BytesIO()
        # With uint16 the maximum value is always 65535: before,
        # netpbmfile used the maximum of the data, and an uint16 image
        # with values <= 255 was read back as uint8.
        maxval = 65535 if img.dtype == np.uint16 else 255
        netpbmfile.imwrite(compressed_img, img, maxval=maxval)  # It is not allowed to use netpbmfile.imwrite(file=compressed_img, data=img)
        return compressed_img

    def decompress(self, compressed_img):
        logging.debug(f"trace compressed_img={compressed_img}")
        compressed_img = io.BytesIO(compressed_img)
        img = netpbmfile.imread(compressed_img)
        # PNM stores 16-bit samples in big-endian (">u2"): return them
        # in the native byte order, as the rest of codecs.
        img = img.astype(img.dtype.newbyteorder("="))
        logging.debug(f"img.dtype={img.dtype}")
        return img

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
