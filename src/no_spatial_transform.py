'''No spatial transform.'''

import io
import numpy as np
import os
import logging
import main
import parser
import importlib
import struct
import color_transform_functions # from_RGB() and to_RGB() depend on -t


default_CT = "YCoCg"

parser.parser_encode.add_argument("-t", "--color_transform", type=parser.int_or_str, help=f"Color transform (default: \"{default_CT}\")", default=default_CT)

parser.parser_decode.add_argument("-t", "--color_transform", type=parser.int_or_str, help=f"Color transform (default: \"{default_CT}\")", default=default_CT)

args = parser.parser.parse_known_args()[0]
CT = importlib.import_module(args.color_transform)
# Color transform selected with -t (before, YCoCg was always used).
from_RGB, to_RGB = color_transform_functions.get(args.color_transform, CT)

class CoDec(CT.CoDec):

    def __init__(self, args):
        logging.debug("trace")
        super().__init__(args)
        if args.quantizer == "deadzone":
            self.offset = 128 # Ojo con esto
        else:
            self.offset = 0

    def encode_fn(self, in_fn, out_fn):
        logging.debug("trace")
        img = self.check_RGB(self.encode_read_fn(in_fn), in_fn).astype(np.int32)

        #
        # Provides numperical stability to the DCT.
        #
        #img -= self.offset
        logging.debug(f"Input to color-DCT with range [{np.min(img)}, {np.max(img)}]")
        #print(f"{np.min(img)}, {np.max(img)}")

        CT_img = from_RGB(img)
        #print(f"{CT_img.dtype} {np.min(CT_img)}, {np.max(CT_img)}")
        k = self.quantize_fn(CT_img, out_fn)#.astype(np.uint8)
        k += self.offset
        k = self.shift_to_unsigned(k, np.uint8, out_fn)
        logging.debug(f"{k.dtype} {np.min(k)}, {np.max(k)}")
        compressed_k = self.compress(k)
        output_size = self.encode_write_fn(compressed_k, out_fn)
        return output_size

    def encode(self, in_fn=None, out_fn=None):
        # By default, -o and -e.
        if in_fn is None:
            in_fn = self.args.original
        if out_fn is None:
            out_fn = self.args.encoded
        return self.encode_fn(in_fn, out_fn)

    def decode_fn(self, in_fn, out_fn):
        logging.debug("trace")
        compressed_k = self.decode_read_fn(in_fn)
        # The indexes are read as unsigned integers: convert them to
        # signed integers before removing the offset.
        k = self.decompress(compressed_k).astype(np.int32) - self.index_shift(in_fn)
        k -= self.offset
        CT_y = self.dequantize_fn(k, in_fn)
        y = to_RGB(CT_y)
        y = CT.CoDec.filter(self, y)
        y = np.clip(np.rint(y), 0, 255).astype(np.uint8)
        output_size = self.decode_write_fn(y, out_fn)
        return output_size

    def decode(self, in_fn=None, out_fn=None):
        # By default, -e and -d.
        if in_fn is None:
            in_fn = self.args.encoded
        if out_fn is None:
            out_fn = self.args.decoded
        return self.decode_fn(in_fn, out_fn)

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
