'''Add a constant value (offset) to the image before quantizing it,
and subtract it after dequantizing (no color transform).'''

import numpy as np
import logging
import main
import importlib
import parser

default_quantizer = "deadzone"
default_offset = 0

# -O (not -x, that the spatial transforms use for --disable_subbands).
parser.parser_encode.add_argument("-a", "--quantizer", help=f"Quantizer (default: {default_quantizer})", default=default_quantizer)
parser.parser_encode.add_argument("-O", "--offset", type=int, help=f"Offset (default: {default_offset})", default=default_offset)

parser.parser_decode.add_argument("-a", "--quantizer", help=f"Quantizer (default: {default_quantizer})", default=default_quantizer)
parser.parser_decode.add_argument("-O", "--offset", type=int, help=f"Offset (default: {default_offset})", default=default_offset)

args = parser.parser.parse_known_args()[0]
Q = importlib.import_module(args.quantizer)

class CoDec(Q.CoDec):

    def __init__(self, args):
        logging.debug("trace")
        super().__init__(args)
        self.offset = args.offset

    def encode(self):
        logging.debug("trace")
        img = self.encode_read()
        img = img.astype(np.int16)
        img += self.offset
        k = self.quantize(img)
        logging.debug(f"k = {k}")
        if self.args.debug:
            if np.max(k) > 255:
                logging.warning(f"k[{np.unravel_index(np.argmax(k),k.shape)}]={np.max(k)}")
            if np.min(k) < 0:
                logging.warning(f"k[{np.unravel_index(np.argmin(k),k.shape)}]={np.min(k)}")
        # As in no_color_transform, the (possibly negative) indexes are
        # written as uint16 and read back as int16.
        k = k.astype(np.uint16)
        compressed_k = self.compress(k)
        output_size = self.encode_write(compressed_k)
        return output_size

    def decode(self):
        logging.debug("trace")
        compressed_k = self.decode_read()
        k = self.decompress(compressed_k)
        k = k.astype(np.int16)
        logging.debug(f"k.shape={k.shape}, k.type={k.dtype}")
        y = self.dequantize(k)
        y = y - self.offset
        logging.debug(f"y.shape={y.shape}, y.type={y.dtype}")
        if self.args.debug:
            if np.max(y) > 255:
                logging.warning(f"y[{np.unravel_index(np.argmax(y),y.shape)}]={np.max(y)}")
            if np.min(y) < 0:
                logging.warning(f"y[{np.unravel_index(np.argmin(y),y.shape)}]={np.min(y)}")
        y = np.clip(np.rint(y), 0, 255).astype(np.uint8)
        y = Q.denoiser.CoDec.filter(self, y)
        output_size = self.decode_write(y)
        return output_size

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
