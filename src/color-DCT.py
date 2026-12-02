'''Exploiting color (perceptual) redundancy with the DCT transform.'''

import numpy as np
import logging
import main
import importlib
import parser

from color_transforms.DCT import from_RGB # pip install "color_transforms @ git+https://github.com/vicente-gonzalez-ruiz/color_transforms"
from color_transforms.DCT import to_RGB

default_quantizer = "deadzone"

parser.parser_encode.add_argument("-a", "--quantizer", help=f"Quantizer (default: {default_quantizer})", default=default_quantizer)
parser.parser_decode.add_argument("-a", "--quantizer", help=f"Quantizer (default: {default_quantizer})", default=default_quantizer)

args = parser.parser.parse_known_args()[0]
Q = importlib.import_module(args.quantizer)

class CoDec(Q.CoDec):

    def __init__(self, args):
        logging.debug("trace")
        super().__init__(args)
        if args.quantizer == "deadzone":
            self.offset = np.array([0, 0, 0])
        else:
            self.offset = np.array([0, 128, 128])

    def encode(self):
        logging.debug("trace")
        img = self.check_RGB(self.encode_read(), self.args.original)#.astype(np.int16)

        #
        # This provides numerical stability during to the transform
        # because we will reduce the number of bits needed to
        # represent the coefficients. Notice that most image codecs
        # handle only positive integers.
        #
        img = img.astype(np.int16) #- 128
        #img = img.astype(np.uint8)
        logging.debug(f"Input to color-DCT with range [{np.min(img)}, {np.max(img)}]")

        #
        # Transform the image. Coefficients are floats ideally (for
        # the DCT) with mean 0.
        #
        # Round (instead of truncate) the coefficients to integers.
        coefs = np.rint(from_RGB(img)).astype(np.int16)
        for i in range(coefs.shape[2]):
             coefs[..., i] += self.offset[i]

        #
        # Quantize the coefficients. 
        #
        logging.debug(f"Input to quantizer with range [{np.min(coefs)}, {np.max(coefs)}]")
        k = self.quantize(coefs)
        
        #
        # The entropy codecs that we are using input input values in
        # Z^+. Depending on the quantizer, the quantization indexes
        # (always integers) can be positive or negative. Concretely:
        #
        # * Deadzone: output values in Z (and input values in Z).
        #
        # * LloydMax: output values in Z^+ (and input values in Z^+).
        #
        # * VQ: output values in Z^+ (and input vectors in Z^+^n).
        #
        #if (self.args.quantizer == "deadzone"):
        #    k = k.astype(np.int16)
        #    k += 16384
        #    k = k.astype(np.uint16)
        k = k.astype(np.uint16)

        #
        # Compress and write to disk the quantized indexes. Remember
        # that the entropy codecs require positive values at the
        # input.
        #
        logging.debug(f"Input to entropy compressor with range [{np.min(k)}, {np.max(k)}]")
        compressed_k = self.compress(k)
        output_size = self.encode_write(compressed_k)
        return output_size

    def decode(self):
        logging.debug("trace")
        #
        # Read and decompress the quantized indexes.
        #
        compressed_k = self.decode_read()
        k = self.decompress(compressed_k)

        #
        # If the quantized indexes were shifted, let's restore the
        # original values.
        #
        #k = k.astype(np.int16)
        #if (self.args.quantizer == "deadzone"):
        #    k -= 16384
            
        #k = k.astype(np.int16)
        #k -= 128
        #k = self.read()
        #k -= 32768
        #print("------------->", k.dtype, np.max(k), np.min(k))

        #
        # Dequantize the indexes.
        #
        logging.debug(f"Input to dequantizer with range [{np.min(k)}, {np.max(k)}]")
        # Keep the dequantized coefficients (and the inverse transform)
        # in float: to_RGB() returns an array of the same type as its
        # input, and with int16 the reconstruction was truncated.
        # The indexes were written as uint16 (the negative ones of
        # deadzone in two's complement): restore their sign first.
        k = k.astype(np.uint16).view(np.int16)
        coefs = self.dequantize(k).astype(np.float32)
        for i in range(coefs.shape[2]):
             coefs[..., i] -= self.offset[i]

        #
        # Inverse transform.
        #
        #y_128 = to_RGB(YCoCg_y.astype(np.int16))
        #YCrCb_y = YCrCb_y.astype(np.uint8)
        logging.debug(f"Input to inverse color-DCT with range [{np.min(coefs)}, {np.max(coefs)}]")
        y = to_RGB(coefs)

        #
        # Reverse the pixels shift.
        #
        #y = y + 128
        

        #
        # Write the image.
        #
        logging.debug(f"Input to entropy decoder with range [{np.min(y)}, {np.max(y)}]")
        y = np.clip(np.rint(y), 0, 255).astype(np.uint8)
        y = Q.denoiser.CoDec.filter(self, y)
        output_size = self.decode_write(y)
        return output_size

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
