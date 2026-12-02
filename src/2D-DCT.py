'''Exploiting spatial redundancy with the 2D Discrete Cosine Transform of constant block size.'''

import io
#from skimage import io as skimage_io # pip install scikit-image
import numpy as np
#import pywt # pip install pywavelets
import os
import logging
import main
import parser
import importlib
import struct

#from DWT import color_dyadic_DWT as DWT
from DCT2D.block_DCT import analyze_image as space_analyze # pip install "DCT2D @ git+https://github.com/vicente-gonzalez-ruiz/DCT2D"
from DCT2D.block_DCT import synthesize_image as space_synthesize
from DCT2D.block_DCT import get_subbands
from DCT2D.block_DCT import get_blocks

import color_transform_functions # from_RGB() and to_RGB() depend on -t

from information_theory import distortion # pip install "information_theory @ git+https://github.com/vicente-gonzalez-ruiz/information_theory"

import cv2

default_block_size = 8
default_CT = "YCoCg"
perceptual_quantization = False
disable_subbands = False

#_parser, parser_encode, parser_decode = parser.create_parser(description=__doc__)

parser.parser_encode.add_argument("-B", "--block_size_DCT", type=parser.int_or_str, help=f"Block size (default: {default_block_size})", default=default_block_size)
parser.parser_encode.add_argument("-t", "--color_transform", type=parser.int_or_str, help=f"Color transform (default: \"{default_CT}\")", default=default_CT)
parser.parser_encode.add_argument("-p", "--perceptual_quantization", action='store_true', help=f"Use perceptual quantization (default: \"{perceptual_quantization}\")", default=perceptual_quantization)
parser.parser_encode.add_argument("-L", "--Lambda", type=parser.int_or_str, help="Relative weight between the rate and the distortion. If provided (float), the block size is RD-optimized between {2**i; i=1,2,3,4,5,6,7}. For example, if Lambda=1.0, then the rate and the distortion have the same weight.")
parser.parser_encode.add_argument("-x", "--disable_subbands", action='store_true', help=f"Disable the coefficients reordering in subbands (default: \"{disable_subbands}\")", default=disable_subbands)

parser.parser_decode.add_argument("-B", "--block_size_DCT", type=parser.int_or_str, help=f"Block size (default: {default_block_size})", default=default_block_size)
parser.parser_decode.add_argument("-t", "--color_transform", type=parser.int_or_str, help=f"Color transform (default: \"{default_CT}\")", default=default_CT)
parser.parser_decode.add_argument("-p", "--perceptual_quantization", action='store_true', help=f"Use perceptual dequantization (default: \"{perceptual_quantization}\")", default=perceptual_quantization)
parser.parser_decode.add_argument("-x", "--disable_subbands", action='store_true', help=f"Disable the coefficients reordering in subbands (default: \"{disable_subbands}\")", default=disable_subbands)

args = parser.parser.parse_known_args()[0]
#try:
#    print("-> Denoising filter =", args.filter) # Don't delete this !
#    denoiser = importlib.import_module(args.filter)
#except AttributeError:
#    # Remember that the filter is only active when decoding, and the import
#    denoiser = importlib.import_module("no_filter")
CT = importlib.import_module(args.color_transform)
# Color transform selected with -t (before, YCoCg was always used).
from_RGB, to_RGB = color_transform_functions.get(args.color_transform, CT)

class CoDec(CT.CoDec):

    def __init__(self, args):
        logging.debug("trace")
        super().__init__(args)
        self.block_size = args.block_size_DCT
        logging.debug(f"block_size = {self.block_size}")
        if args.perceptual_quantization:
            # See http://www.jatit.org/volumes/Vol70No3/24Vol70No3.pdf
            # Luma
            self.Y_QSSs = np.array([[16, 11, 10, 16, 24, 40, 51, 61], 
                                        [12, 12, 14, 19, 26, 58, 60, 55],
                                        [14, 13, 16, 24, 40, 57, 69, 56],
                                        [14, 17, 22, 29, 51, 87, 80, 62],
                                        [18, 22, 37, 56, 68, 109, 103, 77],
                                        [24, 35, 55, 64, 81, 104, 113, 92],
                                        [49, 64, 78, 87, 103, 121, 120, 101],
                                        [72, 92, 95, 98, 112, 100, 103, 99]])
            # Chroma
            self.C_QSSs = np.array([[17, 18, 24, 47, 99, 99, 99, 99], 
                                        [18, 21, 26, 66, 99, 99, 99, 99],
                                        [24, 26, 56, 99, 99, 99, 99, 99],
                                        [47, 66, 99, 99, 99, 99, 99, 99],
                                        [99, 99, 99, 99, 99, 99, 99, 99],
                                        [99, 99, 99, 99, 99, 99, 99, 99],
                                        [99, 99, 99, 99, 99, 99, 99, 99],
                                        [99, 99, 99, 99, 99, 99, 99, 99]])
            self.C_QSSs_8x8 = self.C_QSSs.astype(np.uint8)
            self.Y_QSSs_8x8 = self.Y_QSSs.astype(np.uint8)
            self.resize_perceptual_tables()
            #self.quantize_DCT = self.perceptual_quantize_decom
            #self.dequantize_DCT = self.perceptual_dequantize_decom
        else:
            pass
            #self.quantize_DCT = self.quantize_decom
            #self.dequantize_DCT = self.dequantize_decom

        if self.encoding:
            if args.Lambda is not None:
                if not args.perceptual_quantization:
                    self.Lambda = float(args.Lambda)
                    logging.info("optimizing the block size")
                    self.optimize_block_size()
                    logging.info(f"optimal block_size={self.block_size}")
                else:
                    logging.warning("sorry, perceptual quantization is only available for block_size=8")
        if args.quantizer == "deadzone":
            self.offset = 128 # Ojo con esto
        else:
            self.offset = 0

    def resize_perceptual_tables(self):
        '''Adapts the 8x8 JPEG tables of the perceptual quantization
        to the current block size.'''
        if (self.block_size < 8):
            inter=cv2.INTER_AREA
        else:
            inter=cv2.INTER_LINEAR
        self.C_QSSs = cv2.resize(self.C_QSSs_8x8, (self.block_size,self.block_size), interpolation=inter)
        self.Y_QSSs = cv2.resize(self.Y_QSSs_8x8, (self.block_size,self.block_size), interpolation=inter)

    def pad_and_center_to_multiple_of_block_size(self, img):
        """
        Pads a 3D NumPy array (RGB image) to the next multiple of a given
        block size in both dimensions, centering the input image in the padded image.

        Parameters:
            img (numpy.ndarray): The input 3D image (height x width x channels).

        Returns:
            numpy.ndarray: The padded 3D image with dimensions as multiples of the block size.
        """
        logging.debug("trace")
        if img.ndim != 3:
            raise ValueError("Input image must be a 3D array (height, width, channels).")

        # Save original shape for later use in removing padding
        self.original_shape = img.shape

        height, width, channels = img.shape

        # Calculate the target dimensions (next multiples of the block size)
        target_height = (height + self.block_size - 1) // self.block_size * self.block_size
        target_width = (width + self.block_size - 1) // self.block_size * self.block_size

        # Calculate padding amounts
        pad_height = target_height - height
        pad_width = target_width - width

        # Distribute the padding equally on both sides (add extra to bottom/right if odd)
        pad_top = pad_height // 2
        pad_bottom = pad_height - pad_top
        pad_left = pad_width // 2
        pad_right = pad_width - pad_left

        # Pad the image with zeros (constant value of 0 for RGB)
        padded_img = np.pad(
            img,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),  # No padding for channels
            mode='constant',
            constant_values=0
        )

        return padded_img

    def remove_padding(self, padded_img):
        """
        Removes the padding from a padded 3D image, returning the original centered image.

        Parameters:
            padded_img (numpy.ndarray): The padded 3D image (height x width x channels).

        Returns:
            numpy.ndarray: The original 3D image with padding removed.
        """
        logging.debug("trace")
        if padded_img.ndim != 3:
            raise ValueError("Padded image must be a 3D array (height, width, channels).")

        if self.original_shape is None:
            raise ValueError("Original shape is not set. Pad the image first.")

        original_height, original_width, _  = self.original_shape
        padded_height, padded_width, _ = padded_img.shape

        # Calculate the padding amounts
        pad_height = padded_height - original_height
        pad_width = padded_width - original_width

        # Calculate the slices to extract the original image
        pad_top = pad_height // 2
        pad_left = pad_width // 2

        # Slice to remove padding and recover the original image
        unpadded_img = padded_img[
            pad_top:pad_top + original_height,
            pad_left:pad_left + original_width,
            :
        ]

        return unpadded_img

    def encode_fn(self, in_fn, out_fn):
        logging.debug("trace")
        logging.debug(f"in_fn = {in_fn}")
        logging.debug(f"out_fn = {out_fn}")
        
        #
        # Read the image.
        #
        img = self.check_RGB(self.encode_read_fn(in_fn), in_fn).astype(np.float32)

        #
        # Images must have a size multiple of 8.
        #
        self.original_shape = img.shape
        padded_img = self.pad_and_center_to_multiple_of_block_size(img)
        if padded_img.shape != img.shape:
            logging.debug(f"Padding image from dimensions {img.shape} to new dimensions: {padded_img.shape}")
        # Original shape and block size. Before, only the shape was
        # stored, and the block size selected by -L (or by -B) had to
        # be given again to the decoder with -B.
        with open(f"{out_fn}_shape.bin", "wb") as file:
            file.write(struct.pack("iiii", *self.original_shape, self.block_size))
        img = padded_img

        #
        # Provides numerical stability to the DCT.
        #
        img -= self.offset
        logging.debug(f"Input to color-DCT with range [{np.min(img)}, {np.max(img)}]")

        #
        # Color transform.
        #
        CT_img = from_RGB(img)

        #
        # Spatial transform (DCT).
        #
        DCT_img = space_analyze(CT_img, self.block_size, self.block_size)

        # Esto no hace falta aquí ##########################
        subband_y_size = int(img.shape[0]/self.block_size)
        subband_x_size = int(img.shape[1]/self.block_size)
        logging.debug(f"subbband_y_size={subband_y_size}, subband_x_size={subband_x_size}")

        #
        # Perceptual quantization.
        #
        if args.perceptual_quantization:
            logging.debug(f"Using perceptual quantization with block_size = {self.block_size}")
            blocks_in_y = int(img.shape[0]/self.block_size)
            blocks_in_x = int(img.shape[1]/self.block_size)
            for by in range(blocks_in_y):
                for bx in range(blocks_in_x):
                    block = DCT_img[by*self.block_size:(by+1)*self.block_size,
                                    bx*self.block_size:(bx+1)*self.block_size,
                                    :]
                    block[..., 0] /= (self.Y_QSSs/self.Y_QSSs.min())
                    block[..., 1] /= (self.C_QSSs/self.C_QSSs.min())
                    block[..., 2] /= (self.C_QSSs/self.C_QSSs.min())
                    DCT_img[by*self.block_size:(by+1)*self.block_size,
                            bx*self.block_size:(bx+1)*self.block_size,
                            :] = block

        #
        # Coefficients reordering in subbands. Improves entropy
        # coding.
        #
        if args.disable_subbands:
            decom_img = DCT_img
        else:
            decom_img = get_subbands(DCT_img, self.block_size, self.block_size)

        #
        # Quantization.
        #
        #decom_k = self.quantize_DCT(decom_img)
        #print("----------------->", self.QSS)
        decom_k = self.quantize_decom(decom_img, out_fn)

        #
        # Make the quantization indexes positive.
        #
        decom_k += self.offset
        logging.debug(f"decom_k[{np.unravel_index(np.argmax(decom_k),decom_k.shape)}]={np.max(decom_k)}")
        logging.debug(f"decom_k[{np.unravel_index(np.argmin(decom_k),decom_k.shape)}]={np.min(decom_k)}")
        if self.args.debug:
            if np.max(decom_k) > 255:
                logging.warning(f"decom_k[{np.unravel_index(np.argmax(decom_k),decom_k.shape)}]={np.max(decom_k)}")
            if np.min(decom_k) < 0:
                logging.warning(f"decom_k[{np.unravel_index(np.argmin(decom_k),decom_k.shape)}]={np.min(decom_k)}")
        #decom_k[0:subband_y_size, 0:subband_x_size, 0] -= 128

        #
        # Compress in memory.
        #
        decom_k = self.shift_to_unsigned(decom_k, np.uint8, out_fn)
        #print("----------_", decom_k, decom_k.shape)
        #decom_k = np.clip(decom_k, 0, 255).astype(np.uint8)
        decom_k = self.compress(decom_k)

        #
        # Write the code-stream.
        #
        output_size = self.encode_write_fn(decom_k, out_fn)
        #self.BPP = (self.total_output_size*8)/(img.shape[0]*img.shape[1])
        #return rate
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
        logging.debug(f"in_fn = {in_fn}")
        logging.debug(f"out_fn = {out_fn}")

        #
        # Read the code-stream.
        #
        decom_k = self.decode_read_fn(in_fn)
        with open(f"{in_fn}_shape.bin", "rb") as file:
            header = file.read()
        self.original_shape = struct.unpack("iii", header[:12])
        if len(header) >= 16:
            # Block size used by the encoder (the code-streams of
            # previous versions do not store it: -B is used).
            block_size = struct.unpack("i", header[12:16])[0]
            if block_size != self.block_size:
                logging.info(f"Using the block size of the code-stream ({block_size}) instead of -B {self.block_size}")
                self.block_size = block_size
                if self.args.perceptual_quantization:
                    self.resize_perceptual_tables()

        #
        # Decompress the indexes.
        #
        decom_k = self.decompress(decom_k)
        logging.debug(f"original_shape={self.original_shape}, current_shape={decom_k.shape}")

        #
        # Restore original range of the quantization indexes.
        #
        decom_k = decom_k.astype(np.int32) - self.index_shift(in_fn)
        #print("----------_", decom_k, decom_k.shape)
        #subband_y_size = int(decom_k.shape[0]/self.block_size)
        #subband_x_size = int(decom_k.shape[1]/self.block_size)
        decom_k -= self.offset

        #
        # Dequantize the indexes to generate the coefficients (by
        # subbands).
        #
        #decom_k[0:subband_y_size, 0:subband_x_size, 0] += 128
        #decom_y = self.dequantize_DCT(decom_k)
        decom_y = self.dequantize_decom(decom_k, in_fn)
        
        #print(decom_y, decom_y.shape)
        if args.disable_subbands:
            DCT_y = decom_y
        else:
            DCT_y = get_blocks(decom_y, self.block_size, self.block_size)

        #
        # Perceptual de-quantization.
        #
        if args.perceptual_quantization:
            logging.debug(f"Using perceptual de-quantization with block_size = {self.block_size}")
            blocks_in_y = int(DCT_y.shape[0]/self.block_size)
            blocks_in_x = int(DCT_y.shape[1]/self.block_size)
            for by in range(blocks_in_y):
                for bx in range(blocks_in_x):
                    block = DCT_y[by*self.block_size:(by+1)*self.block_size,
                                  bx*self.block_size:(bx+1)*self.block_size,
                                  :].astype(np.float32)
                    block[..., 0] *= (self.Y_QSSs/self.Y_QSSs.min())
                    block[..., 1] *= (self.C_QSSs/self.C_QSSs.min())
                    block[..., 2] *= (self.C_QSSs/self.C_QSSs.min())
                    DCT_y[by*self.block_size:(by+1)*self.block_size,
                          bx*self.block_size:(bx+1)*self.block_size,
                          :] = block

        #
        # Inverse spatial transform.
        #
        CT_y = space_synthesize(DCT_y, self.block_size, self.block_size)
        #
        # Restore the original size of the image.
        #
        CT_y = self.remove_padding(CT_y)

        #
        # Restore the RGB domain.
        #
        y = to_RGB(CT_y)

        #
        # Restore the original range of values.
        #
        y += self.offset
        if self.args.debug:
            if np.max(y) > 255:
                logging.warning(f"y[{np.unravel_index(np.argmax(y),y.shape)}]={np.max(y)}")
            if np.min(y) < 0:
                logging.warning(f"y[{np.unravel_index(np.argmin(y),y.shape)}]={np.min(y)}")

        y = CT.CoDec.filter(self, y)

        #
        # Write the image.
        #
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

    def quantize_decom(self, decom, fn="/tmp/encoded"):
        '''Quantize the coefficients. fn is the prefix of the files
        used by the quantizer (for example, the codebook).'''
        logging.debug("trace")
        decom_k = self.quantize_fn(decom, fn)
        return decom_k

    def dequantize_decom(self, decom_k, fn="/tmp/encoded"):
        logging.debug("trace")
        decom_y = self.dequantize_fn(decom_k, fn)
        return decom_y
    
    def perceptual_quantize_decom(self, decom):
        logging.debug("trace")
        logging.debug(f"Using perceptual quantization with block_size = {self.block_size}")
        subbands_in_y = self.block_size
        subbands_in_x = self.block_size
        subband_y_size = int(decom.shape[0]/self.block_size)
        subband_x_size = int(decom.shape[1]/self.block_size)
        #decom_k = np.empty_like(decom, dtype=np.int16)
        decom_k = decom
        for sb_y in range(subbands_in_y):
            for sb_x in range(subbands_in_x):
                subband = decom[sb_y*subband_y_size:(sb_y+1)*subband_y_size,
                                sb_x*subband_x_size:(sb_x+1)*subband_x_size,
                                :]
                subband_k = np.empty_like(subband, dtype=np.int16)
                self.QSS *= (self.Y_QSSs[sb_y,sb_x]/121)
                subband_k[..., 0] = self.quantize(subband[..., 0])
                self.QSS *= (self.C_QSSs[sb_y,sb_x]/99)
                subband_k[..., 1] = self.quantize(subband[..., 1])
                subband_k[..., 2] = self.quantize(subband[..., 2])
                decom_k[sb_y*subband_y_size:(sb_y+1)*subband_y_size,
                        sb_x*subband_x_size:(sb_x+1)*subband_x_size,
                        :] = subband_k
        return decom_k

    def perceptual_dequantize_decom(self, decom_k):
        logging.debug("trace")
        logging.debug(f"Using perceptual dequantization with block_size = {self.block_size}")
        subbands_in_y = self.block_size
        subbands_in_x = self.block_size
        subband_y_size = int(decom_k.shape[0]/self.block_size)
        subband_x_size = int(decom_k.shape[1]/self.block_size)
        #decom_y = np.empty_like(decom_k, dtype=np.int16)
        decom_y = decom_k
        for sb_y in range(subbands_in_y):
            for sb_x in range(subbands_in_x):
                subband_k = decom_k[sb_y*subband_y_size:(sb_y+1)*subband_y_size,
                                    sb_x*subband_x_size:(sb_x+1)*subband_x_size,
                                    :]
                subband_y = np.empty_like(subband_k, dtype=np.int16)
                self.QSS *= (self.Y_QSSs[sb_y,sb_x]/121)
                subband_y[..., 0] = self.dequantize(subband_k[..., 0])
                self.QSS *= (self.C_QSSs[sb_y,sb_x]/99)
                subband_y[..., 1] = self.dequantize(subband_k[..., 1])
                subband_y[..., 2] = self.dequantize(subband_k[..., 2])
                decom_k[sb_y*subband_y_size:(sb_y+1)*subband_y_size,
                        sb_x*subband_x_size:(sb_x+1)*subband_x_size,
                        :] = subband_y
        return decom_y

    def optimize_block_size(self):
        '''Selects the block size (between 2 and 128) that minimizes
        J = R + Lambda*D, where R is the rate (bits/pixel) of the
        quantization indexes and D the RMSE of the reconstruction. The
        selected block size is stored in the code-stream (see
        encode_fn()). Before, the image was not padded (the block sizes
        that do not divide the size of the image crashed), R was
        measured in bytes (so Lambda depended on the size of the image)
        and D was computed between the original image shifted by -128
        and the reconstruction (not shifted).'''
        logging.debug("trace")
        min_J = None
        original = self.check_RGB(self.encode_read(), self.args.original).astype(np.float32)
        height, width, _ = original.shape
        best_block_size = self.block_size
        for block_size in [2**i for i in range(1, 8)]:
            self.block_size = block_size
            img = self.pad_and_center_to_multiple_of_block_size(original)
            img = img - self.offset
            CT_img = from_RGB(img)
            DCT_img = space_analyze(CT_img, block_size, block_size)
            decom_img = get_subbands(DCT_img, block_size, block_size)
            decom_k = self.quantize_decom(decom_img)
            decom_k += self.offset
            decom_k_bytes = self.compress(self.shift_to_unsigned(decom_k))
            decom_k_bytes.seek(0)
            rate = len(decom_k_bytes.read())*8/(height*width)
            decom_k -= self.offset
            decom_y = self.dequantize_decom(decom_k)
            DCT_y = get_blocks(decom_y, block_size, block_size)
            CT_y = space_synthesize(DCT_y, block_size, block_size)
            y = to_RGB(CT_y)
            y += self.offset
            self.original_shape = original.shape
            y = self.remove_padding(y)
            y = np.clip(np.rint(y), 0, 255).astype(np.uint8)
            RMSE = distortion.RMSE(original, y)
            J = rate + self.Lambda*RMSE
            logging.info(f"block_size={block_size}: R={rate:.3f} bits/pixel, D={RMSE:.3f}, J={J:.3f}")
            if min_J is None or J < min_J:
                min_J = J
                best_block_size = block_size
        self.block_size = best_block_size

if __name__ == "__main__":
    #parser.description = __doc__
    #parser.parser.description = __doc__
    #parser.description = "Descripción"
    main.main(parser.parser, logging, CoDec)
    #main.main(_parser, logging, CoDec)
