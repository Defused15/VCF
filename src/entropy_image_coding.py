'''Shared code among the entropy image codecs.'''

import os
import io
from skimage import io as skimage_io # pip install scikit-image
from PIL import Image # pip install 
import numpy as np
import logging
import subprocess
import cv2 as cv # pip install opencv-python
import main
import urllib.parse
import urllib.request
import math
import parser

# Default IO images
#ENCODE_INPUT = "http://www.hpca.ual.es/~vruiz/images/lena.png"
ORIGINAL = "/tmp/original.png"
ENCODED = "/tmp/encoded" # File extension decided in run-time
#DECODE_INPUT = ENCODE_OUTPUT
DECODED = "/tmp/decoded.png"

# Encoder parser
parser.parser_encode.add_argument("-o", "--original", type=parser.int_or_str, help=f"Input image (default: {ORIGINAL})", default=ORIGINAL)
parser.parser_encode.add_argument("-e", "--encoded", type=parser.int_or_str, help=f"Output image (default: {ENCODED})", default=f"{ENCODED}")

# Decoder parser
parser.parser_decode.add_argument("-e", "--encoded", type=parser.int_or_str, help=f"Input code-stream (default: {ENCODED})", default=f"{ENCODED}")
parser.parser_decode.add_argument("-d", "--decoded", type=parser.int_or_str, help=f"Output image (default: {DECODED})", default=f"{DECODED}")    

def dense_symbols(img):
    '''Maps the samples of <img> (uint8 or uint16) to a dense alphabet
    0..N-1, where N is the number of different values. Returns the
    symbols (a flat list), N, and a header (bytes) with the type of <img>
    and the table of values, that read_dense_symbols_header() reads.
    Used by the context-based codecs (CBAHC, CBAAC), whose alphabet
    was limited to 8 bits, although the spatial and color transforms
    generate 16-bit indexes.'''
    if img.dtype not in (np.uint8, np.uint16):
        if img.size and (np.min(img) < 0 or np.max(img) > 65535):
            raise ValueError(f"Only 8 and 16-bit unsigned samples can be coded (range [{np.min(img)}, {np.max(img)}])")
        img = img.astype(np.uint16)
    values, symbols = np.unique(img.reshape(-1), return_inverse=True)
    header = (np.array([8 if img.dtype == np.uint8 else 16, len(values)], dtype=np.uint32).tobytes()
              + values.astype(np.uint16).tobytes())
    return symbols.reshape(-1).tolist(), len(values), header

def read_dense_symbols_header(f):
    '''Reads (from the file-like object <f>) the header written by
    dense_symbols(). Returns the table of values (as a NumPy array of
    the original type).'''
    bits, N = (int(x) for x in np.frombuffer(f.read(8), dtype=np.uint32))
    if bits not in (8, 16):
        raise ValueError(f"Corrupt code-stream: invalid sample size ({bits} bits)")
    values = np.frombuffer(f.read(2 * N), dtype=np.uint16)
    if len(values) != N:
        raise ValueError("Corrupt code-stream: truncated table of symbols")
    return values.astype(np.uint8 if bits == 8 else np.uint16)

class CoDec:
    
    def __init__(self, args):
        logging.debug(f"trace args={args}")
        self.args = args
        if args.subparser_name == "encode":
            self.encoding = True
        else:
            self.encoding = False
        logging.debug(f"self.encoding = {self.encoding}")
        self.total_input_size = 0
        self.total_output_size = 0

    def __del__(self):
        logging.info(f"Input bytes = {self.total_input_size}")
        logging.info(f"Output bytes = {self.total_output_size}")

    def bye(self):
        logging.debug("trace")

    def check_RGB(self, img, fn=""):
        '''The color transforms (and the spatial transforms, that use
        them) only work with RGB images (3 components). Before, a
        grayscale image made them fail with errors such as "too many
        indices for array", and an RGBA image was accepted but its alpha
        channel was corrupted (or silently dropped) without any
        warning. An RGBA image whose alpha is completely opaque is
        converted to RGB (with a warning); any other image that is not
        RGB is rejected with a clear error. 16-bit images are also
        rejected: the transforms reconstruct 8-bit images (the samples
        were clipped to 255 and the distortion was computed against the
        16-bit original).'''
        if img.dtype != np.uint8:
            raise ValueError(f"{fn}: the color and spatial transforms only support 8-bit images, but this one is {img.dtype}. Convert it to 8 bits first (for example, with ffmpeg -pix_fmt rgb24)")
        if img.ndim == 3 and img.shape[2] == 3:
            return img
        if img.ndim == 3 and img.shape[2] == 4:
            alpha = img[..., 3]
            opaque = np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else 1.0
            if np.all(alpha == opaque):
                logging.warning(f"{fn}: the alpha channel is opaque, it has been discarded (the decoded image will be RGB)")
                return img[..., :3]
            raise ValueError(f"{fn}: the color and spatial transforms only support RGB images, and this one has transparency (RGBA). Remove the alpha channel first.")
        raise ValueError(f"{fn}: the color and spatial transforms only support RGB images, but the image has shape {img.shape} (grayscale?). Use an RGB image, or no_color_transform.py for grayscale images.")

    def shift_to_unsigned(self, x, dtype=np.uint8, fn=None):
        '''Converts the quantization indexes <x> of the code-stream <fn>,
        already shifted with the fixed offset of the transform (for
        example, +128 for deadzone), to an unsigned type (see
        to_unsigned()). Before, the indexes that were still negative
        (for example, with a small -q, AC coefficients < -128*Q) were
        saturated to 0. Now, in that case, they are shifted by -min(x)
        and this extra shift is written in <fn>_shift.bin (4 bytes,
        counted in the output size), that the decoder reads with
        index_shift(). When no extra shift is needed nothing changes
        (the code-stream is the same as before), and a <fn>_shift.bin
        of a previous run is removed. With fn=None (estimations of the
        rate in memory) nothing is written.'''
        min_val = np.min(x)
        shift_fn = None if fn is None else f"{fn}_shift.bin"
        if min_val < 0:
            shift = int(-min_val)
            x = x + shift
            if shift_fn is not None:
                with open(shift_fn, "wb") as f:
                    f.write(np.int32(shift).tobytes())
                self.total_output_size += os.path.getsize(shift_fn)
                logging.info(f"{fn}: negative indexes (minimum {min_val}), shifted by {shift} (written in {shift_fn})")
        elif shift_fn is not None and os.path.exists(shift_fn):
            os.remove(shift_fn)
        return self.to_unsigned(x, dtype, fn or "")

    def index_shift(self, fn):
        '''Extra shift of the indexes of the code-stream <fn> (see
        shift_to_unsigned()), or 0 if <fn>_shift.bin does not exist.'''
        shift_fn = f"{fn}_shift.bin"
        if not os.path.exists(shift_fn):
            return 0
        self.total_input_size += os.path.getsize(shift_fn)
        with open(shift_fn, "rb") as f:
            return int(np.frombuffer(f.read(4), dtype=np.int32)[0])

    def to_unsigned(self, x, dtype=np.uint8, fn=""):
        '''Converts the (shifted) quantization indexes <x> to the
        smallest unsigned type, starting at <dtype>, that can represent
        them. A direct astype(np.uint8) wraps around silently the
        indexes out of [0, 255] (for example, with a small -q or with
        VQ and more than 256 clusters). The decoders read any unsigned
        type. Values out of [0, 65535] are saturated (with a
        warning).'''
        min_val, max_val = np.min(x), np.max(x)
        if dtype == np.uint8 and min_val >= 0 and max_val <= 255:
            return x.astype(np.uint8)
        if min_val < 0 or max_val > 65535:
            logging.warning(f"{fn}: indexes out of [0, 65535] (range [{min_val}, {max_val}]), saturated")
            x = np.clip(x, 0, 65535)
        elif dtype == np.uint8:
            logging.info(f"{fn}: indexes out of [0, 255] (range [{min_val}, {max_val}]), using 16 bits")
        return x.astype(np.uint16)

    def encode_read_fn(self, fn):
        '''Read an image (a local file or a URL).'''
        # Before, any error reading a local file (a missing file, a
        # gray-scale or RGBA image, ...) was hidden by a bare except
        # that tried to read it as a URL ("unknown url type").
        if len(urllib.parse.urlparse(fn).scheme) > 1: # A URL (not a Windows drive letter)
            req = urllib.request.Request(fn, method='HEAD')
            f = urllib.request.urlopen(req)
            input_size = int(f.headers.get('Content-Length', 0))
            img = skimage_io.imread(fn) # https://scikit-image.org/docs/stable/api/skimage.io.html#skimage.io.imread
        else:
            if not os.path.isfile(fn):
                raise FileNotFoundError(f"Image {fn} not found")
            input_size = os.path.getsize(fn)
            img = cv.imread(fn, cv.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError(f"{fn} is not an image that OpenCV can read")
            if img.ndim == 3 and img.shape[2] == 3:
                img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
            elif img.ndim == 3 and img.shape[2] == 4:
                img = cv.cvtColor(img, cv.COLOR_BGRA2RGBA)
        self.total_input_size += input_size
        logging.debug(f"Read {input_size} bytes from {fn} with shape {img.shape} and type={img.dtype}")
        self.img_shape = img.shape
        return img

    # The default file names are the ones given with -o, -e and -d
    # (before, they were always /tmp/original.png, /tmp/encoded and
    # /tmp/decoded.png, and many codecs ignored -o, -e and -d).

    def encode_read(self, fn=None):
        if fn is None:
            fn = getattr(self.args, "original", ORIGINAL)
        return self.encode_read_fn(fn)

    def encode_write_fn(self, codestream, fn):
        '''Write a code-stream.'''
        logging.debug(f"trace codestream={codestream}")
        codestream.seek(0)
        with open(fn + self.file_extension, "wb") as output_file:
            output_file.write(codestream.read())
        output_size = os.path.getsize(fn + self.file_extension)
        self.total_output_size += output_size
        logging.info(f"Written {output_size} bytes in {fn + self.file_extension}")
        return output_size

    def encode_write(self, codestream, fn=None):
        if fn is None:
            fn = getattr(self.args, "encoded", ENCODED)
        return self.encode_write_fn(codestream, fn)

    def __encode(self):
        img = self.encode_read()
        compressed_img = self.compress(img)
        output_size = self.encode_write(compressed_img)
        self.img_shape = img.shape
        return output_size

    def encode(self):
        img = self.encode_read(self.args.original)
        compressed_img = self.compress(img)
        output_size = self.encode_write(compressed_img, self.args.encoded)
        self.img_shape = img.shape
        return output_size

    def decode_read_fn(self, fn):
        input_size = os.path.getsize(fn + self.file_extension)
        self.total_input_size += input_size
        logging.debug(f"Read {input_size} bytes from {fn + self.file_extension}")
        codestream = open(fn + self.file_extension, "rb").read()
        return codestream

    def decode_read(self, fn=None):
        if fn is None:
            fn = getattr(self.args, "encoded", ENCODED)
        return self.decode_read_fn(fn)

    def decode_write_fn(self, img, fn):
        logging.debug(f"trace img={img}")
        logging.debug(f"trace fn={fn}")
        try:
            if img.dtype == np.uint16 and img.ndim == 3 and img.shape[2] in (3, 4):
                # Pillow (used by skimage) cannot write 16-bit color
                # images: OpenCV can (with BGR order).
                code = cv.COLOR_RGB2BGR if img.shape[2] == 3 else cv.COLOR_RGBA2BGRA
                if not cv.imwrite(fn, cv.cvtColor(img, code)):
                    raise IOError(f"cv.imwrite() could not write {fn}")
            else:
                skimage_io.imsave(fn, img)
        except Exception as e:
            # Before, the exception was only logged, and the size of an
            # old file with the same name (or a FileNotFoundError) was
            # reported as if the image had been written.
            logging.error(f"Exception \"{e}\" saving image {fn} with shape {img.shape} and type {img.dtype}")
            raise
        self.img_shape = img.shape
        output_size = os.path.getsize(fn)
        self.total_output_size += output_size
        logging.debug(f"Written {output_size} bytes in {fn} with shape {img.shape} and type {img.dtype}")
        return output_size

    def decode_write(self, img, fn=None):
        if fn is None:
            fn = getattr(self.args, "decoded", DECODED)
        return self.decode_write_fn(img, fn)

    def __decode(self):
        compressed_img = self.decode_read()
        img = self.decompress(compressed_img)
        output_size = self.decode_write(img)
        return output_size

    def decode(self):
        compressed_img = self.decode_read(self.args.encoded)
        img = self.decompress(compressed_img)
        output_size = self.decode_write(img, self.args.decoded)
        return output_size
