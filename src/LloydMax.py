'''Image quantization using a LloydMax quantizer.'''

# Some work could be done with the encoded histograms!

import os
import numpy as np
import gzip
import logging
import main
import parser

from scalar_quantization.LloydMax_quantization import LloydMax_Quantizer as Quantizer # pip install "scalar_quantization @ git+https://github.com/vicente-gonzalez-ruiz/scalar_quantization"
from scalar_quantization.LloydMax_quantization import name as quantizer_name # pip install "scalar_quantization @ git+https://github.com/vicente-gonzalez-ruiz/scalar_quantization"

#from quantization import EC

#import entropy_image_coding as EIC
import importlib

default_QSS = 32
#default_EIC = "PNG"
default_filter = "no_filter"
# By default (None), the range of the quantizer is the range of the data
# that is quantized (each component of each image or subband).
default_min_val = None
default_max_val = None

parser.parser_encode.add_argument("-q", "--QSS", type=parser.int_or_str, help=f"Quantization step size (default: {default_QSS})", default=default_QSS)
parser.parser_encode.add_argument("-m", "--min_val", type=int, help="Minimum value of the input of the quantizer (default: the minimum of the data)", default=default_min_val)
parser.parser_encode.add_argument("-n", "--max_val", type=int, help="Maximum value of the input of the quantizer (default: the maximum of the data)", default=default_max_val)

parser.parser_decode.add_argument("-q", "--QSS", type=parser.int_or_str, help=f"Quantization step size (default: {default_QSS})", default=default_QSS)
parser.parser_decode.add_argument("-f", "--filter", type=parser.int_or_str, help=f"Denoising filter (default: {default_filter})", default=default_filter)
parser.parser_decode.add_argument("-m", "--min_val", type=int, help="Minimum value of the input of the quantizer (default: the minimum of the data)", default=default_min_val)
parser.parser_decode.add_argument("-n", "--max_val", type=int, help="Maximum value of the input of the quantizer (default: the maximum of the data)", default=default_max_val)

args = parser.parser.parse_known_args()[0]
if hasattr(args, "filter"):
    denoiser = importlib.import_module(args.filter)
else:
    # Remember that the filter is only active when decoding. Errors importing the
    # filter (for example, a missing package) are not hidden.
    denoiser = importlib.import_module("no_filter")

def padded_counts(counts, QSS, min_val, max_val):
    '''The quantizer of scalar_quantization uses
    ceil((max_val - min_val + 1)/QSS) bins of QSS values each, and reads
    the counts of all of them. When QSS does not divide the range, the
    last bin goes beyond max_val and the histogram (one count per
    value) is too short (IndexError). The missing counts are filled
    with 1 (as the rest: "bins cannot be zero").'''
    N_bins = int(np.ceil((max_val - min_val + 1) / QSS))
    missing = N_bins * QSS - len(counts)
    if missing > 0:
        counts = np.concatenate((counts, np.ones(missing, dtype=counts.dtype)))
    return counts

class CoDec(denoiser.CoDec):
    
    def __init__(self, args):
        logging.debug(f"trace args={args}")
        super().__init__(args)
        # Before, it was printed (with print()) when this module was imported.
        if hasattr(args, "filter"):
            logging.info(f"Denoising filter = {args.filter}")
        self.min_val = args.min_val
        self.max_val = args.max_val
        logging.info(f"min_val = {self.min_val}")
        logging.info(f"max_val = {self.max_val}")
        logging.info(f"QSS = {self.args.QSS}")

    def encode(self):
        '''Read, quantize, and write an image.'''
        logging.debug("trace")
        img = self.encode_read()
        k = self.quantize(img)
        compressed_k = self.compress(k)
        output_size = self.encode_write(compressed_k)
        return output_size

    def decode(self):
        '''Read, dequantize, and write an image.'''
        logging.debug("trace")
        compressed_k = self.decode_read()
        k = self.decompress(compressed_k)
        y = self.dequantize(k)
        y = denoiser.CoDec.filter(self, y)
        output_size = self.decode_write(y)
        return output_size

    def quantize_fn(self, img, fn):
        '''Quantize img.'''
        logging.debug("trace")
        logging.debug(f"trace img={img}")
        logging.debug(f"trace fn={fn}")
        QSS = self.args.QSS
        # Before, the default range was always [0, 255]: the
        # coefficients of the spatial transforms (signed, and with a
        # larger range) were saturated, and the distortion was huge.
        min_val = self.args.min_val
        if min_val is None:
            min_val = int(np.floor(np.min(img)))
        max_val = self.args.max_val
        if max_val is None:
            max_val = int(np.ceil(np.max(img)))
        if max_val <= min_val:
            max_val = min_val + 1
        logging.info(f"QSS = {QSS}")
        with open(f"{fn}_params.txt", 'w') as f:
            f.write(f"{QSS}\n")
            f.write(f"{min_val}\n")
            f.write(f"{max_val}\n")
        #self.output_bytes = 1 # We suppose that the representation of the QSS requires 1 byte
        #logging.info(f"Written {fn}_QSS.txt")
        if len(img.shape) < 3:
            extended_img = np.expand_dims(img, axis=2)
        else:
            extended_img = img
        k = np.empty_like(extended_img)
        for c in range(extended_img.shape[2]):
            histogram_img, bin_edges_img = np.histogram(
                extended_img[..., c],
                bins=(max_val - min_val + 1),
                # One bin per integer value of [min_val, max_val]
                # (before, the bins were narrower than 1).
                range=(min_val, max_val + 1))
            logging.info(f"histogram = {histogram_img}")
            histogram_img += 1 # Bins cannot be zero
            self.Q = Quantizer(
                Q_step=self.args.QSS,
                counts=padded_counts(histogram_img, QSS, min_val, max_val),
                min_val=min_val,
                max_val=max_val)
            centroids = self.Q.get_representation_levels()
            with gzip.GzipFile(f"{fn}_centroids_{c}.gz", "w") as f:
                np.save(file=f, arr=centroids)
            len_codebook = os.path.getsize(f"{fn}_centroids_{c}.gz")
            logging.info(f"Written {len_codebook} bytes in {self.args.encoded}_centroids_{c}.gz")
            self.total_output_size += len_codebook
            k_c = self.Q.encode(extended_img[..., c])
            # Samples out of [min_val, max_val] would produce indexes
            # without a centroid (IndexError or a wrong centroid when
            # decoding). They are saturated to the first/last bin.
            N_bins = len(centroids)
            if np.min(k_c) < 0 or np.max(k_c) >= N_bins:
                logging.warning(f"{fn}: component {c} has samples out of [{min_val}, {max_val}] (range [{np.min(extended_img[..., c])}, {np.max(extended_img[..., c])}]), saturated. Use -m and -n to change the range.")
                k_c = np.clip(k_c, 0, N_bins - 1)
            k[..., c] = k_c
        if len(img.shape) < 3:
            # Grayscale: remove the axis added above.
            k = k[..., 0]
        return k

    def quantize(self, img, fn=None):
        if fn is None:
            fn = self.args.encoded # -e (before, always /tmp/encoded)
        return self.quantize_fn(img, fn)

    def dequantize_fn(self, k, fn):
        '''Dequantize k.'''
        logging.debug("trace")
        logging.debug(f"trace k = {k}")
        with open(f"{fn}_params.txt", 'r') as f:
            QSS, min_val, max_val = [int(line.strip()) for line in f]
            #QSS = int(f.read())
            #max_val = int(f.read())
            #min_val = int(f.read())
        logging.info(f"QSS = {QSS}")
        logging.info(f"min_val={min_val}")
        logging.info(f"max_val={max_val}")
        if len(k.shape) < 3:
            extended_k = np.expand_dims(k, axis=2)
        else:
            extended_k = k
        y = np.empty_like(extended_k)
        for c in range(y.shape[2]):
            with gzip.GzipFile(f"{fn}_centroids_{c}.gz", "r") as f:
                centroids = np.load(file=f)
            logging.info(f"Read {fn}_centroids_{c}.gz")
            # The decoder only needs the centroids, but the quantizer
            # must be built with the same range (and bins) as in the
            # encoder.
            self.Q = Quantizer(
                Q_step=QSS,
                counts=padded_counts(np.ones(shape=(max_val - min_val + 1)), QSS, min_val, max_val),
                min_val=min_val,
                max_val=max_val)
            self.Q.set_representation_levels(centroids)
            y[..., c] = self.Q.decode(extended_k[..., c])
        if len(k.shape) < 3:
            # Grayscale: remove the axis added above.
            y = y[..., 0]
        return y

    def dequantize(self, k, fn=None):
        if fn is None:
            fn = self.args.encoded # -e (before, always /tmp/encoded)
        return self.dequantize_fn(k, fn)

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
    logging.info(f"quantizer = {quantizer_name}")
