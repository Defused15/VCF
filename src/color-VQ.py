'''Color quantization using Vector Quantization (VQ).'''

import os
import numpy as np
import logging
import main
from sklearn import cluster  # pip install scikit-learn
import parser
import importlib


default_N_clusters = 32
default_filter = "no_filter"

parser.parser_encode.add_argument("-q", "--N_color_clusters", type=parser.int_or_str, help=f"Number of clusters (default: {default_N_clusters})", default=default_N_clusters)
parser.parser_decode.add_argument("-q", "--N_color_clusters", type=parser.int_or_str, help=f"Number of clusters (default: {default_N_clusters})", default=default_N_clusters)
parser.parser_decode.add_argument("-f", "--filter", type=parser.int_or_str, help=f"Denoising filter (default: {default_filter})", default=default_filter)

args = parser.parser.parse_known_args()[0]
if hasattr(args, "filter"):
    denoiser = importlib.import_module(args.filter)
else:
    # Remember that the filter is only active when decoding. Errors importing the
    # filter (for example, a missing package) are not hidden.
    denoiser = importlib.import_module("no_filter")

class CoDec(denoiser.CoDec):

    def __init__(self, args, min_index_val=0, max_index_val=255):
        logging.debug("trace")
        super().__init__(args)
        # Before, it was printed (with print()) when this module was imported.
        if hasattr(args, "filter"):
            logging.info(f"Denoising filter = {args.filter}")
        logging.debug(f"args = {self.args}")
        self.N_clusters = args.N_color_clusters

    def encode(self):
        logging.debug("trace")
        img = self.encode_read()
        logging.info("quantizing ...")
        labels = self.quantize(img)
        logging.info("compressing ...")
        compressed_labels = self.compress(labels)
        output_size = self.encode_write(compressed_labels)
        return output_size

    def decode(self):
        logging.debug("trace")
        compressed_labels = self.decode_read()
        labels = self.decompress(compressed_labels)
        logging.info("Dequantizing ...")
        img = self.dequantize(labels)
        img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        img = denoiser.CoDec.filter(self, img)
        output_size = self.decode_write(img)
        return output_size

    def quantize(self, img, fn=None):
        '''Same interface as the rest of quantizers (deadzone, VQ,
        ...), that the color transforms call as self.quantize(img):
        returns the labels and writes the codebook in
        <fn>_centroids.npz (by default, fn = -e).'''
        if fn is None:
            fn = self.args.encoded
        return self.quantize_fn(img, fn)

    def dequantize(self, labels, fn=None):
        '''Inverse of quantize().'''
        if fn is None:
            fn = self.args.encoded
        return self.dequantize_fn(labels, fn)

    def quantize_fn(self, img, fn):
        '''Quantize the 3-component vectors of <img> (for example, the
        color coefficients of a subband of a spatial transform). The
        codebook is saved in <fn>_centroids.npz. Returns the labels.'''
        logging.debug(f"trace img={img}")
        logging.debug(f"trace fn={fn}")
        height, width, N_comps = img.shape
        vectors = img.reshape((-1, N_comps)).astype(np.float64)
        N_clusters = min(self.N_clusters, len(np.unique(vectors, axis=0)))
        if N_clusters < self.N_clusters:
            logging.warning(f"Using {N_clusters} clusters instead of {self.N_clusters} for {fn} (not enough different vectors)")
        k_means = cluster.KMeans(init="k-means++", n_clusters=N_clusters, n_init=1)
        k_means.fit(vectors)
        # Coefficients can be negative or larger than 255.
        centroids = k_means.cluster_centers_.astype(np.float32)
        labels = k_means.labels_.reshape((height, width)).astype(np.uint16)
        codebook_fn = f"{fn}_centroids.npz"
        np.savez_compressed(file=codebook_fn, a=centroids)
        self.total_output_size += os.path.getsize(codebook_fn)
        return labels

    def dequantize_fn(self, labels, fn):
        '''Inverse of quantize_fn().'''
        logging.debug(f"trace fn={fn}")
        codebook_fn = f"{fn}_centroids.npz"
        self.total_input_size += os.path.getsize(codebook_fn)
        centroids = np.load(file=codebook_fn)['a']
        labels = np.asarray(labels).astype(np.int64)
        return centroids[labels]

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
