'''Image (spatial 2D) quantization using a vector quantizer.'''

import os
import numpy as np
import logging
import main
import parser
from sklearn import cluster  # pip install scikit-learn

import importlib
from information_theory import information  # pip install "information_theory @ git+https://github.com/vicente-gonzalez-ruiz/information_theory"

default_block_size = 4
#default_EIC = "PNG"
default_N_clusters = 256
default_filter = "no_filter"

parser.parser_encode.add_argument("-b", "--block_size_VQ", type=parser.int_or_str, help=f"Block size (default: {default_block_size}). The block size must be a multiple of the image size.", default=default_block_size)
parser.parser_decode.add_argument("-b", "--block_size_VQ", type=parser.int_or_str, help=f"Block size (default: {default_block_size})", default=default_block_size)
parser.parser_encode.add_argument("-q", "--N_clusters", type=parser.int_or_str, help=f"Number of clusters (default: {default_N_clusters})", default=default_N_clusters)
parser.parser_decode.add_argument("-q", "--N_clusters", type=parser.int_or_str, help=f"Number of clusters (default: {default_N_clusters})", default=default_N_clusters)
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
        self.BS = args.block_size_VQ
        self.N_clusters = args.N_clusters

    def encode(self):
        logging.debug("trace")
        img = self.encode_read()
        #k, centroids = self.quantize(img)
        k = self.quantize(img)
        compressed_k = self.compress(k)
        output_size = self.encode_write(compressed_k)
        #self.encode_write_fn(compressed_k, self.output + "_labels")
        #compressed_centroids = self.compress(centroids)
        #self.encode_write_fn(compressed_centroids, self.output + "_centroids")
        return output_size

    def decode(self):
        logging.debug("trace")
        compressed_k = self.decode_read()
        k = self.decompress(compressed_k)
        #y = self.dequantize(k, centroids)
        y = self.dequantize(k)
        #print(dir(denoiser.CoDec))
        y = denoiser.CoDec.filter(self, y).astype(np.uint8)
        output_size = self.decode_write(y)
        return output_size

    def quantize(self, img, fn=None):
        if fn is None:
            fn = self.args.encoded
        return self.quantize_fn(img, fn)

    def quantize_fn(self, img, fn):
        '''Quantize img with a codebook of (at most) N_clusters blocks
        of BSxBS pixels. The codebook is written in
        {fn}_centroids.npz. If the size of img is not a multiple of
        the block size, img is padded (replicating its borders) and
        the original size is also stored in the codebook file.'''
        logging.debug(f"trace img = {img}")
        logging.debug(f"trace fn = {fn}")
        if img.ndim == 2:
            # Grayscale: blocks of BSxBSx1 (the axis is removed in
            # dequantize_fn(), that sees centroids with 1 component).
            img = img[..., np.newaxis]
        original_shape = img.shape
        pad_y = (-img.shape[0]) % self.BS
        pad_x = (-img.shape[1]) % self.BS
        if pad_y or pad_x:
            logging.info(f"Padding {img.shape} to a multiple of the block size ({self.BS})")
            img = np.pad(img, ((0, pad_y), (0, pad_x), (0, 0)), mode="edge")
        blocks = []
        BL = self.BS * self.BS * img.shape[2]
        for y in range(0, img.shape[0], self.BS):
            for x in range(0, img.shape[1], self.BS):
                blocks.append(np.reshape(img[y:y + self.BS,
                                             x:x + self.BS], BL))
        blocks = np.asarray(blocks).astype(int)
        # The number of clusters is reduced only for this image (the
        # next images, for example the subbands of a DWT or the frames
        # of a video, can use N_clusters again).
        N_clusters = self.N_clusters
        if(len(blocks) < N_clusters):
            logging.warning('\033[91m' + "Warning: Must reduce number of clusters. Image not big enough | too much pixel reducction" + '\033[0m')
            N_clusters = len(blocks)
        #initial_centroids = np.ones(shape=(self.N_clusters, self.BS*self.BS*img.shape[2]))*255
        #for i in range(self.N_clusters): # Ojo, que quizás no se use
        #    initial_centroids[i] = np.round(initial_centroids[i]/self.N_clusters)
        #k_means = cluster.KMeans(init=initial_centroids, n_clusters=self.N_clusters, n_init=1)
        k_means = cluster.KMeans(init="k-means++", n_clusters=N_clusters, n_init=1)
        #k_means = cluster.KMeans(init=initial_centroids, n_init=1, n_clusters=self.N_clusters, random_state=0, algorithm="elkan")
        
        k_means.fit(blocks)
        centroids = k_means.cluster_centers_#.astype(np.uint8)
        centroids_energy = np.empty(centroids.shape[0])
        counter = 0
        for i in centroids:
            centroids_energy[counter] = information.energy(i)
            counter += 1
        argsort_centroids = np.argsort(centroids_energy)
        lut = np.empty_like(argsort_centroids, dtype=np.int16)
        lut[argsort_centroids] = np.arange(N_clusters)
        labels = k_means.labels_
        labels = lut[labels]
        _centroids = np.empty_like(centroids)
        for i in range(N_clusters):
            _centroids[lut[i]] = centroids[i]
        centroids = _centroids
        labels_shape = (img.shape[0]//self.BS,
                        img.shape[1]//self.BS)
        #labels = labels.astype(np.uint8).reshape(labels_shape)
        labels = labels.reshape(labels_shape)
        #print("--------", np.min(labels), np.max(labels))
        labels = labels.astype(np.uint16)
        centroids = centroids.reshape(centroids.shape[0], self.BS*self.BS, img.shape[2])#.astype(np.uint8)
        #compressed_centroids = self.compress(centroids)
        #self.encode_write_fn(compressed_centroids, self.output + "_centroids")
        codebook_fn = f"{fn}_centroids.npz"
        if img.shape != original_shape:
            np.savez_compressed(file=codebook_fn, a=centroids, shape=np.array(original_shape[:2]))
        else:
            np.savez_compressed(file=codebook_fn, a=centroids)
        self.total_output_size += os.path.getsize(codebook_fn)
        return labels
        #return labels, centroids

    #def dequantize(self, labels, centroids):
    def dequantize(self, labels, fn=None):
        if fn is None:
            fn = self.args.encoded
        return self.dequantize_fn(labels, fn)

    def dequantize_fn(self, labels, fn):
        '''Inverse of quantize_fn().'''
        logging.debug(f"trace labels={labels}")
        logging.debug(f"trace fn = {fn}")
        #compressed_centroids = self.decode_read_fn(self.input + "_centroids")
        #centroids = self.decompress(compressed_centroids)
        codebook_fn = f"{fn}_centroids.npz"
        self.total_input_size += os.path.getsize(codebook_fn)
        codebook = np.load(file=codebook_fn)
        # The centroids are floats: round them (assigning them to the
        # int16 output below truncated them, biasing the
        # reconstruction towards 0).
        centroids = np.rint(codebook['a'])
        img_shape = (labels.shape[0]*self.BS, labels.shape[1]*self.BS, centroids.shape[2])
        _y = np.empty(shape=(labels.shape[0]*self.BS,
                             labels.shape[1]*self.BS,
                             centroids.shape[2]), dtype=np.int16)
        for y in range(0, img_shape[0], self.BS):
            for x in range(0, img_shape[1], self.BS):
                #print("---", labels)
                _y[y:y + self.BS,
                   x:x + self.BS, :] = \
                centroids[labels[y//self.BS,
                                 x//self.BS]].reshape(self.BS,
                                                      self.BS,
                                                      centroids.shape[2])
        if "shape" in codebook:
            # Remove the padding.
            height, width = codebook["shape"]
            _y = _y[:height, :width]
        if centroids.shape[2] == 1:
            # Grayscale (see quantize_fn()).
            _y = _y[..., 0]
        return _y

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
