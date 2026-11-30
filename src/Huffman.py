'''Entropy Encoding of images non-adaptive Huffman Coding'''

import io
import numpy as np
import main
import logging
import parser
import entropy_image_coding as EIC
import heapq
from collections import defaultdict, Counter
import gzip
import pickle
from bitarray import bitarray
import os
import math
from huffman_coding import huffman_coding # pip install --ignore-installed "huffman_coding @ git+https://github.com/vicente-gonzalez-ruiz/huffman_coding"

# The Huffman tree is only printed when requested with --show_tree,
# when encoding and when decoding (before, it was always printed).
if "--show_tree" not in parser.parser_encode._option_string_actions:
    parser.parser_encode.add_argument("--show_tree", action="store_true", help="Print the Huffman tree of each compressed image (default: False)", default=False)
if "--show_tree" not in parser.parser_decode._option_string_actions:
    parser.parser_decode.add_argument("--show_tree", action="store_true", help="Print the Huffman tree of each decompressed image (default: False)", default=False)

class CoDec(EIC.CoDec):

    def __init__(self, args):
        logging.debug(f"trace args={args}")
        super().__init__(args)
        self.file_extension = ".huf"

    # Code-stream: <header length (uint32)> <header> <Huffman codes>,
    # where header = gzip(pickle((shape, dtype, Huffman tree))). Before,
    # the shape and the tree were written in {fn}_huffman_tree.pkl.gz,
    # but the spatial transforms call compress() without fn, so all the
    # subbands (2D-DWT) and frames (III) shared /tmp/encoded_huffman_tree.pkl.gz.

    def compress_fn(self, img, fn):
        logging.debug(f"trace img={img}")
        compressed_img = io.BytesIO()

        # Flatten the array and convert to a list
        flattened_img = img.flatten().tolist()

        # Build Huffman Tree and generate the Huffman codes
        root = huffman_coding.build_huffman_tree(flattened_img)
        if root.left is None and root.right is None:
            # Only one symbol: one bit per symbol.
            codes = {root.value: "0"}
        else:
            codes = huffman_coding.generate_huffman_codes(root, "", {})
        if getattr(self.args, "show_tree", False):
            huffman_coding.print_huffman_tree(root)

        # Encode the flattened array
        encoded_img = huffman_coding.encode_data(flattened_img, codes)

        # Shape, type and Huffman tree (compressed), and the codes.
        header = gzip.compress(pickle.dumps((tuple(img.shape), str(img.dtype), root)), mtime=0)
        compressed_img.write(np.uint32(len(header)).tobytes())
        compressed_img.write(header)
        compressed_img.write(encoded_img.tobytes())  # Save encoded data as bytes
        logging.info(f"Huffman header (tree + image shape) = {len(header)} bytes, codes = {(len(encoded_img) + 7)//8} bytes")

        return compressed_img

    def compress(self, img, fn="/tmp/encoded"):
        return self.compress_fn(img, fn)
    
    def decompress_fn(self, compressed_img, fn):
        logging.debug(f"trace compressed_img={compressed_img[:10]}")
        compressed_img = io.BytesIO(compressed_img)
        
        # Load the shape, the type and the Huffman Tree
        header_length = int(np.frombuffer(compressed_img.read(4), dtype=np.uint32)[0])
        shape, dtype, root = pickle.loads(gzip.decompress(compressed_img.read(header_length)))
        if getattr(self.args, "show_tree", False):
            huffman_coding.print_huffman_tree(root)

        # Read encoded image data as binary
        encoded_data = bitarray()
        encoded_data.frombytes(compressed_img.read())
    
        # Decode the image
        N = math.prod(shape)
        if root.left is None and root.right is None:
            decoded_data = [root.value] * N
        else:
            decoded_data = huffman_coding.decode_data(encoded_data, root)
            # The last byte is padded with zeros, that can be decoded as extra symbols.
            decoded_data = decoded_data[:N]
        if len(decoded_data) != N:
            raise ValueError(f"Corrupt Huffman code-stream: {len(decoded_data)} symbols decoded, {N} expected")

        # Reshape decoded data to original shape
        img = np.array(decoded_data, dtype=dtype).reshape(shape)
        return img

    def decompress(self, compressed_img, fn="/tmp/encoded"):
        return self.decompress_fn(compressed_img, fn)

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)





