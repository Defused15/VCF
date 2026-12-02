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

def serialize_tree(root):
    '''Huffman tree -> arrays (preorder): is_leaf (uint8), value and
    freq (int64) of each node (value is 0 in the internal nodes).
    Iterative, because the depth of a Huffman tree can exceed the
    recursion limit of Python.'''
    is_leaf, values, freqs = [], [], []
    stack = [root]
    while stack:
        node = stack.pop()
        leaf = node.left is None and node.right is None
        is_leaf.append(1 if leaf else 0)
        values.append(int(node.value) if leaf else 0)
        freqs.append(int(node.freq))
        if not leaf:
            stack.append(node.right)
            stack.append(node.left)
    return (np.array(is_leaf, dtype=np.uint8),
            np.array(values, dtype=np.int64),
            np.array(freqs, dtype=np.int64))

def deserialize_tree(is_leaf, values, freqs):
    '''Inverse of serialize_tree().'''
    if len(is_leaf) == 0:
        raise ValueError("Corrupt Huffman code-stream: empty tree")
    nodes = [huffman_coding.HuffmanNode(int(v) if l else None, int(q))
             for l, v, q in zip(is_leaf, values, freqs)]
    # Preorder: each internal node takes the next two subtrees.
    stack = []
    for i in range(len(nodes) - 1, -1, -1):
        if not is_leaf[i]:
            if len(stack) < 2:
                raise ValueError("Corrupt Huffman code-stream: malformed tree")
            nodes[i].left = stack.pop()
            nodes[i].right = stack.pop()
        stack.append(nodes[i])
    if len(stack) != 1:
        raise ValueError("Corrupt Huffman code-stream: malformed tree")
    return stack[0]

class CoDec(EIC.CoDec):

    def __init__(self, args):
        logging.debug(f"trace args={args}")
        super().__init__(args)
        self.file_extension = ".huf"

    # Code-stream: <header length (uint32)> <header> <Huffman codes>,
    # where header = gzip(npz(shape, dtype, Huffman tree)). The header
    # was a pickle, but unpickling a code-stream can execute arbitrary
    # code (a crafted .huf file, or a Huffman subband of a 2D-DWT or
    # III code-stream): now it only contains numeric arrays (and the
    # name of the dtype), read with allow_pickle=False. Before,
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
        is_leaf, values, freqs = serialize_tree(root)
        npz = io.BytesIO()
        np.savez(npz, shape=np.array(img.shape, dtype=np.int64), dtype=np.array(str(img.dtype)),
                 is_leaf=is_leaf, values=values, freqs=freqs)
        header = gzip.compress(npz.getvalue(), mtime=0)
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
        with np.load(io.BytesIO(gzip.decompress(compressed_img.read(header_length))), allow_pickle=False) as h:
            shape = tuple(int(d) for d in h["shape"])
            dtype = np.dtype(str(h["dtype"]))
            root = deserialize_tree(h["is_leaf"], h["values"], h["freqs"])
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





