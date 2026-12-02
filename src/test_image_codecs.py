'''Unit tests of PNG.py (16-bit color images), Huffman.py and
CBAHC.py (self-contained code-streams), color-VQ.py (quantize_fn/dequantize_fn)
and of the import of the decoding filter in the quantizers. Run from src/:

    python test_image_codecs.py
'''

import io
import os
import sys
import logging
import tempfile
import importlib
import unittest
import numpy as np
import imageio.v3 as iio

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

# The VCF modules parse the command line when they are imported.
_argv = sys.argv
sys.argv = ["test", "encode", "-c", "PNG"]
import parser as vcf_parser
PNG = importlib.import_module("PNG")
color_VQ = importlib.import_module("color-VQ")
Huffman = importlib.import_module("Huffman")
CBAHC = importlib.import_module("CBAHC")
CBAAC = importlib.import_module("CBAAC")
args = vcf_parser.parser.parse_known_args()[0]
sys.argv = _argv
logging.disable(logging.CRITICAL)

rng = np.random.default_rng(0)

class PNG_16_bits(unittest.TestCase):

    def setUp(self):
        self.codec = PNG.CoDec(args)

    def roundtrip(self, img):
        compressed = self.codec.compress(img)
        data = compressed.getvalue()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        return data, self.codec.decompress(data)

    def test_RGB_16_bits_is_lossless(self):
        img = rng.integers(0, 65536, size=(37, 53, 3), dtype=np.uint16)
        data, y = self.roundtrip(img)
        self.assertEqual((data[24], data[25]), (16, 2))  # 16 bits, RGB
        self.assertEqual(y.dtype, np.uint16)
        self.assertTrue(np.array_equal(y, img))

    def test_RGBA_16_bits_is_lossless(self):
        img = rng.integers(0, 65536, size=(20, 30, 4), dtype=np.uint16)
        data, y = self.roundtrip(img)
        self.assertEqual((data[24], data[25]), (16, 6))  # 16 bits, RGBA
        self.assertTrue(np.array_equal(y, img))

    def test_channel_order_is_RGB(self):
        img = np.zeros((4, 4, 3), dtype=np.uint16)
        img[..., 0] = 1000
        img[..., 2] = 60000
        _, y = self.roundtrip(img)
        self.assertTrue(np.all(y[..., 0] == 1000) and np.all(y[..., 2] == 60000))

    def test_previous_behaviour_is_kept(self):
        '''8-bit images and 16-bit gray images are still written with
        pillow (with compress_level=COMPRESSION_LEVEL) and read with
        skimage.'''
        for img in (rng.integers(0, 256, size=(31, 17, 3), dtype=np.uint8),
                    rng.integers(0, 256, size=(31, 17), dtype=np.uint8),
                    rng.integers(0, 65536, size=(31, 17), dtype=np.uint16)):
            with self.subTest(shape=img.shape, dtype=img.dtype):
                expected = io.BytesIO()
                iio.imwrite(expected, img, plugin="pillow", extension=".png", compress_level=PNG.COMPRESSION_LEVEL)
                data, y = self.roundtrip(img)
                self.assertEqual(data, expected.getvalue())
                self.assertTrue(np.array_equal(y, img))

class Huffman_codestream(unittest.TestCase):
    '''The shape, the type and the Huffman tree are in the code-stream
    (before, in /tmp/encoded_huffman_tree.pkl.gz, shared by all the
    images coded in the same process).'''

    def setUp(self):
        self.codec = Huffman.CoDec(args)

    def roundtrip(self, img):
        y = self.codec.decompress(self.codec.compress(img).getvalue())
        self.assertEqual(y.dtype, img.dtype)
        self.assertTrue(np.array_equal(y, img))

    def test_images(self):
        for img in (rng.integers(0, 256, size=(20, 30, 3), dtype=np.uint8),
                    rng.integers(0, 65536, size=(10, 10, 3), dtype=np.uint16),
                    np.array([[1, 2]], dtype=np.uint8)):
            with self.subTest(shape=img.shape, dtype=img.dtype):
                self.roundtrip(img)

    def test_only_one_symbol(self):
        self.roundtrip(np.zeros((7, 5), dtype=np.uint8))
        self.roundtrip(np.full((3, 4), 9, dtype=np.uint16))

    def test_several_images_in_the_same_process(self):
        a = rng.integers(0, 4, size=(16, 16), dtype=np.uint8)
        b = rng.integers(100, 300, size=(8, 8, 3)).astype(np.uint16)
        ca = self.codec.compress(a).getvalue()
        cb = self.codec.compress(b).getvalue()
        self.assertTrue(np.array_equal(self.codec.decompress(ca), a))
        self.assertTrue(np.array_equal(self.codec.decompress(cb), b))

class Huffman_show_tree(unittest.TestCase):
    '''The Huffman tree is only printed with --show_tree, when encoding
    and when decoding (before, it was always printed).'''

    def run_huffman(self, *args):
        import subprocess
        p = subprocess.run([sys.executable, "Huffman.py", *args], cwd=SRC, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        return p.stdout

    def test_show_tree(self):
        with tempfile.TemporaryDirectory() as d:
            iio.imwrite(os.path.join(d, "in.png"), rng.integers(0, 4, size=(8, 8, 3), dtype=np.uint8))
            enc = os.path.join(d, "enc")
            self.assertEqual(self.run_huffman("encode", "-o", os.path.join(d, "in.png"), "-e", enc), "")
            self.assertEqual(self.run_huffman("decode", "-e", enc, "-d", os.path.join(d, "dec.png")), "")
            tree = self.run_huffman("encode", "-o", os.path.join(d, "in.png"), "-e", enc, "--show_tree")
            self.assertIn("Node", tree)
            # The decoder prints the same tree.
            self.assertEqual(self.run_huffman("decode", "-e", enc, "-d", os.path.join(d, "dec.png"), "--show_tree"), tree)

class CBAHC_codestream(unittest.TestCase):
    '''The shape, the order and the number of bits are in the
    code-stream (before, in /tmp/encoded_adaptive_huffman_tree.pkl.gz).
    CBAHC is slow: small images.'''

    def setUp(self):
        self.codec = CBAHC.CoDec(args)

    def test_images(self):
        for order in (0, 1):
            for img in (rng.integers(0, 256, size=(6, 7, 3), dtype=np.uint8),
                        np.zeros((5, 4), dtype=np.uint8),
                        rng.integers(0, 256, size=(9, 8)).astype(np.uint16)):
                with self.subTest(order=order, shape=img.shape):
                    self.codec.order = order
                    y = self.codec.decompress(self.codec.compress(img).getvalue())
                    self.assertTrue(np.array_equal(y, img))

    def test_several_images_in_the_same_process(self):
        a = rng.integers(0, 4, size=(16, 16), dtype=np.uint8)
        b = rng.integers(0, 256, size=(5, 6, 3), dtype=np.uint8)
        ca = self.codec.compress(a).getvalue()
        cb = self.codec.compress(b).getvalue()
        self.assertTrue(np.array_equal(self.codec.decompress(ca), a))
        self.assertTrue(np.array_equal(self.codec.decompress(cb), b))

    def test_16_bit_symbols(self):
        '''16-bit symbols (for example, the indexes of the color
        transforms) are coded with a dense alphabet (before, an
        error), and the type is kept.'''
        for codec in (self.codec, CBAAC.CoDec(args)):
            for order in (0, 1):
                codec.order = codec.ORDER = order
                for img in (np.array([[0, 256], [65535, 256]], dtype=np.uint16),
                            rng.integers(0, 3000, size=(5, 6, 3)).astype(np.uint16)):
                    with self.subTest(codec=type(codec).__module__, order=order, shape=img.shape):
                        cb = self.codec_bytes(codec, img)
                        y = codec.decompress(cb)
                        self.assertEqual(y.dtype, img.dtype)
                        self.assertTrue(np.array_equal(y, img))

    def test_more_than_16_bits_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "16-bit"):
            self.codec.compress(np.array([[0, 70000]], dtype=np.uint32))

    @staticmethod
    def codec_bytes(codec, img):
        cb = codec.compress(img)
        return cb.getvalue() if hasattr(cb, "getvalue") else cb

class Bare_excepts(unittest.TestCase):
    '''Errors that were hidden by bare excepts.'''

    def test_missing_image(self):
        # Before: "ValueError: unknown url type".
        with self.assertRaisesRegex(FileNotFoundError, "not found"):
            PNG.CoDec(args).encode_read_fn("/nonexistent/image.png")

    def test_not_an_image(self):
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            f.write(b"not an image")
            f.flush()
            with self.assertRaises(ValueError):
                PNG.CoDec(args).encode_read_fn(f.name)

    def test_images_are_read_as_RGB(self):
        with tempfile.TemporaryDirectory() as d:
            for img in (rng.integers(0, 256, size=(5, 7, 3), dtype=np.uint8),
                        rng.integers(0, 256, size=(5, 7), dtype=np.uint8),
                        rng.integers(0, 256, size=(5, 7, 4), dtype=np.uint8)):
                fn = os.path.join(d, "x.png")
                iio.imwrite(fn, img)
                for name in (fn, "file://" + fn):
                    with self.subTest(shape=img.shape, fn=name):
                        self.assertTrue(np.array_equal(PNG.CoDec(args).encode_read_fn(name), img))

    def test_CBAAC_corrupt_header(self):
        # Before: a 10x10 black image.
        codec = CBAAC.CoDec(args)
        for data in (b"", b"\x01\x00", b"\x09\x00\x00\x00", b"\x02\x00\x00\x00\x05\x00"):
            with self.subTest(data=data):
                with self.assertRaisesRegex(ValueError, "Corrupt CBAAC"):
                    codec.decompress(data)

    def test_CBAAC_order_is_an_argument(self):
        # Before, --order was only defined when CBAAC.py was run directly.
        a = vcf_parser.parser.parse_known_args(["encode", "-c", "CBAAC", "--order", "2"])[0]
        self.assertEqual(CBAAC.CoDec(a).ORDER, 2)

class Entropy_codec_names(unittest.TestCase):
    '''-c zlib imported the zlib module of the standard library
    ("module 'zlib' has no attribute 'CoDec'"); the codec is z_lib.py.'''

    def EC(self, name):
        import subprocess
        code = f"import sys; sys.argv = ['x', 'encode', '-c', '{name}']; import no_filter; print(no_filter.EC.__name__)"
        return subprocess.run([sys.executable, "-c", code], cwd=SRC, capture_output=True, text=True)

    def test_zlib(self):
        for name in ("zlib", "z_lib"):
            with self.subTest(name=name):
                p = self.EC(name)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(p.stdout.split()[-1], "z_lib")

    def test_not_an_entropy_codec(self):
        p = self.EC("json")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("is not a VCF entropy codec", p.stderr)

class IO_options(unittest.TestCase):
    '''Every codec reads -o and writes -e (encode), and reads -e and
    writes -d (decode). Before, many of them always used
    /tmp/original.png, /tmp/encoded* and /tmp/decoded.png.'''

    CODECS = [["PNG"], ["TIFF"], ["PNM"], ["Huffman"], ["z_lib"], ["CBAAC"], ["CBAHC"],
              ["no_filter"], ["gaussian_blur"], ["NLM"],
              ["deadzone"], ["LloydMax"], ["VQ"], ["color-VQ"],
              ["YCoCg"], ["YCrCb"], ["color-DCT"], ["no_color_transform"],
              ["2D-DCT"], ["2D-DWT", "-l", "2"], ["2D-KLT"], ["2D-MDCT"], ["no_spatial_transform"]]

    def test_io_options(self):
        import subprocess, time
        with tempfile.TemporaryDirectory() as d:
            x = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
            iio.imwrite(os.path.join(d, "in.png"), x)
            for codec in self.CODECS:
                name, extra = codec[0], codec[1:]
                with self.subTest(codec=name):
                    enc = os.path.join(d, f"{name}_enc")
                    dec = os.path.join(d, f"{name}_dec.png")
                    start = time.time()
                    for cmd in (["encode", "-o", os.path.join(d, "in.png"), "-e", enc],
                                ["decode", "-e", enc, "-d", dec]):
                        p = subprocess.run([sys.executable, f"{name}.py", *cmd, *extra], cwd=SRC,
                                           capture_output=True, text=True)
                        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
                    self.assertTrue(any(f.startswith(f"{name}_enc") for f in os.listdir(d)))
                    self.assertEqual(iio.imread(dec).shape[:2], x.shape[:2])
                    written = [f for f in os.listdir("/tmp") if (f.startswith("encoded") or f == "decoded.png")
                               and os.path.getmtime(os.path.join("/tmp", f)) >= start]
                    self.assertEqual(written, [], "files written in /tmp")

class Help(unittest.TestCase):
    '''"encode -h" and "decode -h" show the options of all the modules
    of the chain (before, only the ones of the first module).'''

    def help(self, *args):
        import subprocess
        p = subprocess.run([sys.executable, *args], cwd=SRC, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        return p.stdout

    def test_encode_help(self):
        h = self.help("2D-DCT.py", "encode", "-h")
        for option in ("--block_size_DCT", "--quantizer", "--QSS", "--entropy_image_codec", "--original", "--encoded"):
            self.assertIn(option, h)

    def test_help_depends_on_the_modules(self):
        h = self.help("2D-DCT.py", "decode", "-a", "LloydMax", "-f", "gaussian_blur", "-h")
        for option in ("--min_val", "--max_val", "--filter_size", "--decoded"):
            self.assertIn(option, h)

    def test_III_help(self):
        h = self.help("III.py", "encode", "-T", "2D-DWT", "-a", "color-VQ", "-h")
        for option in ("--number_of_frames", "--levels", "--N_color_clusters", "<prefix>_%04d.png"):
            self.assertIn(option, h)

    def test_description(self):
        '''The description is the docstring of the program being run
        (before, it was read from /tmp/description.txt, and some modules
        showed the description of another one).'''
        import time
        start = time.time()
        for module, description in (("gaussian_blur", "Image blurring using low-pass filtering"),
                                    ("color-VQ", "Color quantization using Vector Quantization"),
                                    ("no_spatial_transform", "No spatial transform"),
                                    ("2D-DCT", "2D Discrete Cosine Transform")):
            with self.subTest(module=module):
                self.assertIn(description, " ".join(self.help(f"{module}.py", "-h").split()))
        fn = "/tmp/description.txt"
        self.assertFalse(os.path.exists(fn) and os.path.getmtime(fn) >= start, f"{fn} written")

    def test_top_level_help(self):
        h = self.help("III.py", "-h")
        self.assertIn('Use "III.py encode -h"', h)
        self.assertIn("subcommands", h)

class Color_VQ_fn(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.fn = os.path.join(self.dir.name, "encoded_LL_3")
        self.codec = color_VQ.CoDec(args)
        self.codec.N_clusters = 16

    def tearDown(self):
        self.dir.cleanup()

    def test_coefficients_out_of_8_bits_range(self):
        '''Vectors with negative and > 255 components. With at most
        N_clusters different vectors the reconstruction is exact.'''
        codebook = rng.integers(-2000, 2000, size=(10, 3)).astype(np.float32)
        img = codebook[rng.integers(0, 10, size=(40, 30))]
        k = self.codec.quantize_fn(img, self.fn)
        self.assertEqual(k.shape, (40, 30))
        self.assertEqual(k.dtype, np.uint16)
        self.assertTrue(os.path.isfile(self.fn + "_centroids.npz"))
        y = self.codec.dequantize_fn(k, self.fn)
        self.assertEqual(y.shape, img.shape)
        self.assertTrue(np.allclose(y, img))

    def test_more_vectors_than_clusters(self):
        img = rng.normal(0, 300, size=(64, 48, 3))
        k = self.codec.quantize_fn(img, self.fn)
        self.assertLess(int(k.max()), 16)
        y = self.codec.dequantize_fn(k, self.fn)
        self.assertEqual(y.shape, img.shape)
        # Quantization reduces the error with respect to a constant image.
        self.assertLess(np.mean((y - img) ** 2), np.mean((img - img.mean(axis=(0, 1))) ** 2))

    def test_fewer_different_vectors_than_clusters(self):
        img = np.zeros((8, 8, 3))
        img[4:] = [-5, 300, 7]
        k = self.codec.quantize_fn(img, self.fn)
        self.assertEqual(len(np.unique(k)), 2)
        self.assertTrue(np.allclose(self.codec.dequantize_fn(k, self.fn), img))

    def test_labels_survive_the_entropy_codec(self):
        '''As in 2D-DWT: labels + 128, compressed with PNG, decompressed, - 128.'''
        img = rng.normal(0, 100, size=(36, 44, 3))
        k = self.codec.quantize_fn(img, self.fn)
        png = PNG.CoDec(args)
        k2 = png.decompress(png.compress((k + 128).astype(np.uint8)).getvalue()).astype(np.int16) - 128
        self.assertTrue(np.array_equal(k2, k))
        self.assertTrue(np.allclose(self.codec.dequantize_fn(k2, self.fn), self.codec.dequantize_fn(k, self.fn)))

class Filter_import(unittest.TestCase):
    '''The quantizers import the decoding filter (-f) only when
    decoding. Errors importing it must not be hidden.'''

    QUANTIZERS = ("deadzone", "LloydMax", "VQ", "color-VQ")

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dir.cleanup()

    def run_codec(self, script, *args, env=None):
        import subprocess
        return subprocess.run([sys.executable, script, *args], cwd=SRC, env=env,
                              capture_output=True, text=True)

    def test_missing_package_is_reported(self):
        # Simulate that netpbmfile (used by PNM.py) is not installed.
        with open(os.path.join(self.dir.name, "sitecustomize.py"), "w") as f:
            f.write("import sys\nsys.modules['netpbmfile'] = None\n")
        env = dict(os.environ, PYTHONPATH=self.dir.name)
        enc = os.path.join(self.dir.name, "encoded")
        for q in self.QUANTIZERS:
            with self.subTest(quantizer=q):
                p = self.run_codec(f"{q}.py", "decode", "-c", "PNM", "-e", enc, "-d", enc + ".png", env=env)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("netpbmfile", p.stderr)
                self.assertNotIn("conflicting option strings", p.stderr)

    def test_unknown_filter_is_reported(self):
        enc = os.path.join(self.dir.name, "encoded")
        for q in self.QUANTIZERS:
            with self.subTest(quantizer=q):
                p = self.run_codec(f"{q}.py", "decode", "-f", "no_such_filter", "-e", enc, "-d", enc + ".png")
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("No module named 'no_such_filter'", p.stderr)

if __name__ == "__main__":
    unittest.main(verbosity=2)
