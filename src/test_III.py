'''Tests of III.py (run from src/):

    python test_III.py                # A, B, C and error handling
    python test_III.py --compat       # also D (compatibility with git HEAD)
    python test_III.py --compat --ref <commit>  # ... with another version
    python test_III.py --video <fn>   # use another video to generate the images

III encodes a sequence of PNG images (original_NNNN.png). The tests
extract them from the first frames of a video. Most tests work in
temporary directories (using -o, -e and -d), except DefaultPaths,
which checks the default /tmp/encoded_NNNN.tif and
/tmp/decoded_NNNN.png files, and the --compat tests, which, as the
notebooks do, use /tmp/original.png, /tmp/encoded* and /tmp/decoded.png.
'''

import os
import re
import sys
import glob
import shutil
import tarfile
import tempfile
import subprocess
import unittest
import numpy as np
import av
import imageio.v3 as iio

SRC = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable
VIDEO = "/tmp/mobile_352x288x30x420x300.mp4"
VIDEO_SHAPE = (288, 352, 3)
COMPAT = False
COMPAT_REF = "HEAD"  # Version of src/ used as reference by --compat

def run(script, *args, cwd=SRC, check=True, env=None):
    p = subprocess.run([PYTHON, script, *map(str, args)], cwd=cwd,
                       capture_output=True, text=True, env=env)
    if check and p.returncode != 0:
        raise AssertionError(f"{script} {' '.join(map(str, args))} failed (rc={p.returncode}):\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return p

def III(*args, check=True):
    return run("III.py", *args, check=check)

def indexes(directory, regex):
    r = re.compile(regex)
    return sorted(int(m.group(1)) for m in map(r.match, os.listdir(directory)) if m)

def video_frames(fn, N):
    '''Reference frames, read independently of III.'''
    frames = []
    with av.open(fn) as c:
        for f in c.decode(video=0):
            if len(frames) >= N:
                break
            frames.append(np.array(f.to_image().convert("RGB")))
    return frames

# Reference 2D pipeline: the image codec applied to one image in a
# fresh process, through the same encode_fn()/decode_fn() interface
# that the image modules use internally (2D-DCT.py encode ignores -o).
REFERENCE = r'''
import sys, logging
sys.path.insert(0, sys.argv[1])
mode, T, in_fn, out_fn = sys.argv[2:6]
sys.argv = ["ref", mode] + sys.argv[6:]
import importlib, parser, main
logging.basicConfig(level=logging.WARNING)
mod = importlib.import_module(T)
args = parser.parser.parse_known_args()[0]
codec = mod.CoDec(args)
(codec.encode_fn if mode == "encode" else codec.decode_fn)(in_fn, out_fn)
'''

def reference_2D(T, codec_args, img_fn, workdir):
    script = os.path.join(workdir, "reference_2D.py")
    with open(script, "w") as f:
        f.write(REFERENCE)
    enc = os.path.join(workdir, "ref_encoded")
    dec = os.path.join(workdir, "ref_decoded.png")
    run(script, SRC, "encode", T, img_fn, enc, *codec_args, cwd=workdir)
    run(script, SRC, "decode", T, enc, dec, *codec_args, cwd=workdir)
    return iio.imread(dec)

N_ORIGINALS = 5  # Images of the input sequence of each test

def write_sequence(prefix, N, first=0):
    '''Writes the first N frames of VIDEO as <prefix>_NNNN.png.'''
    for i, img in enumerate(video_frames(VIDEO, N)):
        iio.imwrite(f"{prefix}_{first + i:04d}.png", img)

class III_TestCase(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="test_III_")
        self.orig = os.path.join(self.dir, "original")
        self.enc = os.path.join(self.dir, "encoded")
        self.dec = os.path.join(self.dir, "decoded.png")
        write_sequence(self.orig, N_ORIGINALS)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def encode(self, *args, N=4, check=True):
        N = [] if N is None else ["-N", N]
        return III("encode", "-o", self.orig, "-e", self.enc, *N, *args, check=check)

    def decode(self, *args, check=True):
        return III("decode", "-e", self.enc, "-d", self.dec, *args, check=check)

    def check_sequence(self, codec_args, N, ext, exact_T=None):
        '''A, B and C for one configuration.'''
        ref = video_frames(VIDEO, N_ORIGINALS)
        self.encode(*codec_args, N=N)
        # A. One code-stream per frame, numbered 0..N-1.
        self.assertEqual(indexes(self.dir, rf"^encoded_(\d{{4}})(?:_.*)?{re.escape(ext)}$")[-1], N - 1)
        self.assertEqual(sorted(set(indexes(self.dir, rf"^encoded_(\d{{4}})(?:_.*)?{re.escape(ext)}$"))), list(range(N)))
        # A. The input sequence is not modified.
        self.assertEqual(indexes(self.dir, r"^original_(\d{4})\.png$"), list(range(N_ORIGINALS)))
        for i in range(N_ORIGINALS):
            self.assertTrue(np.array_equal(iio.imread(os.path.join(self.dir, f"original_{i:04d}.png")), ref[i]), f"original {i} modified")
        # B. Decoding.
        self.decode(*codec_args)
        self.assertEqual(indexes(self.dir, r"^decoded_(\d{4})\.png$"), list(range(N)))
        # C. Integrity: images can be opened and have the right shape.
        decoded = [iio.imread(os.path.join(self.dir, f"decoded_{i:04d}.png")) for i in range(N)]
        for y in decoded:
            self.assertEqual(y.shape, VIDEO_SHAPE)
            self.assertEqual(y.dtype, np.uint8)
        # C. The reconstruction is the one of the 2D pipeline.
        if exact_T:
            for i in range(N):
                ref_dir = os.path.join(self.dir, f"ref_{i}")
                os.mkdir(ref_dir)
                y_ref = reference_2D(exact_T, codec_args[2:], os.path.join(self.dir, f"original_{i:04d}.png"), ref_dir)
                self.assertTrue(np.array_equal(decoded[i], y_ref), f"frame {i} differs from the 2D pipeline")
        # The reconstruction resembles the original.
        for i in range(N):
            rmse = np.sqrt(np.mean((decoded[i].astype(float) - ref[i]) ** 2))
            self.assertLess(rmse, 40, f"frame {i}: RMSE={rmse}")
        return decoded

class Sequences(III_TestCase):

    def test_2D_DCT_TIFF(self):
        self.check_sequence(["-T", "2D-DCT"], N=5, ext=".tif", exact_T="2D-DCT")

    def test_2D_DCT_PNG(self):
        self.check_sequence(["-T", "2D-DCT", "-c", "PNG"], N=3, ext=".png", exact_T="2D-DCT")
        for i in range(3):  # Exactly encoded_NNNN.png
            self.assertTrue(os.path.isfile(os.path.join(self.dir, f"encoded_{i:04d}.png")))

    def test_2D_DCT_YCrCb_deadzone_PNG(self):
        self.check_sequence(["-T", "2D-DCT", "-t", "YCrCb", "-a", "deadzone", "-q", "64", "-c", "PNG"], N=2, ext=".png", exact_T="2D-DCT")

    def test_2D_DWT_TIFF(self):
        self.check_sequence(["-T", "2D-DWT", "-l", "3"], N=3, ext=".tif", exact_T="2D-DWT")

    def test_2D_DWT_TIFF_vs_CLI(self):
        '''2D-DWT.py honours -o/-e/-d, so it can be compared with the
        image CLI used in the notebooks.'''
        decoded = self.check_sequence(["-T", "2D-DWT", "-l", "3"], N=2, ext=".tif")
        for i in range(2):
            o = os.path.join(self.dir, f"original_{i:04d}.png")
            e = os.path.join(self.dir, f"cli_{i}")
            d = os.path.join(self.dir, f"cli_{i}.png")
            run("2D-DWT.py", "encode", "-l", 3, "-o", o, "-e", e)
            run("2D-DWT.py", "decode", "-l", 3, "-e", e, "-d", d)
            self.assertTrue(np.array_equal(decoded[i], iio.imread(d)))

    def test_2D_KLT(self):
        self.check_sequence(["-T", "2D-KLT"], N=2, ext=".tif", exact_T="2D-KLT")

    def test_2D_DWT_PNG_equals_TIFF(self):
        '''PNG (with 16-bit color LL subbands) and TIFF are lossless:
        the reconstructions must be identical.'''
        png = self.check_sequence(["-T", "2D-DWT", "-l", "3", "-c", "PNG"], N=2, ext=".png", exact_T="2D-DWT")
        self.assertTrue(os.path.isfile(os.path.join(self.dir, "encoded_0000_LL_3.png")))
        self.enc = os.path.join(self.dir, "tiff", "encoded")
        self.dec = os.path.join(self.dir, "tiff", "decoded.png")
        os.mkdir(os.path.dirname(self.enc))
        self.encode("-T", "2D-DWT", "-l", 3, "-c", "TIFF", N=2)
        self.decode("-T", "2D-DWT", "-l", 3, "-c", "TIFF")
        for i in range(2):
            tiff = iio.imread(os.path.join(self.dir, "tiff", f"decoded_{i:04d}.png"))
            self.assertTrue(np.array_equal(png[i], tiff), f"frame {i}")

    def test_Huffman(self):
        '''Huffman wrote the tree in /tmp/encoded_huffman_tree.pkl.gz,
        shared by all the subbands (2D-DWT failed when decoding) and
        frames (2D-DCT: frame 0 decoded with the tree of frame 1, RMSE
        103). Now the tree is in the code-stream. Huffman is lossless:
        the reconstruction is the one of TIFF.'''
        for T in (["-T", "2D-DCT"], ["-T", "2D-DWT", "-l", "3"]):
            with self.subTest(T=T):
                shutil.rmtree(self.dir)
                os.mkdir(self.dir)
                write_sequence(self.orig, N_ORIGINALS)
                huf = self.check_sequence(T + ["-c", "Huffman"], N=2, ext=".huf", exact_T=T[1])
                self.enc = os.path.join(self.dir, "tiff", "encoded")
                self.dec = os.path.join(self.dir, "tiff", "decoded.png")
                os.mkdir(os.path.dirname(self.enc))
                self.encode(*T, "-c", "TIFF", N=2)
                self.decode(*T, "-c", "TIFF")
                for i in range(2):
                    tiff = iio.imread(os.path.join(self.dir, "tiff", f"decoded_{i:04d}.png"))
                    self.assertTrue(np.array_equal(huf[i], tiff), f"frame {i}")
                self.enc = os.path.join(self.dir, "encoded")
                self.dec = os.path.join(self.dir, "decoded.png")

    def test_CBAHC(self):
        '''CBAHC wrote its metadata in /tmp/encoded_adaptive_huffman_tree.pkl.gz,
        shared by all the subbands and frames (2D-DWT failed when
        decoding: "Truncated bitstream"). CBAHC is lossless and slow:
        2 frames of 64x64 pixels, compared with TIFF.'''
        small = os.path.join(self.dir, "small")
        for i in range(2):
            iio.imwrite(f"{small}_{i:04d}.png", iio.imread(f"{self.orig}_{i:04d}.png")[100:164, 100:164])
        T = ["-T", "2D-DWT", "-l", "2"]
        decoded = {}
        for c in ("CBAHC", "TIFF"):
            enc = os.path.join(self.dir, f"enc_{c}")
            dec = os.path.join(self.dir, f"dec_{c}.png")
            III("encode", "-o", small, "-e", enc, *T, "-c", c)
            III("decode", "-e", enc, "-d", dec, *T, "-c", c)
            decoded[c] = [iio.imread(os.path.join(self.dir, f"dec_{c}_{i:04d}.png")) for i in range(2)]
        for i in range(2):
            self.assertTrue(np.array_equal(decoded["CBAHC"][i], decoded["TIFF"][i]), f"frame {i}")

    def test_README_2D_DWT_color_VQ_PNG(self):
        '''The original README example (K-means is random, so the
        reconstruction is not compared bit by bit).'''
        args = ["-T", "2D-DWT", "-l", "3", "-t", "YCrCb", "-a", "color-VQ", "-q", "16", "-f", "no_filter", "-c", "PNG"]
        decoded = self.check_sequence(args, N=2, ext=".png")
        for i in range(2):
            # One codebook per subband (1 + 3*levels) and frame, with different names.
            codebooks = [f for f in os.listdir(self.dir) if f.startswith(f"encoded_{i:04d}_") and f.endswith("_centroids.npz")]
            self.assertEqual(len(codebooks), 10, codebooks)
            x = iio.imread(os.path.join(self.dir, f"original_{i:04d}.png")).astype(float)
            rmse = np.sqrt(np.mean((decoded[i] - x) ** 2))
            self.assertLess(rmse, 30, f"frame {i}: RMSE={rmse}")

class Quantizers(III_TestCase):
    '''The quantizers that store side information (the codebook of
    VQ and color-VQ, the centroids and parameters of LloydMax) must
    use different files for each frame (and subband): before, the
    frames shared {encoded}_centroids.npz and were decoded with the
    codebook of the last frame.'''

    TRANSFORMS = [
        ["-T", "2D-DCT"],
        ["-T", "2D-KLT"],
        ["-T", "2D-MDCT"],
        ["-T", "2D-DWT", "-l", "3"],
        ["-T", "no_spatial_transform"],
    ]
    QUANTIZERS = {
        "VQ": ["-a", "VQ"],
        "color-VQ": ["-a", "color-VQ", "-q", "16"],
        "LloydMax": ["-a", "LloydMax", "-q", "16", "-m", "-2048", "-n", "2047"],
    }
    # Side information files of each quantizer.
    SIDE_INFO = {"VQ": r"_centroids\.npz", "color-VQ": r"_centroids\.npz",
                 "LloydMax": r"_(?:centroids_\d\.gz|params\.txt)"}

    def check(self, T, q, N=2):
        # Each subtest starts with an empty directory.
        shutil.rmtree(self.dir)
        os.mkdir(self.dir)
        write_sequence(self.orig, N_ORIGINALS)
        args = T + self.QUANTIZERS[q] + ["-c", "PNG"]
        decoded = self.check_sequence(args, N=N, ext=".png")
        side = re.compile(rf"^encoded_(\d{{4}})(?:_.*)?{self.SIDE_INFO[q]}$")
        per_frame = [[f for f in os.listdir(self.dir) if side.match(f) and side.match(f).group(1) == f"{i:04d}"] for i in range(N)]
        for i in range(N):
            self.assertTrue(per_frame[i], f"frame {i} has no side information files")
            # Same files (with another frame number) for every frame.
            self.assertEqual(sorted(f[12:] for f in per_frame[i]), sorted(f[12:] for f in per_frame[0]))
        shared = [f for f in os.listdir(self.dir) if re.match(rf"^encoded{self.SIDE_INFO[q]}$", f)]
        self.assertEqual(shared, [], "side information shared by all the frames")
        ref = video_frames(VIDEO, N)
        rmse = [np.sqrt(np.mean((decoded[i].astype(float) - ref[i]) ** 2)) for i in range(N)]
        # With a shared codebook only the last frame was right (RMSE
        # 79 vs 30 with 2D-DCT + VQ).
        self.assertLess(max(rmse), 1.5 * min(rmse) + 1, f"RMSE={rmse}")
        return decoded

    def test_VQ(self):
        for T in self.TRANSFORMS:
            with self.subTest(T=T):
                self.check(T, "VQ")

    def test_color_VQ(self):
        for T in self.TRANSFORMS:
            with self.subTest(T=T):
                self.check(T, "color-VQ")

    def test_LloydMax(self):
        for T in self.TRANSFORMS:
            with self.subTest(T=T):
                decoded = self.check(T, "LloydMax")
                # LloydMax is deterministic: each frame is decoded as
                # the 2D pipeline decodes it alone.
                for i in range(len(decoded)):
                    ref_dir = os.path.join(self.dir, f"ref_{i}")
                    os.mkdir(ref_dir)
                    args = T[2:] + self.QUANTIZERS["LloydMax"] + ["-c", "PNG"]
                    y_ref = reference_2D(T[1], args, os.path.join(self.dir, f"original_{i:04d}.png"), ref_dir)
                    self.assertTrue(np.array_equal(decoded[i], y_ref), f"frame {i} differs from the 2D pipeline")

    def test_2D_DWT_VQ_more_than_128_clusters(self):
        '''The indexes of the high-frequency subbands of 2D-DWT (+128)
        were always stored with 8 bits: with VQ and 129..255 clusters
        they overflowed silently (RMSE 28.7 with -q 200 vs 17.0 with
        -q 128). Now they are stored with 16 bits when needed.'''
        rmse = {}
        for q in (128, 200):
            args = ["-T", "2D-DWT", "-l", "3", "-a", "VQ", "-q", str(q), "-c", "PNG"]
            self.encode(*args, N=1)
            self.decode(*args)
            x = iio.imread(os.path.join(self.dir, "original_0000.png")).astype(float)
            y = iio.imread(os.path.join(self.dir, "decoded_0000.png"))
            rmse[q] = np.sqrt(np.mean((y - x) ** 2))
            bits = {open(os.path.join(self.dir, f), "rb").read()[24] for f in os.listdir(self.dir)
                    if re.match(r"^encoded_0000_(LH|HL|HH)_\d\.png$", f)}
            # 8 bits are enough for 128 clusters; 200 clusters need 16.
            self.assertEqual(16 in bits, q > 128, f"-q {q}: bit depths {bits}")
        self.assertLess(rmse[200], rmse[128], rmse)

    def test_LloydMax_out_of_range(self):
        '''2D-DWT + LloydMax with -m/-n smaller than the range of the
        LL subband (the 2D-DWT notebook example) used to fail with
        IndexError when decoding. Now the samples are saturated and a
        warning is shown.'''
        args = ["-T", "2D-DWT", "-l", "3", "-a", "LloydMax", "-q", "64", "-m", "-256", "-n", "255"]
        p = self.encode(*args, N=1)
        self.assertIn("saturated", p.stderr)
        self.decode(*args)
        self.assertEqual(indexes(self.dir, r"^decoded_(\d{4})\.png$"), [0])

class ColorTransforms(III_TestCase):
    '''-t selects the color transform of the spatial transforms
    (before, YCoCg was always used). 2D-LBT is not tested because it
    needs torch, that is not installed by requirements.txt.'''

    TRANSFORMS = {"2D-DCT": ["-T", "2D-DCT"], "2D-DWT": ["-T", "2D-DWT", "-l", "3"],
                  "2D-KLT": ["-T", "2D-KLT"], "2D-MDCT": ["-T", "2D-MDCT"],
                  "no_spatial_transform": ["-T", "no_spatial_transform"]}
    COLOR_TRANSFORMS = ["YCoCg", "YCrCb", "color-DCT", "no_color_transform"]

    def test_color_transforms(self):
        for name, T in self.TRANSFORMS.items():
            decoded = {}
            for t in self.COLOR_TRANSFORMS:
                with self.subTest(T=name, t=t):
                    shutil.rmtree(self.dir)
                    os.mkdir(self.dir)
                    write_sequence(self.orig, N_ORIGINALS)
                    decoded[t] = self.check_sequence(T + ["-t", t, "-c", "PNG"], N=1, ext=".png", exact_T=name)[0]
            # Each color transform gives a different reconstruction.
            for t in self.COLOR_TRANSFORMS[1:]:
                if t in decoded and "YCoCg" in decoded:
                    self.assertFalse(np.array_equal(decoded[t], decoded["YCoCg"]), f"{name}: -t {t} gives the same result as -t YCoCg")

class RateDistortion(III_TestCase):
    '''After decoding, video_coding.CoDec.bye() shows the BPP and the
    RMSE of the sequence.'''

    def values(self, stderr):
        rate = re.search(r"Rate: (\d+) bytes, ([\d.]+) bits/pixel", stderr)
        dist = re.search(r"Distortion: RMSE = ([\d.]+) \(frames: min ([\d.]+), max ([\d.]+)\)", stderr)
        J = re.search(r"J = R \+ D = ([\d.]+)", stderr)
        return rate, dist, J

    def test_BPP_and_RMSE(self):
        N = 3
        self.encode("-c", "PNG", N=N)
        p = self.decode("-c", "PNG")
        rate, dist, J = self.values(p.stderr)
        self.assertTrue(rate and dist and J, p.stderr[-2000:])
        # BPP: the one of the manifest (all the files of the frames).
        manifest = dict(l.strip().split("=", 1) for l in open(self.enc + "_III.txt") if "=" in l)
        self.assertEqual(int(rate.group(1)), int(manifest["total_output_bytes"]))
        self.assertAlmostEqual(float(rate.group(2)), float(manifest["BPP"]), places=3)
        # RMSE: square root of the mean squared error of all the samples
        # of all the frames (not the mean of the RMSE of the frames).
        MSEs = []
        for i in range(N):
            x = iio.imread(os.path.join(self.dir, f"original_{i:04d}.png")).astype(float)
            y = iio.imread(os.path.join(self.dir, f"decoded_{i:04d}.png")).astype(float)
            MSEs.append(np.mean((x - y) ** 2))
        self.assertAlmostEqual(float(dist.group(1)), np.sqrt(np.mean(MSEs)), places=3)
        self.assertAlmostEqual(float(dist.group(2)), min(np.sqrt(MSEs)), places=3)
        self.assertAlmostEqual(float(dist.group(3)), max(np.sqrt(MSEs)), places=3)
        self.assertAlmostEqual(float(J.group(1)), float(rate.group(2)) + float(dist.group(1)), places=3)

    def test_without_originals(self):
        self.encode(N=2)
        for i in range(2):
            os.remove(os.path.join(self.dir, f"original_{i:04d}.png"))
        p = self.decode()
        rate, dist, J = self.values(p.stderr)
        self.assertTrue(rate)
        self.assertIsNone(dist)
        self.assertIn("RMSE not computed", p.stderr)

class Behaviour(III_TestCase):

    def test_N_larger_than_the_sequence(self):
        p = self.encode(N=10)
        self.assertIn(f"only {N_ORIGINALS} images", p.stderr)
        self.decode()
        self.assertEqual(indexes(self.dir, r"^decoded_(\d{4})\.png$"), list(range(N_ORIGINALS)))

    def test_without_N_all_the_images_are_encoded(self):
        self.encode(N=None)
        self.assertEqual(indexes(self.dir, r"^encoded_(\d{4})\.tif$"), list(range(N_ORIGINALS)))

    def test_the_sequence_ends_at_the_first_gap(self):
        os.rename(os.path.join(self.dir, "original_0003.png"), os.path.join(self.dir, "original_0013.png"))
        p = self.encode(N=None)
        self.assertIn("original_0003.png not found", p.stderr)
        self.assertEqual(indexes(self.dir, r"^encoded_(\d{4})\.tif$"), [0, 1, 2])

    def test_input_pattern(self):
        '''-o can also be /dir/original_????.png or /dir/original_%04d.png.'''
        for pattern in ("original_????.png", "original_%04d.png"):
            with self.subTest(pattern=pattern):
                III("encode", "-o", os.path.join(self.dir, pattern), "-e", self.enc, "-N", 2)
                self.assertEqual(indexes(self.dir, r"^encoded_(\d{4})\.tif$"), [0, 1])

    def test_sequence_not_starting_at_0_is_an_error(self):
        os.remove(os.path.join(self.dir, "original_0000.png"))
        p = self.encode(N=None, check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("numbered from 0", p.stderr)

    def test_images_with_different_sizes_is_an_error(self):
        iio.imwrite(os.path.join(self.dir, "original_0001.png"), np.zeros((16, 16, 3), dtype=np.uint8))
        p = self.encode(N=2, check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("has dimensions", p.stderr)

    def test_decode_without_N_decodes_all_encoded_frames(self):
        self.encode(N=4)
        self.decode()  # Default -N is 20
        self.assertEqual(indexes(self.dir, r"^decoded_(\d{4})\.png$"), [0, 1, 2, 3])

    def test_old_files_are_removed(self):
        for fn in ("encoded_0099.tif", "encoded_0099_shape.bin", "decoded_0099.png"):
            open(os.path.join(self.dir, fn), "w").close()
        open(os.path.join(self.dir, "unrelated.txt"), "w").close()
        self.encode(N=2)
        self.assertEqual(indexes(self.dir, r"^encoded_(\d{4})\.tif$"), [0, 1])
        # The input images are never removed.
        self.assertEqual(indexes(self.dir, r"^original_(\d{4})\.png$"), list(range(N_ORIGINALS)))
        self.decode()
        self.assertEqual(indexes(self.dir, r"^decoded_(\d{4})\.png$"), [0, 1])
        self.assertTrue(os.path.exists(os.path.join(self.dir, "unrelated.txt")))

    def test_missing_encoded_frame_is_an_error(self):
        self.encode(N=3)
        os.remove(os.path.join(self.dir, "encoded_0001.tif"))
        p = self.decode(check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("Encoded frames [1] not found", p.stderr)

    def test_extra_encoded_frame_is_an_error(self):
        self.encode(N=2)
        shutil.copy(os.path.join(self.dir, "encoded_0001.tif"), os.path.join(self.dir, "encoded_0002.tif"))
        p = self.decode(check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("not included in the manifest", p.stderr)

    def test_decode_without_encode_is_an_error(self):
        open(os.path.join(self.dir, "decoded_0000.png"), "w").close()
        p = self.decode(check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("Manifest", p.stderr)
        # Old decoded frames do not survive a failed decoding.
        self.assertEqual(indexes(self.dir, r"^decoded_(\d{4})\.png$"), [])

    def test_entropy_codec_mismatch_is_an_error(self):
        self.encode("-c", "TIFF", N=1)
        p = self.decode("-c", "PNG", check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("entropy codec", p.stderr)

    def test_transform_mismatch_is_an_error(self):
        self.encode("-T", "2D-DCT", N=1)
        p = self.decode("-T", "2D-DWT", check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("-T 2D-DCT", p.stderr)

    def test_missing_input_is_an_error(self):
        p = III("encode", "-o", os.path.join(self.dir, "nothing"), "-e", self.enc, check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("No input images", p.stderr)

    def test_missing_output_directory_is_an_error(self):
        p = III("encode", "-o", self.orig, "-e", os.path.join(self.dir, "no", "encoded"), "-N", 1, check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("does not exist", p.stderr)

    def test_transform_without_encode_fn_is_an_error(self):
        p = self.encode("-T", "YCoCg", N=1, check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("does not implement encode_fn", p.stderr)

    def test_2D_codec_error_is_reported(self):
        '''An error inside the image codecs (here, the codebook of a
        frame has been deleted) must be reported by III.'''
        vq = ["-T", "2D-DCT", "-a", "VQ", "-c", "PNG"]
        self.encode(*vq, N=2)
        os.remove(os.path.join(self.dir, "encoded_0001_centroids.npz"))
        p = self.decode(*vq, check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("Error decoding frame 1 with 2D-DCT", p.stderr)
        self.assertNotIn("Traceback", p.stderr)

class DefaultPaths(unittest.TestCase):
    '''Default names: /tmp/original_NNNN.png, /tmp/encoded_NNNN.tif
    and /tmp/decoded_NNNN.png. To avoid overwriting the
    /tmp/original_NNNN.png images of the user, the input sequence is
    given with -o.'''

    def test_default_input(self):
        code = "import sys; sys.argv = ['III.py', 'encode']; import III; print(III.parser.parser.parse_known_args()[0].original)"
        p = subprocess.run([PYTHON, "-c", code], cwd=SRC, capture_output=True, text=True, check=True)
        self.assertEqual(p.stdout.split()[-1], "/tmp/original")

    def test_defaults(self):
        d = tempfile.mkdtemp(prefix="test_III_")
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        write_sequence(os.path.join(d, "original"), 3)
        III("encode", "-o", os.path.join(d, "original"))
        for i in range(3):
            self.assertTrue(os.path.isfile(f"/tmp/encoded_{i:04d}.tif"))
        self.assertEqual(indexes("/tmp", r"^encoded_(\d{4})\.tif$"), [0, 1, 2])
        III("decode")
        self.assertEqual(indexes("/tmp", r"^decoded_(\d{4})\.png$"), [0, 1, 2])
        for i in range(3):
            self.assertEqual(iio.imread(f"/tmp/decoded_{i:04d}.png").shape, VIDEO_SHAPE)

@unittest.skipUnless(COMPAT or "--compat" in sys.argv, "use --compat")
class Compatibility(unittest.TestCase):
    '''D. The image examples of the notebooks (run with the local src/
    and with the src/ of git HEAD) give the same results.'''

    # (encode args, decode args, deterministic?) as in the notebooks.
    # "fixed" = it did not work in the reference version (only the
    # local version is run).
    IMAGE_EXAMPLES = [
        ("PNG.py", [], [], True),
        ("TIFF.py", [], [], True),
        ("2D-DCT.py", [], [], True),
        ("2D-DWT.py", [], [], True),
        ("2D-DWT.py", ["-q", "64"], ["-q", "64"], True),
        ("YCrCb.py", ["-q", "32"], ["-q", "32"], True),
        ("YCoCg.py", [], [], True),
        ("deadzone.py", [], [], True),
        ("deadzone.py", ["-q", "64", "-c", "PNG"], ["-q", "64", "-c", "PNG"], True),
        ("no_filter.py", ["-c", "PNG"], ["-c", "PNG"], True),
        ("LloydMax.py", ["-q", "64", "-c", "PNG"], ["-q", "64", "-c", "PNG"], True),
        ("color-VQ.py", [], [], True),
        ("color-VQ.py", ["-q", "16"], ["-q", "16"], True),
        ("color-VQ.py", ["-q", "16"], ["-q", "16", "-f", "gaussian_blur", "-s", "5"], True),
        ("deadzone.py", [], ["-f", "gaussian_blur", "-s", "5"], True),
        ("LloydMax.py", [], ["-f", "gaussian_blur", "-s", "5"], True),
        ("LloydMax.py", ["-q", "64", "-c", "PNM"], ["-q", "64", "-c", "PNM"], True),
        ("VQ.py", [], [], False),
        ("VQ.py", [], ["-f", "gaussian_blur", "-s", "5"], False),
        ("Huffman.py", [], [], True),
        ("deadzone.py", ["-c", "Huffman"], ["-c", "Huffman"], True),
        # Notebooks that use VQ or LloydMax after a transform.
        ("2D-DCT.py", ["-a", "LloydMax", "-m", "-2048", "-n", "2047"], ["-a", "LloydMax", "-m", "-2048", "-n", "2047"], True),
        ("2D-DCT.py", ["-a", "VQ"], ["-a", "VQ"], False),
        ("2D-MDCT.py", [], [], True),
        ("2D-MDCT.py", ["-a", "LloydMax", "-m", "-2048", "-n", "2047"], ["-a", "LloydMax", "-m", "-2048", "-n", "2047"], True),
        ("YCoCg.py", ["-a", "VQ", "-q", "32"], ["-a", "VQ", "-q", "32", "-f", "gaussian_blur", "-s", "5"], False),
        ("YCoCg.py", ["-a", "LloydMax", "-q", "32", "-m", "-128", "-n", "127"], ["-a", "LloydMax", "-q", "32", "-m", "-128", "-n", "127"], True),
        ("YCrCb.py", ["-a", "VQ", "-c", "Huffman"], ["-a", "VQ", "-c", "Huffman"], False),
        ("YCrCb.py", ["-a", "LloydMax"], ["-a", "LloydMax"], True),
        ("no_color_transform.py", ["-a", "VQ", "-q", "32"], ["-a", "VQ", "-q", "32"], False),
        ("no_color_transform.py", ["-a", "LloydMax", "-q", "32"], ["-a", "LloydMax", "-q", "32"], True),
        ("color-DCT.py", ["-a", "VQ", "-b", "8", "-q", "32"], ["-a", "VQ", "-b", "8", "-q", "32", "-f", "gaussian_blur", "-s", "5"], False),
        # Failed (IndexError) before LloydMax saturated the samples out of [-m, -n].
        ("color-DCT.py", ["-a", "LloydMax", "-q", "16", "-m", "0", "-n", "511"], ["-a", "LloydMax", "-q", "16", "-m", "0", "-n", "511"], "fixed"),
    ]

    @classmethod
    def setUpClass(cls):
        cls.head = tempfile.mkdtemp(prefix="test_III_HEAD_")
        archive = subprocess.run(["git", "archive", COMPAT_REF, "src"], cwd=os.path.dirname(SRC), capture_output=True, check=True).stdout
        tar_fn = os.path.join(cls.head, "src.tar")
        with open(tar_fn, "wb") as f:
            f.write(archive)
        with tarfile.open(tar_fn) as t:
            t.extractall(cls.head, filter="data")
        cls.head_src = os.path.join(cls.head, "src")
        # K-means (color-VQ) uses the global NumPy generator: seed it
        # in both versions so that their results can be compared.
        seed_dir = os.path.join(cls.head, "seed")
        os.mkdir(seed_dir)
        with open(os.path.join(seed_dir, "sitecustomize.py"), "w") as f:
            f.write("import numpy\nnumpy.random.seed(0)\n")
        cls.env = dict(os.environ, PYTHONPATH=seed_dir)
        with av.open(VIDEO) as c:
            img = next(c.decode(video=0)).to_image().convert("RGB")
        img.save("/tmp/original.png")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.head, ignore_errors=True)

    def run_example(self, src, script, enc_args, dec_args):
        for fn in glob.glob("/tmp/encoded*") + glob.glob("/tmp/decoded.png"):
            os.remove(fn)
        run(script, "encode", *enc_args, cwd=src, env=self.env)
        run(script, "decode", *dec_args, cwd=src, env=self.env)
        return iio.imread("/tmp/decoded.png")

    def test_image_examples(self):
        for script, enc_args, dec_args, deterministic in self.IMAGE_EXAMPLES:
            with self.subTest(script=script, args=enc_args):
                y_new = self.run_example(SRC, script, enc_args, dec_args)
                if deterministic == "fixed":
                    continue
                y_head = self.run_example(self.head_src, script, enc_args, dec_args)
                self.assertEqual(y_new.shape, y_head.shape)
                if deterministic:
                    self.assertTrue(np.array_equal(y_new, y_head))

if __name__ == "__main__":
    if "--video" in sys.argv:
        i = sys.argv.index("--video")
        VIDEO = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        with av.open(VIDEO) as c:
            VIDEO_SHAPE = (c.streams.video[0].height, c.streams.video[0].width, 3)
    if "--ref" in sys.argv:
        i = sys.argv.index("--ref")
        COMPAT_REF = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    if "--compat" in sys.argv:
        COMPAT = True
        sys.argv.remove("--compat")
    if not os.path.isfile(VIDEO):
        sys.exit(f"Input video {VIDEO} not found (wget http://www.hpca.ual.es/~vruiz/videos/mobile_352x288x30x420x300.mp4 -P /tmp/)")
    unittest.main(verbosity=2)
