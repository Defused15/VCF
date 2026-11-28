'''Tests of III.py (run from src/):

    python test_III.py                # A, B, C and error handling
    python test_III.py --compat       # also D (compatibility with git HEAD)
    python test_III.py --compat --ref <commit>  # ... with another version
    python test_III.py --video <fn>   # use another input video

Most tests work in temporary directories (using -e and -d), except
DefaultPaths, which checks the default /tmp/encoded_NNNN.png and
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

class III_TestCase(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="test_III_")
        self.enc = os.path.join(self.dir, "encoded")
        self.dec = os.path.join(self.dir, "decoded.png")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def encode(self, *args, N=4, check=True):
        return III("encode", "-o", VIDEO, "-e", self.enc, "-N", N, *args, check=check)

    def decode(self, *args, check=True):
        return III("decode", "-e", self.enc, "-d", self.dec, *args, check=check)

    def check_sequence(self, codec_args, N, ext, exact_T=None):
        '''A, B and C for one configuration.'''
        self.encode(*codec_args, N=N)
        # A. One original and one code-stream per frame, numbered 0..N-1.
        self.assertEqual(indexes(self.dir, r"^original_(\d{4})\.png$"), list(range(N)))
        self.assertEqual(indexes(self.dir, rf"^encoded_(\d{{4}})(?:_.*)?{re.escape(ext)}$")[-1], N - 1)
        self.assertEqual(sorted(set(indexes(self.dir, rf"^encoded_(\d{{4}})(?:_.*)?{re.escape(ext)}$"))), list(range(N)))
        # A. Original order: frame i of III is frame i of the video.
        ref = video_frames(VIDEO, N)
        for i in range(N):
            self.assertTrue(np.array_equal(iio.imread(os.path.join(self.dir, f"original_{i:04d}.png")), ref[i]), f"frame {i} out of order")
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

class Behaviour(III_TestCase):

    def test_N_larger_than_video(self):
        short = os.path.join(self.dir, "short.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", VIDEO, "-frames:v", "3", "-c:v", "libx264", "-qp", "0", short], check=True)
        p = III("encode", "-o", short, "-e", self.enc, "-N", 10)
        self.assertIn("only 3 frames", p.stderr)
        self.decode()
        self.assertEqual(indexes(self.dir, r"^decoded_(\d{4})\.png$"), [0, 1, 2])

    def test_decode_without_N_decodes_all_encoded_frames(self):
        self.encode(N=4)
        self.decode()  # Default -N is 20
        self.assertEqual(indexes(self.dir, r"^decoded_(\d{4})\.png$"), [0, 1, 2, 3])

    def test_old_files_are_removed(self):
        for fn in ("encoded_0099.tif", "encoded_0099_shape.bin", "original_0099.png", "decoded_0099.png"):
            open(os.path.join(self.dir, fn), "w").close()
        open(os.path.join(self.dir, "unrelated.txt"), "w").close()
        self.encode(N=2)
        self.assertEqual(indexes(self.dir, r"^encoded_(\d{4})\.tif$"), [0, 1])
        self.assertEqual(indexes(self.dir, r"^original_(\d{4})\.png$"), [0, 1])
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
        p = III("encode", "-o", os.path.join(self.dir, "nothing.mp4"), "-e", self.enc, check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("not found", p.stderr)

    def test_missing_output_directory_is_an_error(self):
        p = III("encode", "-o", VIDEO, "-e", os.path.join(self.dir, "no", "encoded"), "-N", 1, check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("does not exist", p.stderr)

    def test_transform_without_encode_fn_is_an_error(self):
        p = self.encode("-T", "no_spatial_transform", N=1, check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("does not implement encode_fn", p.stderr)

    def test_2D_codec_error_is_reported(self):
        '''2D-DWT + LloydMax fails inside the image codecs (also with a
        single image) when decoding. III must report it.'''
        lloyd = ["-T", "2D-DWT", "-l", 3, "-a", "LloydMax", "-q", 64, "-m", -256, "-n", 255]
        self.encode(*lloyd, N=1)
        p = self.decode(*lloyd, check=False)
        self.assertEqual(p.returncode, 1)
        self.assertIn("Error decoding frame 0 with 2D-DWT", p.stderr)
        self.assertNotIn("Traceback", p.stderr)

class DefaultPaths(unittest.TestCase):
    '''Default names: /tmp/encoded_NNNN.<ext> and /tmp/decoded_NNNN.png.'''

    def test_defaults(self):
        III("encode", "-o", VIDEO, "-N", 3, "-c", "PNG")
        for i in range(3):
            self.assertTrue(os.path.isfile(f"/tmp/encoded_{i:04d}.png"))
        self.assertEqual(indexes("/tmp", r"^encoded_(\d{4})\.png$"), [0, 1, 2])
        III("decode", "-c", "PNG")
        self.assertEqual(indexes("/tmp", r"^decoded_(\d{4})\.png$"), [0, 1, 2])
        for i in range(3):
            self.assertEqual(iio.imread(f"/tmp/decoded_{i:04d}.png").shape, VIDEO_SHAPE)

@unittest.skipUnless(COMPAT or "--compat" in sys.argv, "use --compat")
class Compatibility(unittest.TestCase):
    '''D. The image examples of the notebooks (run with the local src/
    and with the src/ of git HEAD) give the same results.'''

    # (encode args, decode args, deterministic?) as in the notebooks.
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
