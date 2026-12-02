'''Motion PNG (MPNG): lossless video coding, each image of a sequence is encoded independently with PNG.

It is the lossless reference of the video codecs (III, IPP, ...): it
uses the same conventions (see video_coding.py) and shows the rate
(BPP) of the sequence after decoding (RMSE = 0).

  encode: <-o>_NNNN.png -> <-e>_NNNN.png (+ manifest <-e>_MPNG.txt)
  decode: <-e>_NNNN.png -> <-d without extension>_NNNN.png
'''

import sys
import os
import logging
import imageio.v3 as iio
import main
import parser
import video_coding as EVC
import PNG

parser.parser_encode.add_argument("-N", "--number_of_frames", type=parser.int_or_str, help="Number of images to encode (default: all the images of the input sequence)", default=None)
parser.parser_encode.set_defaults(original=EVC.ORIGINAL_PREFIX)
for action in parser.parser_encode._actions:
    if action.dest == "original":
        action.help = f"Prefix of the input sequence of PNG images (default: {EVC.ORIGINAL_PREFIX}). Image i is read from <prefix>_%%0{EVC.FRAME_DIGITS}d.png"
    elif action.dest == "encoded":
        action.help = f"Prefix of the output code-streams (default: {EVC.ENCODED_PREFIX}). Frame i is written to <prefix>_%%0{EVC.FRAME_DIGITS}d.png"
for action in parser.parser_decode._actions:
    if action.dest == "encoded":
        action.help = f"Prefix of the input code-streams (default: {EVC.ENCODED_PREFIX})"
    elif action.dest == "decoded":
        action.help = f"Output images (default: {EVC.DECODED_PREFIX}.png). Frame i is written to <decoded without extension>_%%0{EVC.FRAME_DIGITS}d.png"

MPNG_Error = EVC.Error
MANIFEST_REQUIRED_KEYS = ("N_frames", "height", "width")

class CoDec(EVC.CoDec):

    def __init__(self, args):
        logging.debug("trace")
        super().__init__(args)
        self.png = PNG.CoDec(args)
        self.encoded_prefix = args.encoded
        self.manifest_fn = EVC.manifest_name(self.encoded_prefix, "MPNG")

    def encode(self):
        logging.debug("trace")
        in_prefix = EVC.sequence_prefix(self.args.original)
        N = self.args.number_of_frames
        if N is not None and (not isinstance(N, int) or N <= 0):
            raise MPNG_Error(f"The number of frames (-N) must be a positive integer (current value: {N})")
        out_dir = os.path.dirname(self.encoded_prefix) or "."
        if not os.path.isdir(out_dir):
            raise MPNG_Error(f"Output directory {out_dir} does not exist")
        indexes = EVC.list_sequence_images(in_prefix)
        N_available = next((i for i, j in enumerate(indexes) if i != j), len(indexes))
        if N_available == 0:
            raise MPNG_Error(f"{EVC.frame_name(in_prefix, 0)}.png not found (the input images must be numbered from 0)")
        N = N_available if N is None else min(N, N_available)

        EVC.check_distinct_prefixes(self.encoded_prefix, {"the input sequence (-o)": in_prefix})
        EVC.remove_frame_files(self.encoded_prefix)

        height = width = None
        for i in range(N):
            original_fn = EVC.frame_name(in_prefix, i) + ".png"
            img = iio.imread(original_fn)
            if height is None:
                height, width = img.shape[:2]
            elif img.shape[:2] != (height, width):
                raise MPNG_Error(f"{original_fn} has dimensions {img.shape[:2]} but the previous images have {(height, width)}")
            self.total_input_size += os.path.getsize(original_fn)
            encoded_fn = EVC.frame_name(self.encoded_prefix, i)
            logging.info(f"Encoding frame {i} ({original_fn}) into {encoded_fn}.png")
            self.total_output_size += self.png.encode_write_fn(self.png.compress(img), encoded_fn)

        BPP = self.total_output_size*8/(N*height*width)
        EVC.write_manifest(self.manifest_fn, {
            "N_frames": N,
            "height": height,
            "width": width,
            "original": in_prefix,
            "total_output_bytes": self.total_output_size,
            "BPP": BPP,
            "command": " ".join(sys.argv[1:]),
        })
        logging.info(f"Encoded {N} frames ({width}x{height}) into {self.total_output_size} bytes ({BPP} bits/pixel)")
        return self.total_output_size

    def decode(self):
        logging.debug("trace")
        decoded_prefix = os.path.splitext(self.args.decoded)[0]
        out_dir = os.path.dirname(decoded_prefix) or "."
        if not os.path.isdir(out_dir):
            raise MPNG_Error(f"Output directory {out_dir} does not exist")
        info = EVC.read_manifest(self.manifest_fn, MANIFEST_REQUIRED_KEYS, "MPNG.py")
        EVC.check_distinct_prefixes(decoded_prefix, {
            "the code-stream (-e)": self.encoded_prefix,
            "the original sequence": info.get("original")})
        EVC.remove_frame_files(decoded_prefix)

        N_frames = int(info["N_frames"])
        for i in range(N_frames):
            encoded_fn = EVC.frame_name(self.encoded_prefix, i)
            decoded_fn = EVC.frame_name(decoded_prefix, i) + ".png"
            if not os.path.isfile(encoded_fn + ".png"):
                raise MPNG_Error(f"Encoded frame {encoded_fn}.png not found")
            logging.info(f"Decoding frame {i} ({encoded_fn}.png) into {decoded_fn}")
            img = self.png.decompress(self.png.decode_read_fn(encoded_fn))
            self.total_output_size += self.png.decode_write_fn(img, decoded_fn)

        # Used by video_coding.CoDec.bye() to show the BPP and the RMSE.
        self.N_frames = N_frames
        self.height, self.width = int(info["height"]), int(info["width"])
        self.decoded_prefix = decoded_prefix
        self.original_prefix = info.get("original")
        logging.info(f"Decoded {N_frames} frames ({self.width}x{self.height})")
        return self.total_output_size

if __name__ == "__main__":
    try:
        main.main(parser.parser, logging, CoDec)
    except MPNG_Error as e:
        logging.debug("MPNG error", exc_info=True)
        logging.error(e)
        sys.exit(1)
