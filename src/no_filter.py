'''Filter's common interface.'''

import logging
import main
with open("/tmp/description.txt", 'w') as f:
    f.write(__doc__)
import importlib
import cv2
import parser
default_filter_size = 5

default_EIC = "TIFF"

# Encoder parser
parser.parser_encode.add_argument("-c", "--entropy_image_codec", help=f"Entropy Image Codec (default: {default_EIC})", default=default_EIC) # Se puede quitar?

# Decoder parser
parser.parser_decode.add_argument("-c", "--entropy_image_codec", help=f"Entropy Image Codec (default: {default_EIC})", default=default_EIC)

args = parser.parser.parse_known_args()[0]
# Names of -c that are not the name of the module of the codec. The
# zlib codec is z_lib.py because "zlib" is a module of the Python
# standard library (with -c zlib, that module was imported).
EIC_ALIASES = {"zlib": "z_lib"}
EC = importlib.import_module(EIC_ALIASES.get(args.entropy_image_codec, args.entropy_image_codec))
if not hasattr(EC, "CoDec"):
    raise ImportError(f"\"{args.entropy_image_codec}\" ({EC.__file__}) is not a VCF entropy codec (it does not define CoDec)")

class CoDec(EC.CoDec):

    def __init__(self, args):
        logging.debug(f"trace args={args}")
        super().__init__(args)
        logging.debug(f"args = {self.args}")
        self.args = args

    def filter(self, img):
        logging.debug(f"trace y={img}")
        logging.info("no filter")
        return img

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
