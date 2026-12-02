'''Compute the Rate/Distortion Efficiency (J=R+D).'''

import os
import io
from skimage import io as skimage_io # pip install scikit-image
import argparse
import numpy as np
from PIL import Image
#import urllib
import urllib.request
import glob
import sys

def calculate_rmse(image1_path, image2_path):

    """
    Reads two images and computes the Root Mean Square Error (RMSE) 
    between them, assuming they have the same dimensions.
    """
    
    try:
        img1 = Image.open(image1_path)
    except FileNotFoundError as e:
        req = urllib.request.Request(image1_path, method='HEAD')
        f = urllib.request.urlopen(req)
        input_size = int(f.headers['Content-Length'])
        img1 = skimage_io.imread(image1_path) # https://scikit-image.org/docs/stable/api/skimage.io.html#skimage.io.imread

    img2 = Image.open(image2_path)

    # 2. Convert images to NumPy arrays
    arr1 = np.array(img1, dtype=np.float32)
    arr2 = np.array(img2, dtype=np.float32)

    # 3. Check for matching dimensions
    if arr1.shape != arr2.shape:
        # Before, None was returned, and main() failed unpacking it
        # (TypeError: cannot unpack non-iterable NoneType object).
        sys.exit(f"RDE: Error: the images have different shapes ({image1_path}: {arr1.shape}, {image2_path}: {arr2.shape})")

    # 4. Compute the difference
    difference = arr1 - arr2

    # 5. Compute the Squared Error (SE)
    # The **2 operator performs element-wise squaring
    squared_error = difference**2

    # 6. Compute the Mean Squared Error (MSE)
    # The .mean() function calculates the average of all elements in the array
    mse = squared_error.mean()

    # 7. Compute the Root Mean Square Error (RMSE)
    # np.sqrt() calculates the square root
    rmse = np.sqrt(mse)

    return rmse, arr1.shape

'''
def __get_file_size(file_path):
    file_size = 0
    try:
        file_size = os.path.getsize(file_path)
    except FileNotFoundError as e:
        req = urllib.request.Request(file_path, method='HEAD')
        f = urllib.request.urlopen(req)
        file_size = int(f.headers['Content-Length'])
    finally:
        return file_size
'''

def get_file_size(file_path):
    if file_path.startswith(("http://", "https://")):
        req = urllib.request.Request(file_path, method="HEAD")
        with urllib.request.urlopen(req) as f:
            content_length = f.headers.get("Content-Length")
            if content_length is None:
                raise ValueError(f"Server did not provide Content-Length for {file_path}")
            return int(content_length)

    return os.path.getsize(file_path)
    
def codestream_files(codestream, exclude=()):
    '''Files of the code-stream <codestream>. The codecs write
    <prefix><extension> (for example, /tmp/encoded.tif) and side
    information in <prefix>_<something> (/tmp/encoded_shape.bin,
    /tmp/encoded_centroids.npz, the subbands of 2D-DWT, ...). <prefix>
    is <codestream> without a final "*" and without the extension of
    its file name (only of the file name: the directories can contain
    dots). Other files that only start with <prefix> (for example,
    /tmp/encoded2.tif) are not included, nor the files in
    <exclude> (the original and the decoded images).'''
    prefix = codestream.rstrip("*")
    directory, filename = os.path.split(prefix)
    prefix = os.path.join(directory, os.path.splitext(filename)[0])
    escaped = glob.escape(prefix)
    files = set(glob.glob(escaped + ".*")) | set(glob.glob(escaped + "_*"))
    exclude = {os.path.abspath(f) for f in exclude}
    return sorted(f for f in files
                  if os.path.isfile(f) and os.path.abspath(f) not in exclude)

def main():
    # 1. Setup Argument Parser 
    parser = argparse.ArgumentParser(
        description="Compute the rate/distortion efficiency (J=R+D)."
    )

    parser.add_argument(
        "-o", "--original",
        type=str, help="Original image (default: %(default)s)", default="/tmp/original.png")

    parser.add_argument(
        "-c", "--codestream",
        type=str, help="Codestream (default: %(default)s)", default="/tmp/encoded*")

    parser.add_argument(
        "-d", "--decoded",
        type=str, help="Decoded image (default: %(default)s)", default="/tmp/decoded.png")

    args = parser.parse_args()

    RMSE, shape = calculate_rmse(args.original, args.decoded)
    original_bytes = get_file_size(args.original)
    #codestream_bytes = get_file_size(args.codestream)
    files = codestream_files(args.codestream, exclude=(args.original, args.decoded))
    codestream_bytes = 0
    for i in files:
        file_length = get_file_size(i)
        print("RDE: Code-stream file:", i, "length:", file_length) 
        codestream_bytes += file_length

    decoded_bytes = get_file_size(args.decoded)
    number_of_pixels = shape[0]*shape[1]
    original_bpp = original_bytes*8/number_of_pixels
    codestream_bpp = codestream_bytes*8/number_of_pixels
    decoded_bpp = decoded_bytes*8/number_of_pixels
    print("RDE: Original image:", args.original, original_bytes, f"bytes ({original_bpp:.2f}) bits/pixel")
    print("RDE: Code-stream:", files, codestream_bytes, f"bytes ({codestream_bpp:.2f}) bits/pixel")
    print("RDE: Decoded image:", args.decoded, decoded_bytes, f"bytes ({decoded_bpp:.2f}) bits/pixel")
    
    print("RDE: Images shape:", shape)
    print(f"RDE: Distortion (RMSE): {RMSE:.2f}")
    #number_of_output_bytes = get_file_size(args.codestream)
    #number_of_output_bits = number_of_output_bytes*8
    #number_of_pixels = shape[0]*shape[1]
    #BPP = number_of_output_bits/number_of_pixels
    #print(f"Rate (bits/pixel): {BPP:.2f}")
    J = codestream_bpp + RMSE
    print(f"RDE: J = R + D = {J:.2f}")

if __name__ == "__main__":
    main()
