'''Exploiting spatial redundancy with the 2D Karhunen-Loève Transform (KLT) of constant block size.

The transform (the eigenvectors of the covariance matrix of the blocks
of the image) maximizes the energy compaction. It is computed for each
image and sent to the decoder as side information.
'''

import numpy as np
import logging
import main
import os

import parser
import importlib
import struct
import urllib.parse
import cv2

# Color transforms
# pip install "color_transforms @ git+https://github.com/vicente-gonzalez-ruiz/color_transforms"
import color_transform_functions # from_RGB() and to_RGB() depend on -t

# DCT2D functions used to reorder the coefficients in subbands
# pip install "DCT2D @ git+https://github.com/vicente-gonzalez-ruiz/DCT2D"
from DCT2D.block_DCT import get_subbands  # type: ignore
from DCT2D.block_DCT import get_blocks  # type: ignore

# Default parameters
default_block_size = 8
default_CT = "YCoCg"
perceptual_quantization = False
disable_subbands = False

parser.parser_encode.add_argument("-B", "--block_size", type=parser.int_or_str, help=f"Block size (default: {default_block_size})", default=default_block_size)
parser.parser_encode.add_argument("-t", "--color_transform", type=parser.int_or_str, help=f"Color transform (default: \"{default_CT}\")", default=default_CT)
parser.parser_encode.add_argument("-x", "--disable_subbands", action='store_true', help=f"Disable the coefficients reordering in subbands (default: \"{disable_subbands}\")", default=disable_subbands)

parser.parser_decode.add_argument("-B", "--block_size", type=parser.int_or_str, help=f"Block size (default: {default_block_size})", default=default_block_size)
parser.parser_decode.add_argument("-t", "--color_transform", type=parser.int_or_str, help=f"Color transform (default: \"{default_CT}\")", default=default_CT)
parser.parser_decode.add_argument("-x", "--disable_subbands", action='store_true', help=f"Disable the coefficients reordering in subbands (default: \"{disable_subbands}\")", default=disable_subbands)


args = parser.parser.parse_known_args()[0]
CT = importlib.import_module(args.color_transform)
# Color transform selected with -t (before, YCoCg was always used).
from_RGB, to_RGB = color_transform_functions.get(args.color_transform, CT)

class LBT_Autoencoder:
    """
    Linear transform learned from the data (KLT - Karhunen-Loève Transform)
    that maximizes the coding gain (energy compaction).

    The KLT decorrelates the data and concentrates the energy in a few coefficients,
    improving the compression ratio with respect to fixed transforms such as the DCT.
    """
    def __init__(self, block_size):
        """
        Initializes the transform for a given block size.

        Parameters:
            block_size: Block size (a positive integer)

        Raises:
            ValueError: If block_size is not a positive integer
        """
        if not isinstance(block_size, (int, np.integer)):
            raise ValueError(f"block_size must be an integer, received: {type(block_size)}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, received: {block_size}")

        self.block_size = block_size
        self.input_dim = block_size * block_size
        self.weights = None  # Learned transform matrix (forward weights)

    def train(self, patches):
        """
        Learns the optimal weights from the patches of the image.

        Uses Principal Component Analysis (PCA) / the Karhunen-Loève Transform
        to find the eigenvectors of the covariance matrix of the data.
        These eigenvectors are the orthogonal basis that maximizes the energy compaction.

        Parameters:
            patches: array of shape (N_patches, block_size, block_size) or (N_patches, input_dim)

        Raises:
            TypeError: If patches is not a numpy array
            ValueError: If patches has an incompatible shape
            np.linalg.LinAlgError: If the covariance matrix is singular
        """
        try:
            # Check the type of the input
            if not isinstance(patches, np.ndarray):
                raise TypeError(f"patches must be a numpy array, received: {type(patches)}")

            # Check the number of dimensions
            if patches.ndim not in [2, 3]:
                raise ValueError(f"patches must have 2 or 3 dimensions, received: {patches.ndim}")

            # Flatten the patches if needed
            if patches.ndim == 3:
                N, H, W = patches.shape
                if H != self.block_size or W != self.block_size:
                    raise ValueError(f"Expected block shape: ({self.block_size}, {self.block_size}), received: ({H}, {W})")
                X = patches.reshape(-1, self.input_dim)
            else:
                X = patches
                if X.shape[1] != self.input_dim:
                    raise ValueError(f"Expected dimension: {self.input_dim}, received: {X.shape[1]}")

            # Check the number of patches. With a single patch the
            # covariance cannot be computed (np.cov() returns NaN, and
            # the eigendecomposition failed): the identity is used
            # instead (no decorrelation, but a valid orthonormal basis).
            if X.shape[0] < 2:
                logging.warning(f"Too few patches ({X.shape[0]}) to compute the covariance: using the identity as the KLT basis")
                self.weights = np.eye(self.input_dim)
                return

            # Check that the data are valid
            if np.any(np.isnan(X)) or np.any(np.isinf(X)):
                raise ValueError("The patches contain NaN or infinite values")

            # Covariance matrix: C = (X^T * X) / N
            # The covariance describes how the variance is distributed in the data
            C = np.cov(X, rowvar=False)

            # Check the covariance
            if C.ndim != 2 or C.shape[0] != C.shape[1]:
                raise ValueError(f"The covariance must be square, shape: {C.shape}")

            # Eigendecomposition
            # eigh is used for symmetric/Hermitian matrices (the covariance is)
            # It returns the eigenvalues (w) and the eigenvectors (v) in ascending order
            w, v = np.linalg.eigh(C)

            # Check the results of eigh
            if np.any(np.isnan(w)) or np.any(np.isnan(v)):
                raise np.linalg.LinAlgError("The eigendecomposition produced NaN")

            # Sort the eigenvectors by descending eigenvalue (higher energy first)
            # Large eigenvalues correspond to directions with high variance
            idx = np.argsort(w)[::-1]
            self.weights = v[:, idx].T  # The rows are the eigenvectors. Shape: (D, D)

            logging.debug(f"KLT computed from {X.shape[0]} patches of {self.block_size}x{self.block_size}")

        except TypeError as e:
            logging.error(f"Type error in train: {e}")
            raise
        except ValueError as e:
            logging.error(f"Value error in train: {e}")
            raise
        except np.linalg.LinAlgError as e:
            logging.error(f"Linear algebra error in train: {e}")
            raise

    def set_weights(self, weights):
        """
        Sets the weights of the transform.

        Parameters:
            weights: Weights matrix of shape (input_dim, input_dim)

        Raises:
            TypeError: If weights is not a numpy array
            ValueError: If weights has a wrong shape
        """
        if not isinstance(weights, np.ndarray):
            raise TypeError(f"weights must be a numpy array, received: {type(weights)}")

        if weights.shape != (self.input_dim, self.input_dim):
            raise ValueError(f"weights must have shape ({self.input_dim}, {self.input_dim}), received: {weights.shape}")

        if np.any(np.isnan(weights)) or np.any(np.isinf(weights)):
            raise ValueError("weights contains NaN or infinite values")

        self.weights = weights
        logging.debug(f"Transform weights set")

    def get_weights(self):
        """
        Returns the learned weights of the transform.

        Returns:
            Weights matrix, or None if it has not been trained

        Raises:
            RuntimeError: If the weights are requested before training
        """
        if self.weights is None:
            raise RuntimeError("The weights have not been initialized. Train the transform first.")
        return self.weights

    def forward(self, patches):
        """
        Forward step (encode / transform).
        Applies the learned KLT to the patches.

        Input: array of shape (N, block_size, block_size)
        Output: array of shape (N, block_size, block_size) with the transform coefficients

        Raises:
            RuntimeError: If the transform has not been trained
            ValueError: If the shape of the patches is wrong
        """
        if self.weights is None:
            raise RuntimeError("Autoencoder no entrenado. Ejecute train() primero.")

        try:
            if patches.ndim != 3:
                raise ValueError(f"patches must be 3D, received: {patches.ndim}D")

            N, H, W = patches.shape
            if H != self.block_size or W != self.block_size:
                raise ValueError(f"Expected block shape: ({self.block_size}, {self.block_size}), received: ({H}, {W})")

            X = patches.reshape(N, -1)  # (N, D)

            # Check NaN/Inf
            if np.any(np.isnan(X)) or np.any(np.isinf(X)):
                raise ValueError("patches contains NaN or infinite values")

            # Transform: C = X @ W^T 
            coeffs = np.dot(X, self.weights.T)

            if np.any(np.isnan(coeffs)):
                raise ValueError("Coeficientes transformados contienen NaN")

            return coeffs.reshape(N, H, W)

        except ValueError as e:
            logging.error(f"Error in forward: {e}")
            raise

    def backward(self, coeffs):
        """
        Backward step (decode / inverse transform).
        Reconstructs the original patches from the transform coefficients.

        Input: array of shape (N, block_size, block_size) with the coefficients
        Output: reconstructed array of shape (N, block_size, block_size)

        Raises:
            RuntimeError: If the transform has not been trained
            ValueError: If the shape of the coefficients is wrong
        """
        if self.weights is None:
            raise RuntimeError("Autoencoder no entrenado. Ejecute train() primero.")

        try:
            if coeffs.ndim != 3:
                raise ValueError(f"coeffs must be 3D, received: {coeffs.ndim}D")

            N, H, W = coeffs.shape
            if H != self.block_size or W != self.block_size:
                raise ValueError(f"Expected block shape: ({self.block_size}, {self.block_size}), received: ({H}, {W})")

            Y = coeffs.reshape(N, -1)

            # Check NaN/Inf
            if np.any(np.isnan(Y)) or np.any(np.isinf(Y)):
                raise ValueError("coeffs contains NaN or infinite values")

            # Inverse: Rec = Y @ W
            # Since W is orthogonal, W^(-1) = W^T.
            rec = np.dot(Y, self.weights)

            if np.any(np.isnan(rec)):
                raise ValueError("The reconstruction contains NaN")

            return rec.reshape(N, H, W)

        except ValueError as e:
            logging.error(f"Error in backward: {e}")
            raise


class CoDec(CT.CoDec):
    """
    Encoder/decoder that uses the block KLT.

    Extends the CoDec class of the selected color transform module.
    Implements the encoding and decoding of images using the KLT followed by
    quantization and entropy coding.
    """

    def __init__(self, args):
        """
        Initializes the encoder/decoder with the command line arguments.

        Parameters:
            args: Command line arguments

        Raises:
            AttributeError: If args lacks required attributes
            ValueError: If block_size is invalid
        """
        logging.debug("trace")
        try:
            # Check the required arguments
            if not hasattr(args, 'block_size'):
                raise AttributeError("args must have the attribute 'block_size'")

            block_size = args.block_size
            if isinstance(block_size, str):
                try:
                    block_size = int(block_size)
                except ValueError:
                    raise ValueError(f"block_size no puede convertirse a entero: {block_size}")

            if not isinstance(block_size, (int, np.integer)) or block_size <= 0:
                raise ValueError(f"block_size must be a positive integer, received: {block_size}")

            super().__init__(args)
            self.block_size = block_size
            self.lbt = LBT_Autoencoder(self.block_size)

            # Offset depending on the quantizer
            # The "deadzone" quantizer needs an offset of 128 to center the values
            if hasattr(args, 'quantizer') and args.quantizer == "deadzone":
                self.offset = 128
            else:
                self.offset = 0

            logging.debug(f"CoDec inicializado: block_size={self.block_size}, offset={self.offset}")

        except (AttributeError, ValueError) as e:
            logging.error(f"Error initializing CoDec: {e}")
            raise

    def pad_and_center_to_multiple_of_block_size(self, img):
        """
        Pads the image with zeros so that its dimensions are multiples of the block size.

        This is needed because the block transform requires the size of the image
        to be a multiple of the block size.

        Parameters:
            img: input image of shape (height, width, channels)

        Returns:
            Padded image whose shape is a multiple of the block size

        Raises:
            ValueError: If the image has a wrong format
            TypeError: If the image is not a numpy array
        """
        try:
            if not isinstance(img, np.ndarray):
                raise TypeError(f"img must be a numpy array, received: {type(img)}")

            if img.ndim != 3:
                raise ValueError(f"The image must be a 3D array (height, width, channels), received: {img.ndim}D")

            if img.shape[2] != 3:
                logging.warning(f"3 channels expected, received: {img.shape[2]}")

            self.original_shape = img.shape
            height, width, channels = img.shape

            # Check the dimensions
            if height <= 0 or width <= 0 or channels <= 0:
                raise ValueError(f"Invalid image dimensions: {img.shape}")

            if self.block_size <= 0:
                raise ValueError(f"Invalid block_size: {self.block_size}")

            # Target dimensions (multiples of the block size)
            target_height = (height + self.block_size - 1) // self.block_size * self.block_size
            target_width = (width + self.block_size - 1) // self.block_size * self.block_size

            pad_height = target_height - height
            pad_width = target_width - width

            # Distribute the padding equally between top/bottom and left/right
            pad_top = pad_height // 2
            pad_bottom = pad_height - pad_top
            pad_left = pad_width // 2
            pad_right = pad_width - pad_left

            # Pad
            padded_img = np.pad(
                img,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode='constant',
                constant_values=0
            )

            logging.debug(f"Padded image: {img.shape} -> {padded_img.shape}")
            return padded_img

        except (TypeError, ValueError) as e:
            logging.error(f"Error in pad_and_center_to_multiple_of_block_size: {e}")
            raise

    def remove_padding(self, padded_img):
        """
        Removes the padding added when encoding.

        Restores the original dimensions of the image.

        Parameters:
            padded_img: padded image

        Returns:
            Image without padding, with the original dimensions

        Raises:
            ValueError: If the dimensions are inconsistent
            RuntimeError: If original_shape has not been set
        """
        try:
            if not hasattr(self, 'original_shape') or self.original_shape is None:
                raise RuntimeError("original_shape no ha sido establecido. Ejecute pad_and_center_to_multiple_of_block_size primero.")

            if not isinstance(padded_img, np.ndarray):
                raise ValueError("padded_img must be a numpy array")

            original_height, original_width, _  = self.original_shape
            padded_height, padded_width, _ = padded_img.shape

            pad_height = padded_height - original_height
            pad_width = padded_width - original_width

            if pad_height < 0 or pad_width < 0:
                raise ValueError(f"The padded image is smaller than the original one: original={self.original_shape}, padded={padded_img.shape}")

            pad_top = pad_height // 2
            pad_left = pad_width // 2

            unpadded_img = padded_img[
                pad_top:pad_top + original_height,
                pad_left:pad_left + original_width,
                :
            ]

            if unpadded_img.shape != self.original_shape:
                raise ValueError(f"Wrong output dimensions: expected {self.original_shape}, obtained {unpadded_img.shape}")

            logging.debug(f"Padding removido: {padded_img.shape} -> {unpadded_img.shape}")
            return unpadded_img

        except (ValueError, RuntimeError) as e:
            logging.error(f"Error in remove_padding: {e}")
            raise

    def encode_fn(self, in_fn, out_fn):
        """
        Encodes an image using the KLT.

        Process:
        1. Reads the image
        2. Pads it to multiples of the block size
        3. Applies the color transform
        4. Computes and applies the KLT of each channel
        5. Reorders the coefficients in subbands (optional)
        6. Quantizes the coefficients
        7. Compresses them with the entropy codec

        Parameters:
            in_fn: file of the original image
            out_fn: prefix of the encoded files

        Raises:
            FileNotFoundError: If the input file does not exist
            IOError: If there are problems reading or writing files
            ValueError: If the image is corrupt or invalid
        """
        logging.debug("trace")

        try:
            # Check the file names
            if not isinstance(in_fn, str):
                raise ValueError(f"in_fn must be a string, received: {type(in_fn)}")
            if not isinstance(out_fn, str):
                raise ValueError(f"out_fn must be a string, received: {type(out_fn)}")

            # Check that the (local) file exists and can be read. URLs
            # (supported by encode_read_fn(), as in the rest of
            # transforms) are not checked here.
            if len(urllib.parse.urlparse(in_fn).scheme) <= 1:
                if not os.path.exists(in_fn):
                    raise FileNotFoundError(f"Input file not found: {in_fn}")
                if not os.access(in_fn, os.R_OK):
                    raise PermissionError(f"Permission denied to read: {in_fn}")

            # Check the write permissions of the output directory
            out_dir = os.path.dirname(out_fn) or "."
            if not os.access(out_dir, os.W_OK):
                raise PermissionError(f"Permission denied to write in: {out_dir}")

            # Read the image and convert it to floating point
            try:
                img = self.check_RGB(self.encode_read_fn(in_fn), in_fn).astype(np.float32)
            except Exception as e:
                raise IOError(f"Error reading the image: {in_fn}: {e}")

            if img is None or img.size == 0:
                raise ValueError(f"Empty or invalid image: {in_fn}")

            logging.info(f"Image read: shape={img.shape}")

            # Pad the image
            self.original_shape = img.shape
            padded_img = self.pad_and_center_to_multiple_of_block_size(img)

            # Save the original dimensions for the decoder
            try:
                with open(f"{out_fn}_shape.bin", "wb") as file:
                    file.write(struct.pack("iii", *self.original_shape))
            except IOError as e:
                raise IOError(f"Error writing the dimensions file: {out_fn}_shape.bin: {e}")

            img = padded_img
            # Offset to center the values
            img -= self.offset

            # Color transform (RGB -> YCoCg or another color space)
            try:
                CT_img = from_RGB(img)  # Shape: (H, W, 3)
            except Exception as e:
                raise ValueError(f"Error in the color transform: {e}")

            H, W, C = CT_img.shape

            # Prepare the KLT
            # Extract all the blocks and compute the KLT
            # An independent KLT is used for each channel for a better decorrelation

            transformed_channels = []
            lbt_weights = []

            # Process each color channel independently
            for c in range(C):
                try:
                    channel = CT_img[:, :, c]

                    # Extract the patches (non-overlapping blocks)
                    # channel has shape (H, W), where H and W are multiples of block_size

                    n_blocks_y = H // self.block_size
                    n_blocks_x = W // self.block_size

                    if n_blocks_y <= 0 or n_blocks_x <= 0:
                        raise ValueError(f"Invalid number of blocks: ({n_blocks_y}, {n_blocks_x})")

                    # Reshape to (ny, nx, b, b) and then to (N_blocks, b, b)
                    patches = channel.reshape(n_blocks_y, self.block_size, n_blocks_x, self.block_size).swapaxes(1, 2).reshape(-1, self.block_size, self.block_size)

                    # Compute the KLT from the patches of this channel
                    lbt = LBT_Autoencoder(self.block_size)
                    lbt.train(patches)
                    # The basis is side information: it is stored in
                    # float16 (half the size of float32). The encoder
                    # uses the same rounded basis as the decoder.
                    weights = lbt.get_weights().astype(np.float16)
                    lbt.set_weights(weights.astype(np.float32))
                    lbt_weights.append(weights)

                    # Apply the forward KLT
                    coeffs_patches = lbt.forward(patches)

                    # Reshape the coefficients back into an image
                    coeffs_img = coeffs_patches.reshape(n_blocks_y, n_blocks_x, self.block_size, self.block_size).swapaxes(1, 2).reshape(H, W)
                    transformed_channels.append(coeffs_img)

                    logging.debug(f"Channel {c} processed: {patches.shape[0]} blocks")

                except Exception as e:
                    raise ValueError(f"Error processing channel {c}: {e}")

            # Combine the transformed channels
            LBT_img = np.stack(transformed_channels, axis=2)
            lbt_weights = np.array(lbt_weights, dtype=np.float16)  # Shape: (3, D, D)

            # Save the learned weights for the decoder
            #try:
            #    with open(f"{out_fn}_weights.bin", "wb") as f:
            #        f.write(lbt_weights.tobytes())
            #except IOError as e:
            #    raise IOError(f"Error writing the weights file: {out_fn}_weights.bin: {e}")
            np.savez_compressed(f"{out_fn}_weights.npz", weights=lbt_weights)
            # The basis is side information that the decoder needs: it
            # is part of the code-stream (as the codebook of VQ).
            weights_size = os.path.getsize(f"{out_fn}_weights.npz")
            self.total_output_size += weights_size
            logging.info(f"Written {weights_size} bytes in {out_fn}_weights.npz")

            # Reorder the coefficients in subbands (grouped by frequency)
            try:
                if args.disable_subbands:
                    decom_img = LBT_img
                else:
                    decom_img = get_subbands(LBT_img, self.block_size, self.block_size)
            except Exception as e:
                raise ValueError(f"Error processing the subbands: {e}")

            # Quantize the coefficients
            try:
                decom_k = self.quantize_decom(decom_img, out_fn)
            except Exception as e:
                raise ValueError(f"Error in the quantization: {e}")

            decom_k += self.offset

            # Warn if there are values out of range
            if self.args.debug:
                if np.max(decom_k) > 255:
                    logging.warning(f"decom_k max={np.max(decom_k)}")
                if np.min(decom_k) < 0:
                    logging.warning(f"decom_k min={np.min(decom_k)}")

            # Entropy coding (Huffman, zlib, etc.)
            decom_k = self.shift_to_unsigned(decom_k, np.uint8, out_fn)
            try:
                decom_k = self.compress(decom_k)
            except Exception as e:
                raise ValueError(f"Error in the entropy coding: {e}")

            # Write the code-stream
            try:
                output_size = self.encode_write_fn(decom_k, out_fn)
            except Exception as e:
                raise IOError(f"Error writing the encoded file: {out_fn}: {e}")

            output_size += weights_size
            logging.info(f"Encoding completed: output size = {output_size} bytes (including the KLT basis)")
            return output_size

        except (FileNotFoundError, IOError, PermissionError, ValueError) as e:
            logging.error(f"Error in encode_fn: {e}")
            raise
        except Exception as e:
            logging.error(f"Unexpected error in encode_fn: {e}")
            raise

    def decode_fn(self, in_fn, out_fn):
        """
        Decodes an image encoded with the KLT.

        Inverse process of encode_fn:
        1. Reads the code-stream
        2. Decompresses it
        3. Dequantizes
        4. Restores the blocks from the subbands
        5. Applies the inverse KLT of each channel
        6. Applies the inverse color transform
        7. Removes the padding
        8. Writes the decoded image

        Parameters:
            in_fn: prefix of the encoded files
            out_fn: file of the decoded image

        Raises:
            FileNotFoundError: If any of the needed files is missing
            IOError: If there are problems reading or writing files
            ValueError: If the data are corrupt or invalid
        """
        logging.debug("trace")

        try:
            # Check the file names
            if not isinstance(in_fn, str):
                raise ValueError(f"in_fn must be a string, received: {type(in_fn)}")
            if not isinstance(out_fn, str):
                raise ValueError(f"out_fn must be a string, received: {type(out_fn)}")

            # Check that the files exist
            files_to_check = [in_fn + self.file_extension, f"{in_fn}_shape.bin", f"{in_fn}_weights.npz"]
            for file_path in files_to_check:
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"File not found: {file_path}")
                if not os.access(file_path, os.R_OK):
                    raise PermissionError(f"Permission denied to read: {file_path}")

            # Check the write permissions of the output directory
            out_dir = os.path.dirname(out_fn) or "."
            if not os.access(out_dir, os.W_OK):
                raise PermissionError(f"Permission denied to write in: {out_dir}")

            # Read and decompress the code-stream
            try:
                decom_k = self.decode_read_fn(in_fn)
            except Exception as e:
                raise IOError(f"Error reading the encoded file: {in_fn}: {e}")

            if decom_k is None or len(decom_k) == 0:
                raise ValueError(f"Empty or invalid encoded file: {in_fn}")

            # Read the original dimensions
            try:
                with open(f"{in_fn}_shape.bin", "rb") as file:
                    data = file.read(12)
                    if len(data) != 12:
                        raise ValueError("Corrupt dimensions file (wrong size)")
                    self.original_shape = struct.unpack("iii", data)
            except (IOError, struct.error) as e:
                raise IOError(f"Error reading the dimensions file: {in_fn}_shape.bin: {e}")

            logging.debug(f"Original dimensions: {self.original_shape}")

            # Read the learned weights of the KLT
            try:
                dim = self.block_size * self.block_size
                #with open(f"{in_fn}_weights.bin", "rb") as f:
                self.total_input_size += os.path.getsize(f"{in_fn}_weights.npz")
                with np.load(f"{in_fn}_weights.npz") as data:
                    weights_data = data['weights']
                    #weights_data = f.read()
                    expected_size = 3 * dim * dim * 4  # 3 channels, dim x dim, float32 (4 bytes)
                    #if len(weights_data) != expected_size:
                    #    raise ValueError(f"Corrupt weights file: expected size {expected_size}, received {len(weights_data)}")
                    # float16 (or float32 in the code-streams of
                    # previous versions).
                    lbt_weights = np.asarray(weights_data, dtype=np.float32).reshape(3, dim, dim)
            except (IOError, ValueError, struct.error) as e:
                raise IOError(f"Error reading the weights file: {in_fn}_weights.npz: {e}")

            logging.debug(f"Loaded weights: shape={lbt_weights.shape}")

            # Decompress the code-stream
            try:
                decom_k = self.decompress(decom_k)
            except Exception as e:
                raise ValueError(f"Error in the decompression: {e}")

            decom_k = decom_k.astype(np.int32) - self.index_shift(in_fn)
            # Remove the offset
            decom_k -= self.offset

            # Dequantize
            try:
                decom_y = self.dequantize_decom(decom_k, in_fn)
            except Exception as e:
                raise ValueError(f"Error in the dequantization: {e}")

            # Restore the blocks from the subbands
            try:
                if args.disable_subbands:
                    LBT_img = decom_y
                else:
                    LBT_img = get_blocks(decom_y, self.block_size, self.block_size)
            except Exception as e:
                raise ValueError(f"Error restoring the blocks from the subbands: {e}")

            # Apply the inverse KLT
            try:
                H, W, C = LBT_img.shape
                decoded_channels = []

                n_blocks_y = H // self.block_size
                n_blocks_x = W // self.block_size

                if n_blocks_y <= 0 or n_blocks_x <= 0:
                    raise ValueError(f"Invalid number of blocks: ({n_blocks_y}, {n_blocks_x})")

                # Process each channel independently
                for c in range(C):
                    channel = LBT_img[:, :, c]

                    # Extract the patches / blocks
                    patches = channel.reshape(n_blocks_y, self.block_size, n_blocks_x, self.block_size).swapaxes(1, 2).reshape(-1, self.block_size, self.block_size)

                    # Set the loaded weights
                    lbt = LBT_Autoencoder(self.block_size)
                    lbt.set_weights(lbt_weights[c])

                    # Apply the inverse KLT
                    rec_patches = lbt.backward(patches)

                    # Reshape back into an image
                    rec_img = rec_patches.reshape(n_blocks_y, n_blocks_x, self.block_size, self.block_size).swapaxes(1, 2).reshape(H, W)
                    decoded_channels.append(rec_img)

                    logging.debug(f"Channel {c} decoded")

            except Exception as e:
                raise ValueError(f"Error in the inverse KLT: {e}")

            # Combine the reconstructed channels
            CT_y = np.stack(decoded_channels, axis=2)

            # Remove the padding added when encoding
            try:
                CT_y = self.remove_padding(CT_y)
            except Exception as e:
                raise ValueError(f"Error removing the padding: {e}")

            # Inverse color transform (YCoCg -> RGB)
            try:
                y = to_RGB(CT_y)
            except Exception as e:
                raise ValueError(f"Error in the inverse color transform: {e}")

            y += self.offset

            # Decoding filter (-f), as in 2D-DCT.
            y = CT.CoDec.filter(self, y)

            # Clip the values to [0, 255] and convert to uint8
            y = np.clip(np.rint(y), 0, 255).astype(np.uint8)

            if np.any(np.isnan(y)):
                raise ValueError("The decoded image contains NaN values")

            # Write the decoded image
            try:
                output_size = self.decode_write_fn(y, out_fn)
            except Exception as e:
                raise IOError(f"Error writing the decoded image: {out_fn}: {e}")

            logging.info(f"Decoding completed: output size = {output_size} bytes")
            return output_size

        except (FileNotFoundError, IOError, PermissionError, ValueError) as e:
            logging.error(f"Error in decode_fn: {e}")
            raise
        except Exception as e:
            logging.error(f"Unexpected error in decode_fn: {e}")
            raise


    def encode(self, in_fn=None, out_fn=None):
        """
        Public interface for encoding.
        Uses default values if no file names are given.
        """
        if in_fn is None:
            in_fn = self.args.original if hasattr(self.args, 'original') and self.args.original != "/docs/original.jpg" else "../docs/Coco1.jpg"
        if out_fn is None:
            out_fn = self.args.encoded if hasattr(self.args, 'encoded') and self.args.encoded != "/docs/encoded/" else "../docs/encoded/lbt_encoded"
        return self.encode_fn(in_fn, out_fn)

    def decode(self, in_fn=None, out_fn=None):
        """
        Public interface for decoding.
        Uses default values if no file names are given.
        """
        if in_fn is None:
            in_fn = self.args.encoded if hasattr(self.args, 'encoded') and self.args.encoded != "/docs/encoded/" else "../docs/encoded/lbt_encoded"
        if out_fn is None:
            out_fn = self.args.decoded if hasattr(self.args, 'decoded') and self.args.decoded != "/docs/decoded/" else "../docs/decoded/lbt_decoded.jpg"
        return self.decode_fn(in_fn, out_fn)

    def quantize_decom(self, decom, fn="/tmp/encoded"):
        """Quantizes the decomposed coefficients. fn is the prefix of the
        files used by the quantizer (for example, the codebook)."""
        return self.quantize_fn(decom, fn)

    def dequantize_decom(self, decom_k, fn="/tmp/encoded"):
        """Dequantizes the coefficients."""
        return self.dequantize_fn(decom_k, fn)

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
