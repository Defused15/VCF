# Visual Coding Framework
A programming environment to test and develop image and video compression algorithms.

## Codecs organization and [parameters]

| Stage | Flag | Options (`*` = default) |
| :--- | :---: | :--- |
| **temporal transforms** | | III `[T,N]`, `[IPP]`, `[IBP]`, `[MCTF]` |
| **spatial transforms** | `-T` | [2D-DCT*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-DCT.ipynb) `[B,p,L,x]`, [2D-DWT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-DWT.ipynb) `[l,w]`, [2D-KLT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-KLT.ipynb) `[B,x]`, [2D-MDCT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-MDCT.ipynb) `[B,x]`, [2D-LBT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-LBT.ipynb) (requires `pip install torch`), [no_spatial_transform](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/no_spatial_transform.ipynb) |
| **color transforms** | `-t` | [YCoCg*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/YCoCg.ipynb), [YCrCb](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/YCrCb.ipynb), [color-DCT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/color-DCT.ipynb), [no_color_transform](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/no_color_transform.ipynb) |
| **quantizers** | `-a` | [deadzone*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/deadzone.ipynb) `[q]`, [LloydMax](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/LloydMax.ipynb) `[q,m,n]`, [VQ](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/VQ.ipynb) `[q,b]`, [color-VQ](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/color-VQ.ipynb) `[q]` |
| **decoding filters** | `-f` | [no_filter*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/no_filter.ipynb), [gaussian_blur](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/gaussan_blur.ipynb) `[s]`, [NLM](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/NLM.ipynb) `[H,W,s]`, [BM3D](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/BM3D.ipynb) `[s]` |
| **entropy codecs** | `-c` | [z_lib](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/zlib.ipynb) `[o,e]`, [TIFF*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/TIFF.ipynb) `[o,e]`, [PNG](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/PNG.ipynb) `[o,e]`, [Huffman](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/Huffman.ipynb) `[o,e]`, [PNM](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/PNM.ipynb) `[o,e]`, [CBAHC](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/CBAHC.ipynb) `[--order,o ,e]`, [CBAAC](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/CBAAC.ipynb) `[--order,o,e]` |

## Install and configuration

      python -m venv ~/envs/VCF
      git clone git@github.com:Sistemas-Multimedia/VCF.git
      cd VCF
      source ~/envs/VCF/bin/activate
      pip install -r requirements.txt

## Usage examples

### Image coding

The image codecs read `/tmp/original.png` by default (`-o` changes the input image, that can also be a URL). For example, download the default image of the notebooks:

      wget http://www.hpca.ual.es/~vruiz/images/pajarillo_512x512.png -O /tmp/original.png
      cd src
      python PNG.py encode
      display /tmp/encoded.png
      python PNG.py decode
      display /tmp/decoded.png

### Video coding

III encodes each image of a sequence of PNG images (`/tmp/original_0000.png`, `/tmp/original_0001.png`, ...) independently with the selected 2D image codec. First, download a video and extract its first 10 frames:

      wget http://www.hpca.ual.es/~vruiz/videos/mobile_352x288x30x420x300.mp4 -P /tmp/
      ffmpeg -i /tmp/mobile_352x288x30x420x300.mp4 -frames:v 10 -start_number 0 /tmp/original_%04d.png
      cd src

Using the default pipeline (2D-DCT, YCoCg, deadzone and TIFF):

      python III.py encode
      python III.py decode
      ls /tmp/encoded_????.tif          # Code-stream of each frame
      ffplay -loop 0 /tmp/decoded_%04d.png

Using the 2D-DCT (YCrCb, deadzone quantization with step 64 and PNG):

      python III.py encode -T 2D-DCT -t YCrCb -a deadzone -q 64 -c PNG
      python III.py decode -T 2D-DCT -t YCrCb -a deadzone -q 64 -c PNG
      ls /tmp/encoded_????.png          # Code-stream of each frame
      cat /tmp/encoded_III.txt          # Manifest (number of frames, size, BPP, ...)
      ffplay -loop 0 /tmp/decoded_%04d.png

Using the 2D-DWT (3 levels of decomposition and TIFF, the default entropy codec):

      python III.py encode -T 2D-DWT -l 3
      python III.py decode -T 2D-DWT -l 3
      ls /tmp/encoded_0000_*.tif        # One file per subband and frame
      ffplay -loop 0 /tmp/decoded_%04d.png

Using the 2D-DWT with YCrCb, color vector quantization (16 clusters per subband) and PNG:

      python III.py encode -T 2D-DWT -l 3 -t YCrCb -a color-VQ -q 16 -f no_filter -c PNG
      python III.py decode -T 2D-DWT -l 3 -t YCrCb -a color-VQ -q 16 -f no_filter -c PNG
      ls /tmp/encoded_0000_*            # One .png and one codebook (_centroids.npz) per subband and frame
      ffplay -loop 0 /tmp/decoded_%04d.png

By default all the images of the sequence are encoded (`-N` limits the number). The decoder must use the same parameters as the encoder. The input images are read from `/tmp/original_NNNN.png` (`-o` changes the prefix), encoded frames are written to `/tmp/encoded_NNNN*` (`-e`) and decoded frames to `/tmp/decoded_NNNN.png` (`-d`).

