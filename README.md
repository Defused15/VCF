# Visual Coding Framework
A programming environment to test and develop image and video compression algorithms.

## Install and configuration

      python -m venv ~/envs/VCF
      git clone git@github.com:Sistemas-Multimedia/VCF.git
      cd VCF
      source ~/envs/VCF/bin/activate
      pip install -r requirements

## Usage

### Image coding (example)

      cd src
      python PNG.py encode
      display /tmp/encoded.png
      python PNG.py decode
      display /tmp/decoded.png

### Video coding (examples)

III encodes each frame of the video independently with the selected 2D image codec. First, download the default input video:

      wget http://www.hpca.ual.es/~vruiz/videos/mobile_352x288x30x420x300.mp4 -P /tmp/
      cd src

Using the 2D-DCT (the first 10 frames, YCrCb, deadzone quantization with step 64 and PNG):

      python III.py encode -T 2D-DCT -t YCrCb -a deadzone -q 64 -c PNG -N 10
      python III.py decode -T 2D-DCT -t YCrCb -a deadzone -q 64 -c PNG
      ls /tmp/encoded_????.png          # Code-stream of each frame
      cat /tmp/encoded_III.txt          # Manifest (number of frames, size, BPP, ...)
      ffplay -loop 0 /tmp/decoded_%04d.png

Using the 2D-DWT (the first 10 frames, 3 levels of decomposition and TIFF, the default entropy codec):

      python III.py encode -T 2D-DWT -l 3 -N 10
      python III.py decode -T 2D-DWT -l 3
      ls /tmp/encoded_0000_*.tif        # One file per subband and frame
      ffplay -loop 0 /tmp/decoded_%04d.png

Using the 2D-DWT with YCrCb, color vector quantization (16 clusters per subband) and PNG:

      python III.py encode -T 2D-DWT -l 3 -t YCrCb -a color-VQ -q 16 -f no_filter -c PNG -N 10
      python III.py decode -T 2D-DWT -l 3 -t YCrCb -a color-VQ -q 16 -f no_filter -c PNG
      ls /tmp/encoded_0000_*            # One .png and one codebook (_centroids.npz) per subband and frame
      ffplay -loop 0 /tmp/decoded_%04d.png

The decoder must use the same parameters as the encoder. Encoded frames are written to `/tmp/encoded_NNNN*` (`-e` changes the prefix) and decoded frames to `/tmp/decoded_NNNN.png` (`-d`).

## Codecs organization and [parameters]

| Stage | Flag | Options (`*` = default) |
| :--- | :---: | :--- |
| **temporal transforms** | | III `[T,N]`, `[IPP]`, `[IBP]`, `[MCTF]` |
| **spatial transforms** | `-T` | [2D-DCT*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-DCT.ipynb) `[B,p,L,x]`, [2D-DWT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-DWT.ipynb) `[l,w]`, [2D-KLT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-KLT.ipynb) `[B,x]`, [2D-MDCT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-MDCT.ipynb) `[B,x]`, [LBT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/2D-LBT.ipynb), [no_spatial_transform](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/no_spatial_transform.ipynb) |
| **color transforms** | `-t` | [YCoCg*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/YCoCg.ipynb), [YCrCb](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/YCrCb.ipynb), [color-DCT](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/color-DCT.ipynb), [no_color_transform](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/no_color_transform.ipynb) |
| **quantizers** | `-a` | [deadzone*]((https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/deadzone.ipynb)) `[q]`, [LloydMax]((https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/LloydMax.ipynb)) `[q,m,n]`, [VQ](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/VQ.ipynb) `[q,b]`, [color-VQ](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/color-VQ.ipynb) `[q]` |
| **decoding filters** | `-f` | [no_filter*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/no_filter.ipynb), [gaussian_blur](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/gaussan_blur.ipynb) `[s]`, [NLM](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/NLM.ipynb) `[H,t,s]`, [BM3D](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/BM3D.ipynb) `[s]` |
| **entropy codecs** | `-c` | [zlib](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/zlib.ipynb) `[o,e]`, [TIFF*](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/TIFF.ipynb) `[o,e]`, [PNG](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/PNG.ipynb) `[o,e]`, [Huffman](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/Huffman.ipynb) `[o,e]`, [PNM](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/PNM.ipynb) `[o,e]`, [CBAHC](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/CBAHC.ipynb) `[--order,o ,e]`, [CBAAC](https://github.com/Sistemas-Multimedia/VCF/blob/main/notebooks/CBAAC.ipynb) `[--order,o,e]` |

Only the specific parameters of the codec have been indicated. This means, for example, that we can run:

	wget http://www.hpca.ual.es/~vruiz/videos/mobile_352x288x30x420x300.mp4 -P /tmp/
	cd src
	python III.py encode -T 2D-DWT -l 3 -t YCrCb -a color-VQ -q 16 -f no_filter -c PNG
	python III.py decode -T 2D-DWT -l 3 -t YCrCb -a color-VQ -q 16 -f no_filter -c PNG
	
 
