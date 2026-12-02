## Inheritance chain

Each module imports (and inherits from) the module of the next stage,
selected in the command line. From the base class to the program that
is run:

    entropy_image_coding             (base class: I/O of images and code-streams)
    └─ entropy codec        (-c)     TIFF*, PNG, z_lib, PNM, Huffman, CBAHC, CBAAC
       └─ no_filter                  (-c is read here)
          └─ decoding filter (-f)    no_filter*, gaussian_blur, NLM, BM3D
             └─ quantizer   (-a)     deadzone*, LloydMax, VQ, color-VQ
                └─ color transform (-t)   YCoCg*, YCrCb, color-DCT, no_color_transform
                   └─ spatial transform (-T)  2D-DCT*, 2D-DWT, 2D-KLT, 2D-MDCT, 2D-LBT, no_spatial_transform

    video_coding                     (base class of the video codecs)
    ├─ III                           (each frame with the 2D codec of -T)
    └─ MPNG                          (lossless, each frame with PNG)

`*` = default. For example, `python 2D-DCT.py encode -t YCrCb -a deadzone
-q 32 -c PNG` imports YCrCb, that imports deadzone, that imports the
decoding filter (no_filter) and the entropy codec (PNG). Any module of
the chain can also be run alone (for example, `python deadzone.py encode`
quantizes the image without color or spatial transform).

Other files:

- `parser.py`: command line (each module adds its options when it is
  imported; the help, `-h`, is shown when the whole chain has been
  imported).
- `main.py`: runs the encoder or the decoder.
- `color_transform_functions.py`: `from_RGB()`/`to_RGB()` of the color
  transform used by the spatial transforms.
- `RDE.py`: rate (bits/pixel), distortion (RMSE) and J = R + D of an
  image.
- `add_noise.py`, `no_offset.py`: tools.
- `test_image_codecs.py`, `test_III.py`: tests (run from `src/`).
