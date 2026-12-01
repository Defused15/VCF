# Proposal: `IPP.py`, a motion-compensated video codec for VCF

## 1. Starting point: `III.py`

`III.py` encodes each image of a sequence (`<-o>_NNNN.png`) independently
with the 2D image pipeline selected in the command line (`-T` spatial
transform, `-t` color transform, `-a` quantizer, `-f` decoding filter, `-c`
entropy codec), using the `encode_fn()`/`decode_fn()` methods of the 2D codec.
The common functionality of the video codecs (file conventions, manifest,
computation of the rate and the distortion of the sequence) is in
`video_coding.py`.

III only exploits:

- the **spatial redundancy** (the spatial transform concentrates the energy of
  each image in a few coefficients),
- the **statistical redundancy** (the entropy codec), and
- the **perceptual redundancy** (quantization over domains (space/color) where 
  we are not able to "see" the loss of information).

It does not exploit the **temporal redundancy**: consecutive frames of a video
are very similar (most of the scene is the same, only displaced by the motion
of the objects or of the camera), but III encodes each frame as if it were the
first one. Therefore, its rate is roughly the rate of a sequence of still
images. For example, the first 32 frames of `mobile_352x288x30x420x300.mp4`
encoded with the default pipeline need 2.50 bits/pixel for an RMSE of 14.45.

A codec that predicts each frame from the previous one and only encodes the
prediction error (the **residue**) should need much fewer bits for the same
distortion, because the residue has much less energy than the frame (in static
or slowly moving regions it is almost zero). How much fewer depends on the
content: the gain is large for static cameras and smooth motion, and small for
scene cuts, very complex motion, noise or uncovered regions.

## 2. Goal

`IPP.py` must minimize the Lagrangian cost

    J = R + λ·D

of the sequence, where `R` is the rate (bits/pixel) and `D` the distortion
(RMSE), as computed by `RDE.py` for an image and by `video_coding.CoDec.bye()`
for a sequence (where λ = 1). All the decisions of the codec (structure of the
GOP, motion vectors, block modes, quantization steps, ...) should be taken to
reduce `J`, and the codec will be evaluated by comparing its RD curves with
the ones of III (encoding the same sequence with different quantization steps).

## 3. Structure: I and P frames

- The sequence is divided in **GOPs** (Groups Of Pictures) of `-G` frames. The
  first frame of each GOP is an **I-frame** (encoded as in III, without
  prediction). The rest are **P-frames**, predicted from the previous frame.
- The prediction must be computed from the **reconstructed** (decoded)
  previous frame (**closed-loop prediction**), not from the original one.
  Otherwise, the encoder and the decoder use different references and the
  quantization errors accumulate frame after frame (**drift error**). Therefore,
  the encoder must also decode each frame that it encodes.
- `-G 1` (only I-frames) must give exactly the same result as III. A long GOP
  reduces the rate but increases the propagation of errors and the cost of
  random access. The GOP could also be adaptive: when most blocks of a frame
  are better encoded without prediction (for example, in a scene cut), the
  frame should be encoded as an I-frame.

## 4. Motion estimation and compensation (in the image domain)

Motion estimation (ME) finds, for the current frame, where each region comes
from in the reference frame. Motion compensation (MC) builds the prediction
by copying those regions. Both are performed in the image domain, before the
spatial transform. The residue (current frame minus prediction) is then
encoded with the 2D pipeline.

### 4.1. Block-based motion

The usual approach (MPEG-1/2, H.261/263/264/265) is **block matching**: the
frame is divided into blocks of `B×B` pixels (`-M`) and, for each block, the
encoder searches the displacement (motion vector, MV) inside a search range
(`-S`) that minimizes a matching criterion. Aspects to consider:

- **Block size.** Small blocks predict better (the motion inside a block is
  more uniform) but need more MVs. Variable block sizes (for example, a
  quadtree that splits a block when the RD cost decreases) adapt to the
  content.
- **Search algorithm.** Full search is optimal but slow. Fast searches (three-step,
  diamond, hierarchical/multiresolution) are much faster with a small loss. Anyway,
  in Python, it must be vectorized.
- **Matching criterion.** SAD (Sum of Absolute Differences) or SSE (Sum
  of Squared Errors) of the luminance. Better: a
  **rate-constrained** criterion, `R(mv) + λ_mv·SAD`, which prefers MVs that
  are cheap to encode (for example, close to the MVs of the neighbouring
  blocks), producing smoother and more compressible motion fields.
- **Sub-pixel precision.** Half- or quarter-pixel MVs, with interpolation of
  the reference, predict much better (real motion is not an integer number of
  pixels, and the interpolation filters noise) at the cost of more bits for
  the MVs.
- **Color.** The MVs are usually estimated on the luminance and applied to all
  the components.
- **Borders.** MVs that point outside the reference frame must be handled
  (clamping, or padding the reference by replicating its borders).
- **Frame sizes** that are not multiples of the block size (padding, as the 2D
  transforms already do).

### 4.2. Alternatives to (rigid, non-overlapped) block matching

- **Overlapped Block Motion Compensation (OBMC).** The prediction of each pixel
  is a weighted combination of the predictions of the neighbouring blocks. It
  removes the blocking artifacts of the prediction, which is important here:
  the edges of the MC blocks generate high frequencies in the residue that
  cost bits, especially with global transforms such as the 2D-DWT. With block
  transforms (2D-DCT), aligning the MC blocks with the transform blocks also
  helps.
- **Global motion compensation.** A single motion model (translation, affine
  or projective, a few parameters) for the whole frame. Very cheap to signal,
  adequate for camera motion (pan, zoom), but insufficient for independently
  moving objects. It can be combined with block-based motion.
- **Dense motion (optical flow)**, for example Farnebäck's algorithm in
  OpenCV. One MV per pixel predicts very well but the motion field is
  expensive to encode, unless it is simplified or encoded with loss.

### 4.3. The residue

The residue is a signed image (between -255 and 255 for 8-bit frames). It
**must not be clipped** to [0, 255] after adding an offset of 128. The 2D
codecs of VCF read and write files (`encode_fn(in_fn,
out_fn)`), so IPP needs a way to pass signed images to the 2D pipeline, for
example:

- an in-memory interface of the 2D codecs (`encode_img(img, out_fn)` /
  `decode_img(in_fn)`) that accepts signed arrays, or
- an intermediate 16-bit image with an offset, making sure that the color
  transforms and the quantizers handle the range (and the offsets that some
  of them already add, such as the 128 of the deadzone quantizer).

## 5. Rate/Distortion optimization

As in a standard hybrid video codec, the encoder should try several
possibilities and keep the one with the smallest `J = R + λ·D`:

- **Block modes.** For each block of a P-frame:
  - *P (inter)*: encode the residue (and the corresponding MV) of
    the motion-compensated prediction,
  - *I (intra)*: encode the block without temporal prediction (for example,
    using a constant prediction, such as 128 or the mean of the block, so that
    all the blocks of the frame are encoded as one residue image),
  - *skip*: no residue (only the MV, or the MV predicted from the neighbours),
    very useful for static backgrounds.
- **MVs and block sizes**, as explained above.
- **Frame types** (I or P) and the GOP structure (some frames of the
    GOP can be I-type).
- **Quantization step of each frame.** P-frames usually tolerate a larger step
  than I-frames, because their quality propagates less.

To compute `J` for each candidate, the best option is to encode it
with the **same pipeline that is going to be used** (`-T`, `-t`, `-a`,
`-q`, `-c`), and not with a separate DCT and quantizer. Because
encoding each candidate with the full pipeline is slow, `R` can be
estimated (for example, with the entropy or the number of non-zero
quantization indexes of the transformed and quantized block) and `D`
computed as the SSE of the reconstructed block. `λ` can be related
to the quantization step `Q`, as in H.264. Notice that H.264 uses the
form `J = D + λ'·R`, with `λ' ∝ Q²`. With the form `J = R + λ·D` used
here, `λ = 1/λ'`, so `λ ∝ 1/Q²` (a smaller step means that the
distortion weighs more). For the RD optimization of the MVs (with the
SAD), H.264 uses `√λ'`, which here becomes `λ_mv = √λ`.

## 6. Signaling the decisions in the code-stream

The code-stream must contain everything the decoder needs, following the
conventions of `video_coding.py` (all the files generated by the codec start
with `<-e>_`):

- **Residue of each frame**: `<-e>_NNNN*`, written by the 2D codec (as in III).
- **Side information of each P-frame**: for example `<-e>_NNNN_mv.*` (MVs) and
  `<-e>_NNNN_modes.*` (block modes). Because their names start with
  `<-e>_NNNN`, `video_coding.sequence_rate()` counts them automatically in the
  rate of the sequence. They must be encoded efficiently:
  - MVs: predicted from the neighbouring MVs (for example, the median of the
    left, top and top-right MVs) and the prediction error entropy coded
    (Huffman or arithmetic coding, for example).
  - Modes: very small images (one symbol per block), that can be encoded with
    run-length + entropy coding, or with an image entropy codec of VCF (PNG,
    CBAAC, ...).
  - Never with `pickle` (not portable, and unsafe with untrusted files).
- **Manifest** (`<-e>_IPP.txt`): the type of each frame (or the GOP size), the
  block size, the MV precision, the 2D pipeline, the size of the frames and
  the prefix of the originals. This file will be used for evaluation purposes.

## 7. Interface and integration with VCF

- `IPP.CoDec` should inherit from `video_coding.CoDec`, as `III.CoDec`, and use
  the same conventions: input `<-o>_NNNN.png`, code-stream `<-e>_*`, output
  `<-d>_NNNN.png`, `-N`, manifest, and the BPP and RMSE of the sequence shown
  by `video_coding.CoDec.bye()` after decoding (the files of the whole
  sequence, if any, must be listed in `self.sequence_files`).
- It should offer the same flexibility as III: any spatial transform (`-T`),
  color transform (`-t`), quantizer (`-a`), decoding filter (`-f`) and entropy
  codec (`-c`), with their parameters, and the help (`-h`) must show all of
  them.
- New options: `-G` (GOP size), `-M` (block size), `-S` (search range), the MV
  precision, and λ for the RD decisions. Short options must not collide with
  the ones of the 2D modules (for example, `-t`, `-T`, `-q`, `-a` and `-c` are
  already used).

## 8. Validation

- The frames reconstructed by the encoder (used as references) must be
  identical to the ones generated by the decoder (closed loop).
- `IPP.py -G 1` must give the same result as `III.py`.
- A static sequence (the same image repeated) must give P-frames with an
  almost zero rate.
- RD curves (BPP vs RMSE, for several quantization steps) of IPP and III for
  the test sequences: IPP must be better.

## 9. Other aspects

- **Computational cost.** ME in pure Python is very slow: vectorize with NumPy,
  use OpenCV (for example, `cv2.matchTemplate` or the optical flow functions)
  and test with a few small frames.
- **Error resilience and random access** depend on the GOP size (each I-frame
  stops the propagation of errors and is an access point).
- **Deadzone quantizer and residues.** The residues are centered at zero,
  which is the case for which the deadzone quantizer is designed; the offsets
  that some modules add (128) must be revised for signed inputs.
 
