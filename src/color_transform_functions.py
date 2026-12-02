'''Color transform functions (from_RGB() and to_RGB()) of the color
transform selected with -t, used by the spatial transforms (2D-DCT,
2D-DWT, 2D-KLT, 2D-MDCT, 2D-LBT and no_spatial_transform).'''

import numpy as np

def get(name, CT):
    '''Returns (from_RGB, to_RGB) for the color transform <name>,
    implemented by the module <CT> (YCoCg, YCrCb, color-DCT,
    no_color_transform, ...).

    All of them (YCoCg, the default, included) work with float32
    images.'''
    if name == "YCoCg":
        # color_transforms.YCoCg returns an array of the same type as
        # its input: with integer images (2D-DWT and
        # no_spatial_transform read them as int16/int32) R/4 + G/2 + B/4,
        # ... were truncated. Now it also works with float32.
        from color_transforms import YCoCg # pip install "color_transforms @ git+https://github.com/vicente-gonzalez-ruiz/color_transforms"
        CT = YCoCg
    elif not (hasattr(CT, "from_RGB") and hasattr(CT, "to_RGB")):
        raise ImportError(f"The color transform module {name} does not provide from_RGB() and to_RGB()")
    def from_RGB(img):
        return CT.from_RGB(np.asarray(img, dtype=np.float32))
    def to_RGB(img):
        return CT.to_RGB(np.asarray(img, dtype=np.float32))
    return from_RGB, to_RGB
