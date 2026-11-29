'''Color transform functions (from_RGB() and to_RGB()) of the color
transform selected with -t, used by the spatial transforms (2D-DCT,
2D-DWT, 2D-KLT, 2D-MDCT, 2D-LBT and no_spatial_transform).'''

import numpy as np

def get(name, CT):
    '''Returns (from_RGB, to_RGB) for the color transform <name>,
    implemented by the module <CT> (YCoCg, YCrCb, color-DCT,
    no_color_transform, ...).

    YCoCg (the default) uses the functions of color_transforms.YCoCg
    exactly as before. The other ones (for example, YCrCb, that uses
    OpenCV) work with float32 images.'''
    if name == "YCoCg":
        from color_transforms.YCoCg import from_RGB, to_RGB # pip install "color_transforms @ git+https://github.com/vicente-gonzalez-ruiz/color_transforms"
        return from_RGB, to_RGB
    if not (hasattr(CT, "from_RGB") and hasattr(CT, "to_RGB")):
        raise ImportError(f"The color transform module {name} does not provide from_RGB() and to_RGB()")
    def from_RGB(img):
        return CT.from_RGB(np.asarray(img, dtype=np.float32))
    def to_RGB(img):
        return CT.to_RGB(np.asarray(img, dtype=np.float32))
    return from_RGB, to_RGB
