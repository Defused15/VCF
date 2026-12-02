'''Context-based adaptive arithmetic coding'''

import io
import sys
import numpy as np
from bitarray import bitarray
import logging
import argparse
from collections import deque  
import main
import parser
import entropy_image_coding as EIC
from arithmetic_coding.arithmetic_coding import Arithmetic_Coding, Arithmetic_Encoding, Arithmetic_Decoding

# Context order (also when CBAAC is used by other codecs with -c CBAAC).
default_order = 0
for _p in (parser.parser_encode, parser.parser_decode):
    if "--order" not in _p._option_string_actions:
        _p.add_argument("--order", type=int, help=f"Context order (default: {default_order})", default=default_order)

class AdaptiveModel:
    def __init__(self, num_symbols=256, max_freq=16384):
        self.num_symbols = num_symbols
        self.max_freq = max_freq
        self.freqs = [1] * num_symbols
        self.cumulative = [0] * (num_symbols + 1)
        self._update_cumulative()

    def _update_cumulative(self):
        cum = 0
        for i in range(self.num_symbols):
            self.cumulative[i] = cum
            cum += self.freqs[i]
        self.cumulative[self.num_symbols] = cum
        self.total = cum

    def update(self, symbol):
        self.freqs[symbol] += 1
        if self.total >= self.max_freq:
            for i in range(self.num_symbols):
                self.freqs[i] = (self.freqs[i] >> 1) + 1
        self._update_cumulative()

    def get_range(self, symbol):
        return (self.cumulative[symbol], self.cumulative[symbol+1], self.total)

    def get_symbol_from_scaled_value(self, scaled_value):
        for i in range(self.num_symbols):
            if scaled_value < self.cumulative[i+1]:
                return i, self.cumulative[i], self.cumulative[i+1]
        return -1, 0, 0

class ContextManager:
    def __init__(self, order=0, num_symbols=256):
        self.order = order
        self.num_symbols = num_symbols
        # The total of the frequencies must be larger than the size of
        # the alphabet (that can be larger than 256, see dense_symbols()).
        self.max_freq = max(16384, 4 * num_symbols)
        # Usamos un DICCIONARIO para almacenar solo los contextos que existen.
        # Key: Tupla con los símbolos anteriores (ej: (128, 255))
        # Value: Instancia de AdaptiveModel
        self.models = {}
        
        self.fallback_model = AdaptiveModel(num_symbols, self.max_freq)
        if self.order == 0:
            self.models[()] = self.fallback_model

    def get_model(self, history):
        # history debe ser una tupla inmutable para servir de clave en el dict
        history_key = tuple(history)
        
        if history_key not in self.models:
            # Si es la primera vez que vemos este contexto, creamos un modelo nuevo
            self.models[history_key] = AdaptiveModel(self.num_symbols, self.max_freq)
            
        return self.models[history_key]


class CoDec(EIC.CoDec):
    def __init__(self, args):
        super().__init__(args)
        self.file_extension = ".adpt_arith"
        self.ORDER = getattr(args, 'order', 0)
        #self.low = 0
        #self.high = Arithmetic_Coding.MAX
        #self.pending_bits = 0

    def compress_fn(self, img, fn):
        compressed_img = io.BytesIO()
        # Dense alphabet: the different values of the image (8 or 16
        # bits). Before, the alphabet was always of 8 bits, and the
        # 16-bit indexes of the transforms could not be coded.
        flat_img, self.num_symbols, symbols_header = EIC.dense_symbols(img)
        self.num_symbols = max(1, self.num_symbols)
        
        shape = np.array(img.shape, dtype=np.uint32)
        num_dims = np.array([len(img.shape)], dtype=np.uint32)
        compressed_img.write(num_dims.tobytes())
        compressed_img.write(shape.tobytes())
        # The context order is stored in the code-stream (as in CBAHC):
        # the decoder must use the same one as the encoder.
        compressed_img.write(np.array([self.ORDER], dtype=np.uint32).tobytes())
        compressed_img.write(symbols_header)

        logging.info(f"Encoding [Order {self.ORDER}] {len(flat_img)} symbols ...")
        bit_stream = self._encode(flat_img)
        
        compressed_img.write(bit_stream.tobytes())
        logging.info(f"Compressed size: {len(bit_stream)} bits")
        return compressed_img

    def decompress_fn(self, compressed_bytes, fn):
        buffer = io.BytesIO(compressed_bytes)
        # Before, a corrupt header was hidden by a bare except that
        # returned a 10x10 black image.
        header = buffer.read(4)
        if len(header) < 4:
            raise ValueError(f"Corrupt CBAAC code-stream: {len(compressed_bytes)} bytes, too short for the header")
        num_dims = int(np.frombuffer(header, dtype=np.uint32)[0])
        dims = buffer.read(4 * num_dims)
        if num_dims == 0 or num_dims > 4 or len(dims) < 4 * num_dims:
            raise ValueError(f"Corrupt CBAAC code-stream: invalid header (number of dimensions = {num_dims})")
        shape = tuple(int(d) for d in np.frombuffer(dims, dtype=np.uint32))
        order_bytes = buffer.read(4)
        if len(order_bytes) < 4:
            raise ValueError("Corrupt CBAAC code-stream: missing context order")
        order = int(np.frombuffer(order_bytes, dtype=np.uint32)[0])
        if order != self.ORDER:
            logging.info(f"Using the context order of the code-stream ({order}) instead of --order {self.ORDER}")
        values = EIC.read_dense_symbols_header(buffer)
        self.num_symbols = max(1, len(values))

        num_symbols = int(np.prod(shape))
        bit_stream = bitarray(endian='big')
        bit_stream.frombytes(buffer.read())

        logging.info(f"Decoding [Order {order}] {num_symbols} symbols ...")
        decoded_data = self._decode(bit_stream, num_symbols, order)

        return values[decoded_data.astype(np.int64)].reshape(shape) if num_symbols else np.zeros(shape, dtype=values.dtype)

    def _encode(self, data):
        encoder = Arithmetic_Encoding()
        output = bitarray(endian='big')
        ctx_manager = ContextManager(order=self.ORDER, num_symbols=self.num_symbols)
        # Inicializamos con ceros 
        history = deque([0] * self.ORDER, maxlen=self.ORDER if self.ORDER > 0 else 1)
        for i, symbol in enumerate(data):
            if i % 50000 == 0: logging.debug(f"Encoded {i}/{len(data)} symbols")
            ctx_key = tuple(history) if self.ORDER > 0 else ()
            model = ctx_manager.get_model(ctx_key)
            encoder.encode_symbol(symbol, model, output)
            # 3. Actualizar modelo y mover la historia
            model.update(symbol)
            if self.ORDER > 0:
                history.append(symbol) 
        encoder.flush(output)
        return output

    def _decode(self, bits, num_symbols, order):
        decoder = Arithmetic_Decoding()
        decoder.start(bits)
        decoded = np.zeros(num_symbols, dtype=np.uint32)
        ctx_manager = ContextManager(order=order, num_symbols=self.num_symbols)
        # Historial idéntico al encoder
        history = deque([0] * order, maxlen=order if order > 0 else 1)
        for i in range(num_symbols):
            if i % 10000 == 0: logging.debug(f"Decoded {i}/{num_symbols} symbols")
            ctx_key = tuple(history) if order > 0 else ()
            model = ctx_manager.get_model(ctx_key)
            symbol = decoder.decode_symbol(model)
            decoded[i] = symbol
            model.update(symbol)
            if order > 0:
                history.append(symbol)
        return decoded

    def compress(self, img, fn="/tmp/encoded"):
        return self.compress_fn(img, fn)

    def decompress(self, compressed_img, fn="/tmp/encoded"):
        return self.decompress_fn(compressed_img, fn)

if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
