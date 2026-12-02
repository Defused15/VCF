'''Context-based adaptive Huffman coding (CBAHC).'''

import io
import numpy as np
import main
import logging
import parser

# Añadimos el parámetro --order al parser
default_order = 0
parser.parser_encode.add_argument("--order", type=int, help=f"Context model order (default: {default_order})", default=default_order)
parser.parser_decode.add_argument("--order", type=int, help=f"Context model order (default: {default_order})", default=default_order)

import entropy_image_coding as EIC
import gzip
import pickle
import os
import math
from bitarray import bitarray
import heapq
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

@dataclass
class _Node:
    """Nodo del árbol de Huffman. Puede ser hoja (con símbolo) o nodo interno."""
    freq: int  # Frecuencia acumulada
    sym: Optional[int] = None  # Símbolo si es hoja, None si es nodo interno
    left: Optional["_Node"] = None  # Hijo izquierdo
    right: Optional["_Node"] = None  # Hijo derecho


def _build_huffman_tree_from_freq(freqs: Dict[int, int]) -> _Node:
    """
    Construye el árbol de Huffman a partir de las frecuencias de los símbolos.
    Usa un heap (cola de prioridad) para combinar los nodos de menor frecuencia.

    """
    heap: List[Tuple[int, int, _Node]] = []
    uid = 0

    # Creamos una hoja por cada símbolo
    for sym, f in freqs.items():
        heapq.heappush(heap, (f, uid, _Node(freq=f, sym=sym)))
        uid += 1

    if not heap:
        raise ValueError("Empty frequency table")

    # si solo hay 1 símbolo, necesitamos al menos 1 bit,y
    # para que el código tenga al menos 1 bit
    if len(heap) == 1:
        f, _, only = heap[0]
        dummy = _Node(freq=0, sym=None)
        return _Node(freq=f, left=dummy, right=only)

    # Combinamos los dos nodos de menor frecuencia hasta tener uno solo (la raíz)
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)  # Nodo con menor frecuencia
        f2, _, n2 = heapq.heappop(heap)  # Segundo nodo con menor frecuencia
        parent = _Node(freq=f1 + f2, left=n1, right=n2)  # Combinamos
        heapq.heappush(heap, (parent.freq, uid, parent))
        uid += 1

    return heap[0][2]


def _build_codebook(root: _Node) -> Dict[int, bitarray]:
    """
    Recorre el árbol y genera los códigos: izquierda=0, derecha=1

    """
    codes: Dict[int, bitarray] = {}

    def dfs(node: _Node, path: bitarray) -> None:
        # Llegamos a una hoja y guardamos el código
        if node.sym is not None:
            if len(path) == 0:
                codes[node.sym] = bitarray("0")  # caso 1 símbolo
            else:
                codes[node.sym] = path.copy()
            return

        # Nodo interno → seguir bajando
        assert node.left is not None and node.right is not None
        path.append(False)  # Izquierda = 0
        dfs(node.left, path)
        path.pop()
        path.append(True)   # Derecha = 1
        dfs(node.right, path)
        path.pop()

    dfs(root, bitarray())
    return codes


def _decode_one_symbol(bits: bitarray, start_idx: int, root: _Node) -> Tuple[int, int]:
    """
    Lee bits hasta llegar a una hoja del árbol. Devuelve el símbolo
    decodificado y dónde seguir leyendo.
    """
    node = root
    i = start_idx

    # Navegamos por el árbol hasta encontrar una hoja
    while node.sym is None:
        if i >= len(bits):
            raise ValueError("Truncated bitstream while decoding")
        b = bits[i]  # Leemos el siguiente bit
        i += 1
        node = node.right if b else node.left  # 1=derecha, 0=izquierda
        if node is None:
            raise ValueError("Invalid bitstream (null branch)")

    return node.sym, i


class _ContextModel:
    """
    Modelo probabilístico que mantiene contadores de frecuencia por contexto.
    El contexto son los N símbolos anteriores (N = order).
    Usa suavizado de Laplace: todos los símbolos empiezan con frecuencia 1.
    """
    def __init__(self, order: int, alphabet_size: int = 256) -> None:
        if order < 0:
            raise ValueError("order must be >= 0")
        # Relleno inicial del contexto: un valor fuera del alfabeto.
        self.PAD = alphabet_size
        self.order = order  # Número de símbolos previos que forman el contexto
        self.alphabet = list(range(alphabet_size))  # Alfabeto de símbolos (0-255)
        self._base = {s: 1 for s in self.alphabet}  # Suavizado: todos empiezan con frec=1
        self._counts: Dict[Tuple[int, ...], Dict[int, int]] = {}  # Contadores por contexto

    def ctx_init(self) -> List[int]:
        return [self.PAD] * self.order

    def freqs(self, ctx: Tuple[int, ...]) -> Dict[int, int]:
        """Frecuencias para este contexto. Si es nuevo, lo inicializamos."""
        d = self._counts.get(ctx)
        if d is None:
            # Primera vez que vemos este contexto: inicializamos con suavizado
            d = dict(self._base)
            self._counts[ctx] = d
        return d

    def update(self, ctx: Tuple[int, ...], sym: int) -> None:
        """Incrementa el contador del símbolo."""
        d = self.freqs(ctx)
        d[sym] += 1


def _header(shape, order: int, nbits: int) -> bytes:
    return (np.array([len(shape), *shape, order], dtype=np.uint32).tobytes()
            + np.array([nbits], dtype=np.uint64).tobytes())

def _read_header(f):
    num_dims = int(np.frombuffer(f.read(4), dtype=np.uint32)[0])
    shape = tuple(int(x) for x in np.frombuffer(f.read(4 * num_dims), dtype=np.uint32))
    order = int(np.frombuffer(f.read(4), dtype=np.uint32)[0])
    nbits = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
    return shape, order, nbits

class CoDec(EIC.CoDec):

    def __init__(self, args):
        logging.debug(f"trace args={args}")
        super().__init__(args)
        self.file_extension = ".huf"

        # Obtenemos el orden del modelo desde los argumentos
        self.order = int(getattr(args, "order", 0))
        if self.order < 0:
            raise ValueError("order must be >= 0")

    def compress_fn(self, img, fn):
        logging.debug(f"trace img.shape={img.shape}, dtype={img.dtype}")
        compressed_img = io.BytesIO()

        # Alfabeto denso: los valores distintos de la imagen (8 o 16
        # bits). Antes el alfabeto era siempre de 8 bits y fallaba con
        # los índices de 16 bits de las transformadas.
        flattened, alphabet_size, symbols_header = EIC.dense_symbols(img)
        # Al menos 2 símbolos: un árbol de Huffman de una sola hoja no
        # tiene códigos (el símbolo de más nunca aparece).
        alphabet_size = max(2, alphabet_size)

        # Creamos el modelo adaptativo
        model = _ContextModel(order=self.order, alphabet_size=alphabet_size)
        ctx_list = model.ctx_init()  # Inicializamos el contexto

        out_bits = bitarray(endian="big")  # Aquí guardamos todos los bits codificados

        # Codificar cada píxel
        for s in flattened:
            # Contexto = últimos N símbolos
            ctx = tuple(ctx_list) if self.order > 0 else tuple()

            # Obtenemos las frecuencias actuales para este contexto
            freqs = model.freqs(ctx)
            tree = _build_huffman_tree_from_freq(freqs)
            codebook = _build_codebook(tree)

            # Añadimos el código del símbolo al bitstream
            out_bits.extend(codebook[int(s)])

            # Actualizar frecuencias y deslizar contexto
            model.update(ctx, int(s))

            if self.order > 0:
                ctx_list.pop(0)
                ctx_list.append(int(s))

        # Code-stream: <cabecera> <bits>, con cabecera = número de
        # dimensiones (uint32), dimensiones (uint32), orden (uint32) y
        # número exacto de bits (uint64). Antes, la cabecera se guardaba
        # en {fn}_adaptive_huffman_tree.pkl.gz, pero las transformadas
        # espaciales llaman a compress() sin fn, por lo que todas las
        # subbandas (2D-DWT) y frames (III) compartían el mismo fichero.
        compressed_img.write(_header(img.shape, self.order, len(out_bits)))
        compressed_img.write(symbols_header)
        compressed_img.write(out_bits.tobytes())
        logging.info(f"Encoded {len(flattened)} symbols in {len(out_bits)} bits")

        return compressed_img

    def compress(self, img, fn="/tmp/encoded"):
        return self.compress_fn(img, fn)

    def decompress_fn(self, compressed_img, fn):
        compressed_img = io.BytesIO(compressed_img)

        # Cargar la cabecera (ver compress_fn())
        shape, order, nbits = _read_header(compressed_img)
        values = EIC.read_dense_symbols_header(compressed_img)

        # Cargar y recortar padding
        bits = bitarray(endian="big")
        bits.frombytes(compressed_img.read())

        # Quitamos los bits de padding que se añadieron al final
        if nbits < len(bits):
            bits = bits[:nbits]

        total_symbols = int(math.prod(shape))  # Cuántos píxeles tenemos que decodificar

        # Creamos el mismo modelo que en la codificación
        model = _ContextModel(order=order, alphabet_size=max(2, len(values)))
        ctx_list = model.ctx_init()

        decoded = []
        idx = 0

        # Decodificar símbolo por símbolo (mismo proceso que encoder)
        for _ in range(total_symbols):

            ctx = tuple(ctx_list) if order > 0 else tuple()

            # Reconstruimos el árbol con las mismas frecuencias
            freqs = model.freqs(ctx)
            tree = _build_huffman_tree_from_freq(freqs)

            sym, idx = _decode_one_symbol(bits, idx, tree)
            decoded.append(sym)

            # Actualizamos el modelo igual que hizo el codificador
            model.update(ctx, sym)

            if order > 0:
                ctx_list.pop(0)
                ctx_list.append(sym)

        # Reconstruimos la imagen con las dimensiones originales
        img = values[np.array(decoded, dtype=np.int64)].reshape(shape) if decoded else np.zeros(shape, dtype=values.dtype)
        return img

    def decompress(self, compressed_img, fn="/tmp/encoded"):
        return self.decompress_fn(compressed_img, fn)


if __name__ == "__main__":
    main.main(parser.parser, logging, CoDec)
