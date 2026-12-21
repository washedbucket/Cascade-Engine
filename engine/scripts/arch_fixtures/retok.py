# Rewrites llama.cpp's random architecture fixtures with a SentencePiece tokenizer model (they carry a test-only
# one) so Cascade can open them, and copies their reference logits along.

import os, sys, shutil, logging
import gguf as _g; sys.path.insert(0, os.path.join(os.path.dirname(_g.__file__), 'scripts'))
import gguf
from gguf_new_metadata import copy_with_new_metadata, MetadataDetails, get_field_data
logging.disable(logging.CRITICAL)
src, dst = sys.argv[1], sys.argv[2]
only = sys.argv[3:]
os.makedirs(dst, exist_ok=True)
for name in sorted(os.listdir(src)):
    if not name.endswith('.gguf') or not os.path.exists(os.path.join(src, name + '.json')):
        continue
    stem = name[:-5]
    if only and not any(stem.startswith(o + '-') for o in only):
        continue
    out = os.path.join(dst, stem + '.gguf')
    reader = gguf.GGUFReader(os.path.join(src, name), 'r')
    arch = get_field_data(reader, gguf.Keys.General.ARCHITECTURE)
    writer = gguf.GGUFWriter(out, arch=arch, endianess=reader.endianess)
    meta = {gguf.Keys.Tokenizer.MODEL: MetadataDetails(gguf.GGUFValueType.STRING, 'llama')}
    empty = [f.name for f in reader.fields.values() if f.types and f.types[0] == gguf.GGUFValueType.ARRAY and len(f.data) == 0]
    copy_with_new_metadata(reader, writer, meta, empty)
    shutil.copy(os.path.join(src, name + '.json'), out + '.json')
    print(stem)
