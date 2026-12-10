"""Extend an already instrumented debug build to save masked weights at layer 19."""
from pathlib import Path
import sys

p=Path(sys.argv[1])/'examples/debug/debug.cpp'
s=p.read_text()
old='                 std::strcmp(t->name, "ffn_moe_weights_norm-19") == 0 ||\n'
new=old+'                 std::strcmp(t->name, "qstudy_expert_masked_weights-19") == 0 ||\n'
assert s.count(old)==1 and 'qstudy_expert_masked_weights-19' not in s
p.write_text(s.replace(old,new))
