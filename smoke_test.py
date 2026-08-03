"""Check that the Classiq cloud is reachable, by synthesising one small circuit."""
from importlib.metadata import version

from classiq import qfunc, QBit, Output, allocate, H, create_model, synthesize

@qfunc
def main(q: Output[QBit]):
    allocate(1, q)
    H(q)

qprog = synthesize(create_model(main))
print(f"OK — Classiq cloud backend reachable, SDK {version('classiq')}")