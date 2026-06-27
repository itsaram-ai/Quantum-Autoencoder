from classiq import qfunc, QBit, Output, allocate, H, create_model, synthesize

@qfunc
def main(q: Output[QBit]):
    allocate(1, q)
    H(q)

qprog = synthesize(create_model(main))
print("OK — Classiq cloud backend reachable, SDK 1.17.0")