"""Self-contained CPU smoke test; no downloads or writable project folder required."""
import tempfile
from pathlib import Path
import math
import unittest
import torch
import test_pipeline
from make_demo import generate
from train import train
from evaluate import evaluate

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_pipeline)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as root:
        generate(root,11)
        path = Path(root)/"model.pt"
        train(root,path,epochs=1,batch=2,stride=16)
        result = evaluate(root,path)
        if result["frames"]!=64 or len(result["targets"])!=11 or not math.isfinite(result["mPJE"]):
            raise RuntimeError(result)
        print("PASS: synthetic CPU training, checkpoint reload and evaluation",result["mPJE"])
