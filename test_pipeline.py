import unittest,tempfile,math
from pathlib import Path
import torch
from data import load,Clips
from model import TorqueNet
from energy import losses,fit_stats,residual
from make_demo import generate
from train import train
from evaluate import evaluate


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        generate(self.root)
        self.rows,self.cfg=load(self.root,"train")

    def test_default_model_causality(self):
        b=Clips(self.rows)[0]
        net=TorqueNet(**self.cfg).eval()
        args=[b[k][None] for k in ("xyz","uv","visual")]
        with torch.no_grad():
            y=net(*args)
            self.assertEqual(tuple(y.shape),(1,16,11))
            for x in args:
                x[:,8:]+=3
            torch.testing.assert_close(net(*args)[:,:8],y[:,:8])

    def test_intervals_and_gradient(self):
        clips=Clips(self.rows)
        self.assertEqual(len(clips),8*17)
        self.assertEqual(len(clips[16]["action"]),15)
        b=clips[1]
        stats=fit_stats(self.rows)
        p=torch.zeros_like(b["tau"],requires_grad=True)
        losses(p,b,stats)[1].backward()
        self.assertGreater(p.grad.abs().sum().item(),0)
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(p.grad[-1].abs().sum().item(),0)

    def test_known_work(self):
        b=dict(angle=torch.tensor([[0.],[.5]]),delta=torch.tensor([3.]),external=torch.tensor([1.]))
        self.assertEqual(residual(torch.tensor([[4.],[100.]]),b).item(),0)

    def test_train_reload_and_overlap(self):
        generate(self.root,7)
        path=self.root/"test.pt"
        train(self.root,path,epochs=1,batch=4,small=True,stride=16)
        result=evaluate(self.root,path)
        self.assertEqual(result["frames"],64)
        self.assertEqual(len(result["per_joint"]),7)
        self.assertTrue(math.isfinite(result["mPJE"]))
        (self.root/"test"/"bad.npz").write_bytes((self.root/"train"/"s0_a0.npz").read_bytes())
        with self.assertRaisesRegex(ValueError,"overlap"):
            evaluate(self.root,path)


if __name__=="__main__":
    unittest.main()
