import unittest
from importlib.util import find_spec
@unittest.skipUnless(find_spec("torch"),"Optional PyTorch dependency not installed")
class NeuralTests(unittest.TestCase):
    def test_shapes_and_forward(self):
        import torch
        from gridload_models import RecurrentForecast
        torch.set_num_threads(1)
        for kind in ("lstm","gru"):
            net=RecurrentForecast(kind)
            out=net(torch.zeros(3,168),torch.zeros(3,11))
            self.assertEqual(tuple(out.shape),(3,24))
            self.assertTrue(torch.isfinite(out).all())
    def test_fit_and_predict(self):
        import numpy as np
        from gridload_models import fit,predict
        rng=np.random.default_rng(3)
        x=rng.normal(size=(16,168)); c=rng.normal(size=(16,11)); y=rng.normal(size=(16,24))
        model, h=fit("gru",x[:12],c[:12],y[:12],x[12:],c[12:],y[12:],epochs=1)
        self.assertEqual(len(h),1)
        self.assertEqual(predict(model,x[12:],c[12:]).shape,(4,24))
