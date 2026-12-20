import unittest
import torch
from twno import TWNO2d


class TestTiltWave(unittest.TestCase):
    def test_masked_plane(self):
        y,x = torch.meshgrid(torch.linspace(0,1,64),torch.linspace(0,1,64),indexing="ij")
        x,y = x[None].double(),y[None].double()
        mask = (((x-.5)**2 + (y-.5)**2) < .21).double()
        coeff = torch.tensor([[[2.,-1.,3.],[.5,1.,-2.]]],dtype=torch.float64)
        plane = TWNO2d.plane_from_beta(coeff,x,y)
        fit = TWNO2d.fit_plane(plane*mask+(1-mask)*100,mask,x,y)
        torch.testing.assert_close(fit,coeff,rtol=1e-6,atol=1e-6)
        field = torch.sin(8*x[:,None]+5*y[:,None])
        beta = TWNO2d.fit_plane(field,mask,x,y)
        wave = field - TWNO2d.plane_from_beta(beta,x,y)
        self.assertLess(TWNO2d.fit_plane(wave,mask,x,y).abs().max().item(),1e-6)

    def test_channels_and_size(self):
        model = TWNO2d()
        self.assertEqual(sum(p.numel() for p in model.parameters()),2648110)
        with self.assertRaises(ValueError):
            model(torch.zeros(1,19,64,64))
