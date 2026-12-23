import unittest
try:
    import torch
    from src.research_v2 import CompactCNN, CompactSNN, loss_for, stratified_indices
    from src.energy import Costs
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "torchvision", "snntorch"}:
        raise
    torch = None

@unittest.skipIf(torch is None, "ML dependencies not installed")
class ModelTests(unittest.TestCase):
    def test_matched_and_gradient(self):
        cnn, snn = CompactCNN(), CompactSNN(steps=2)
        self.assertEqual(sum(p.numel() for p in cnn.parameters()), 9146)
        self.assertEqual(sum(p.numel() for p in snn.parameters()), 9146)
        x = torch.randn(2,1,28,28)
        y = torch.tensor([0,1])
        out, a = snn(x)
        self.assertEqual(tuple(out.shape), (2,10))
        self.assertTrue(a["ac2"].requires_grad)
        loss_for(snn,out,y,a,"snn_energy",.08,Costs()).backward()
        self.assertTrue(torch.isfinite(snn.conv1.weight.grad).all())
        snn.eval()
        with torch.no_grad():
            first,_ = snn(x)
            snn(torch.randn_like(x))
            again,_ = snn(x)
        torch.testing.assert_close(first, again)
    def test_split(self):
        targets = [0]*12+[1]*12
        train, val = stratified_indices(targets,1/6,7)
        self.assertEqual(len(val),4)
        self.assertFalse(set(train)&set(val))
        self.assertEqual(sorted(train+val),list(range(24)))
        self.assertEqual((train,val),stratified_indices(targets,1/6,7))
    def test_cifar_shape(self):
        model = CompactSNN(channels=3,size=32,steps=1).eval()
        with torch.no_grad():
            out,_ = model(torch.zeros(2,3,32,32))
        self.assertEqual(tuple(out.shape),(2,10))

if __name__ == "__main__":
    unittest.main()
