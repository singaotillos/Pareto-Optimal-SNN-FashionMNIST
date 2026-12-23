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


@unittest.skipIf(torch is None, "ML dependencies not installed")
class AuditTests(unittest.TestCase):
    def test_cached_first_layer_and_shared_bn(self):
        model=CompactSNN(steps=4)
        model.train()
        calls=[0,0]
        def hook1(*args): calls[0]+=1
        def hook2(*args): calls[1]+=1
        h1=model.conv1.register_forward_hook(hook1)
        h2=model.conv2.register_forward_hook(hook2)
        model(torch.randn(2,1,28,28))
        h1.remove(); h2.remove()
        self.assertEqual(calls,[1,4])
        self.assertEqual(model.bn1.num_batches_tracked.item(),1)
        self.assertEqual(model.bn2.num_batches_tracked.item(),4)
        # Exact count for all-one binary feature map versus valid padded convolution.
        ones=torch.ones(1,8,14,14)
        actual=torch.nn.functional.conv2d(ones,torch.ones(16,8,3,3),padding=1).sum()
        torch.testing.assert_close((ones*model.fanout).sum(),actual)

    def test_checkpoint_resume(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from src.checkpoints_v21 import save_checkpoint,restore_checkpoint
        from torch.utils.data import TensorDataset, DataLoader
        from src.research_v2 import seed_all
        seed_all(7)
        ds=TensorDataset(torch.randn(6,1,28,28),torch.arange(6))
        def setup():
            seed_all(42)
            model=CompactCNN()
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            rng=torch.Generator().manual_seed(42)
            return model,opt,rng
        def epoch(model,opt,rng):
            model.train()
            for x,y in DataLoader(ds,batch_size=2,shuffle=True,generator=rng):
                opt.zero_grad()
                loss=torch.nn.functional.cross_entropy(model(x)[0],y)
                loss.backward(); opt.step()
        a,oa,ga=setup(); epoch(a,oa,ga); epoch(a,oa,ga)
        b,ob,gb=setup(); epoch(b,ob,gb)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"resume.pt"
            identity={"protocol":"test"}
            save_checkpoint(path,identity,b,ob,gb,[{"epoch":1,"loss":1.}])
            c,oc,gc=setup()
            history,result=restore_checkpoint(path,identity,c,oc,gc)
            self.assertEqual(len(history),1); self.assertIsNone(result)
            epoch(c,oc,gc)
            for key,val in a.state_dict().items():
                torch.testing.assert_close(val,c.state_dict()[key])
            with self.assertRaises(ValueError):
                restore_checkpoint(path,{"protocol":"different"},c,oc,gc)

if __name__ == "__main__":
    unittest.main()
