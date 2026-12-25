"""Synthetic end-to-end smoke test; no downloads and no scientific results."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
    from src import research_v2
    from src.protocol_v21 import atomic_json, lock_from_validation
except ModuleNotFoundError as exc:
    if exc.name not in {"torch","torchvision","snntorch"}:
        raise
    torch=None

@unittest.skipIf(torch is None, "ML dependencies not installed")
class PipelineTests(unittest.TestCase):
    def test_validation_lock_test_and_completed_resume(self):
        from hashlib import sha256
        seen=[]
        class SyntheticFashion(torch.utils.data.Dataset):
            def __init__(self, root, train, download, transform):
                seen.append(train)
                self.targets=[i%10 for i in range(60 if train else 20)]
                self.x=torch.rand(len(self.targets),1,28,28,generator=torch.Generator().manual_seed(3 if train else 4))
            def __len__(self):
                return len(self.targets)
            def __getitem__(self,i):
                return self.x[i],self.targets[i]
        with TemporaryDirectory() as tmp, patch.object(research_v2.datasets,"FashionMNIST",SyntheticFashion), contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            def invoke(*args):
                with patch("sys.argv",["research_v2","--epochs","1","--batch-size","10",
                                      "--checkpoint-dir",str(root/"ckpts"),*map(str,args)]):
                    research_v2.main()
            val=root/"validation.json"
            invoke("--models","cnn","snn_energy","--steps","2","--seeds","42","123","--out",val)
            self.assertEqual(seen,[True])
            data=json.loads(val.read_text())
            self.assertEqual(len(data["runs"]),4)
            self.assertTrue(all(r["parameters"]==9146 for r in data["runs"]))
            self.assertTrue(all(r["samples"]==10 for r in data["runs"]))
            lock=root/"lock.json"
            atomic_json(lock,lock_from_validation(data,[0,1],sha256(val.read_bytes()).hexdigest()))
            with self.assertRaises(ValueError):
                invoke("--phase","test","--locked-config",lock,"--seeds","42","88","--out",root/"bad.json")
            self.assertNotIn(False,seen)
            test=root/"test.json"
            invoke("--phase","test","--locked-config",lock,"--seeds","11","19","--out",test)
            self.assertEqual(seen.count(False),1)
            result=json.loads(test.read_text())
            self.assertEqual(len(result["runs"]),4)
            self.assertTrue(all(r["samples"]==20 for r in result["runs"]))
            invoke("--phase","test","--locked-config",lock,"--seeds","11","19","--out",root/"resume.json","--resume")
            resumed=json.loads((root/"resume.json").read_text())
            self.assertEqual(result["runs"],resumed["runs"])

if __name__=="__main__":
    unittest.main()
