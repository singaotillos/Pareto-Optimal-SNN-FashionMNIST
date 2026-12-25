import unittest
from src.protocol_v21 import SCHEMA, check_lock, lock_from_validation, digest

class ProtocolTests(unittest.TestCase):
    def fixture(self):
        configs=[dict(mode="cnn",steps=1,**{"lambda":0.,"lr":.001}),
                 dict(mode="snn_energy",steps=4,**{"lambda":.08,"lr":.002})]
        settings={"dataset":"fashion","split_seed":2026,"epochs":20,"batch_size":128,
                  "widths":[8,16],"mac_pj":4.6,"ac_pj":.9}
        return {"schema":SCHEMA,"source":"trained_runs","protocol":{**settings,"phase":"validation","seeds":[1,2]},
                "split_sha256":"split","code_sha256":"code",
                "runs":[{"config":c,"seed":s} for c in configs for s in [1,2]],
                "summaries":[{"config":c,"n":2} for c in configs]}
    def test_lock_matches_and_rejects_changes(self):
        data=self.fixture()
        lock=lock_from_validation(data,[0,1],digest(data))
        self.assertEqual(check_lock(lock,lock["settings"],"split","code",[3,4]),lock["configs"])
        with self.assertRaises(ValueError):
            check_lock(lock,{**lock["settings"],"epochs":21},"split","code",[3,4])
        with self.assertRaises(ValueError):
            check_lock(lock,lock["settings"],"other_split","code",[3,4])
        with self.assertRaises(ValueError):
            check_lock(lock,lock["settings"],"split","code",[2,4])
    def test_incomplete_and_test_rejected(self):
        data=self.fixture()
        data["runs"].pop()
        with self.assertRaises(ValueError): lock_from_validation(data,[0,1],"sha")
        data=self.fixture()
        data["protocol"]["phase"]="test"
        with self.assertRaises(ValueError): lock_from_validation(data,[0,1],"sha")
