"""CPU smoke tests for both LoRA naming conventions and fail-closed coverage."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from safetensors.numpy import save_file
from lora_merge import Merge, FINAL, parse_spec, V5


class LoRATest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.base = Path(self.d.name)/"anima-base-v1.0.safetensors"
        self.lora = self.base.with_name("test.safetensors")
        self.w = np.ones((2,3),np.float32)
        self.a = np.array([[1,2,3],[2,-1,0]],np.float16)
        self.b = np.array([[2,0],[0,-1]],np.float16)
        save_file({FINAL:self.w},self.base)

    def test_formats(self):
        for stem,down,up,alpha in (("lora_unet_final_layer_linear","lora_down","lora_up",True),
                                  ("diffusion_model.final_layer.linear","lora_A","lora_B",False)):
            data = {f"{stem}.{down}.weight":self.a, f"{stem}.{up}.weight":self.b}
            if alpha:
                data[stem+".alpha"]=np.array(4,np.float32)
            save_file(data,self.lora)
            m = Merge(self.base,str(self.lora)+":0.5")
            with self.assertRaises(ValueError):
                m.audit()
            delta = np.array([[2,4,6],[-2,1,0]])
            np.testing.assert_array_equal(m.apply(FINAL,self.w),self.w+delta*(1 if alpha else .5))
            m.audit()
            del m

    def test_failures(self):
        a,b = ("lora_unet_final_layer_linear.lora_"+k+".weight" for k in ("down","up"))
        for data in ({a:self.a},{a:self.a,b:self.b,"bad.alpha":self.b},{a:self.b,b:self.a}):
            save_file(data,self.lora)
            with self.assertRaises(ValueError):
                Merge(self.base,str(self.lora))
        save_file({a:self.a,b:self.b},self.lora.with_name(V5))
        with self.assertRaises(ValueError):
            Merge(self.base,str(self.lora.with_name(V5))+":0.75")
        self.assertEqual(parse_spec(r"D:\L\file.safetensors"),(Path(r"D:\L\file.safetensors"),1.0))


if __name__ == "__main__":
    unittest.main()
