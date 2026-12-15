"""DirectML 可选开关的离线单测（不依赖真实显卡/DLL）。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from maapetit.agent import coastal_ai, inland_ai, ort_ctypes, task_control


class TestDmlGating(unittest.TestCase):
    def test_coreml_summary_is_not_reported_as_cpu(self):
        with patch.object(ort_ctypes, "_BACKEND_LOGGED", {(False, "coreml"), (False, "cpu")}):
            self.assertEqual(ort_ctypes.current_ort_provider(), "coreml")

    def test_dml_disabled_by_default(self):
        with patch.dict(os.environ, {"MAAPETIT_ORT_DML": ""}):
            os.environ.pop("MAAPETIT_ORT_DML", None)
            self.assertFalse(ort_ctypes._dml_enabled())

    def test_dml_enabled_by_env(self):
        with patch.dict(os.environ, {"MAAPETIT_ORT_DML": "1"}):
            self.assertTrue(ort_ctypes._dml_enabled())

    def test_dml_explicit_disable(self):
        with patch.dict(os.environ, {"MAAPETIT_ORT_DML": "0"}):
            self.assertFalse(ort_ctypes._dml_enabled())

    def test_ui_switch_supplies_task_setting_and_env_can_override(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "options/Runtime.json").read_text(encoding="utf-8"))
        self.assertIn("DirectMLAcceleration", config["global_option"])
        self.assertIn("DirectMLAcceleration", config["setting"][0]["option"])
        option = config["option"]["DirectMLAcceleration"]
        self.assertEqual(option["default_case"], "No")

        carriers = json.loads((root / "resource/pipeline/runtime_options.json").read_text(encoding="utf-8"))
        self.assertFalse(carriers["MaaPetit_DirectMLAcceleration"]["custom_action_param"]["enabled"])
        for case in option["cases"]:
            params = case["pipeline_override"]["MaaPetit_DirectMLAcceleration"]["custom_action_param"]
            context = SimpleNamespace(get_node_data=lambda _name: {"action": {"param": {"custom_action_param": params}}})
            foreground = task_control.ForegroundSession(context)
            with patch.object(task_control, "active_session", return_value=foreground), patch.dict(os.environ, {"MAAPETIT_ORT_DML": ""}):
                self.assertEqual(ort_ctypes._dml_enabled(), case["name"] == "Yes")
                with patch.dict(os.environ, {"MAAPETIT_ORT_DML": "0"}):
                    self.assertFalse(ort_ctypes._dml_enabled())

    def test_switch_does_not_reuse_model_from_other_backend(self):
        cpu = SimpleNamespace(ready=True)
        gpu = SimpleNamespace(ready=True)
        with patch.object(coastal_ai, "_FISH_DETECTORS", {}), patch.object(
            coastal_ai, "FishDetectorAI", side_effect=(cpu, gpu),
        ) as load, patch.object(coastal_ai, "_dml_enabled", side_effect=(False, True, False)):
            self.assertIs(coastal_ai.get_fish_detector(), cpu)
            self.assertIs(coastal_ai.get_fish_detector(), gpu)
            self.assertIs(coastal_ai.get_fish_detector(), cpu)
            self.assertEqual(load.call_count, 2)

    def test_device_candidates_default_zero_first(self):
        with patch.dict(os.environ, {"MAAPETIT_DML_DEVICE": ""}):
            os.environ.pop("MAAPETIT_DML_DEVICE", None)
            cands = ort_ctypes._dml_device_candidates()
        self.assertEqual(cands[0], 0)
        self.assertEqual(len(cands), len(set(cands)))

    def test_device_candidates_respects_env(self):
        with patch.dict(os.environ, {"MAAPETIT_DML_DEVICE": "2"}):
            cands = ort_ctypes._dml_device_candidates()
        self.assertEqual(cands[0], 2)

    def test_device_candidates_excludes_software_fallback_when_dxgi_succeeds(self):
        with (
            patch.dict(os.environ, {"MAAPETIT_DML_DEVICE": ""}),
            patch.object(ort_ctypes, "_dxgi_hardware_adapters", return_value=[0]),
        ):
            os.environ.pop("MAAPETIT_DML_DEVICE", None)
            self.assertEqual(ort_ctypes._dml_device_candidates(), [0])

    def test_hardware_key_is_empty_without_dxgi(self):
        with patch.object(ort_ctypes, "os", SimpleNamespace(name="posix")):
            self.assertEqual(ort_ctypes.dml_hardware_key(), ())

    def test_hardware_key_only_contains_hardware_indices_and_model_ids(self):
        def create_factory(_iid, out):
            out._obj.value = 1
            return 0

        def enum_adapter(_factory, index, out):
            out._obj.value = index + 1
            return 0 if index < 3 else -1

        def get_desc(adapter, out):
            desc = out._obj
            desc.Description = "Private name"
            desc.Flags = 2 if adapter.value == 2 else 0
            desc.VendorId = 10
            desc.DeviceId = adapter.value + 20
            return 0

        # Replace the COM vtables without ever dereferencing a native pointer.
        api = SimpleNamespace(**vars(ort_ctypes.ctypes))
        api.WinDLL = lambda _: SimpleNamespace(CreateDXGIFactory1=create_factory)
        api.cast = lambda *_: range(13)
        api.WINFUNCTYPE = lambda *_: {2: lambda _: 0, 10: get_desc, 12: enum_adapter}.__getitem__
        with patch.object(ort_ctypes, "os", SimpleNamespace(name="nt")), patch.object(ort_ctypes, "ctypes", api):
            self.assertEqual(ort_ctypes.dml_hardware_key(), ((0, 10, 21), (2, 10, 23)))
            self.assertEqual(ort_ctypes._dxgi_hardware_adapters(), [0, 2])


class TestPondModelDevices(unittest.TestCase):
    def setUp(self):
        self.session = SimpleNamespace(directml_enabled=True)
        self.enterContext(patch.object(task_control, "active_session", return_value=self.session))
        self.enterContext(patch.object(ort_ctypes, "sys", SimpleNamespace(platform="win32")))
        self.enterContext(patch.object(ort_ctypes, "os", SimpleNamespace(environ={})))
        self.enterContext(patch.object(ort_ctypes, "_BACKEND_LOGGED", set()))
        self.enterContext(patch.object(ort_ctypes, "_DML_FATAL", {"reason": None}))
        self.enterContext(patch.object(coastal_ai, "_FISH_DETECTORS", {}))
        self.enterContext(patch.object(inland_ai, "_INLAND_SEGMENTERS", {}))
        self.enterContext(patch.object(Path, "is_file", return_value=True))
        self.enterContext(patch.object(Path, "read_bytes", return_value=b"model"))

        # Exercise the real session creation and fallback loop, faking only native calls.
        def set_output(*args):
            args[-1]._obj.value = 1

        self.runtime = Mock(version="test")
        for name in ("CreateSessionOptions", "CreateSessionFromArray", "SessionGetInputCount", "SessionGetOutputCount"):
            getattr(self.runtime, name).side_effect = set_output
        self.enterContext(patch.object(ort_ctypes, "get_ort_runtime", return_value=self.runtime))
        self.enterContext(patch.object(ort_ctypes, "_dml_device_candidates", return_value=[2]))
        self.append = self.enterContext(patch.object(ort_ctypes, "_append_dml", return_value=True))
        self.enterContext(patch.object(ort_ctypes.OrtCtypesSession, "_query_io_name", return_value=b"x"))
        self.warmup = self.enterContext(patch.object(ort_ctypes.OrtCtypesSession, "run"))

    def test_independent_choices_follow_switch_and_share_only_the_same_backend(self):
        fish = coastal_ai.get_fish_detector
        water = inland_ai.get_inland_segmenter
        cpu_fish = fish(use_dml=False)
        self.assertEqual(cpu_fish.device, "cpu")
        self.append.assert_not_called()
        gpu_water = water(use_dml=True)
        self.assertEqual(gpu_water.device, "dml:2")
        self.assertEqual(self.runtime.CreateSessionFromArray.call_count, 2)
        self.assertIs(water(), gpu_water)
        gpu_fish, cpu_water = fish(), water(use_dml=False)
        self.assertEqual((gpu_fish.device, cpu_water.device), ("dml:2", "cpu"))
        for model in (cpu_fish, gpu_fish, cpu_water, gpu_water):
            self.assertEqual(model.backend, "onnxruntime")
            with self.assertRaises(AttributeError):
                model.device = "cpu"
        self.session.directml_enabled = False
        self.assertIs(fish(), cpu_fish)
        self.assertIs(water(), cpu_water)
        self.assertIs(fish(use_dml=True), cpu_fish)
        self.assertIs(water(use_dml=True), cpu_water)
        self.session.directml_enabled = True
        self.assertIs(fish(use_dml=True), gpu_fish)
        self.assertIs(water(), gpu_water)
        self.assertEqual(self.runtime.CreateSessionFromArray.call_count, 4)

    def test_line_model_and_device_are_independent_cache_keys(self):
        get = inland_ai.get_inland_segmenter
        v4, v6 = get("v4"), get("v6")
        self.assertIsNot(v4, v6)
        self.assertIs(get("V4"), v4)
        self.assertEqual((v4.input_w, v4.input_h), (320, 192))
        self.assertEqual((v6.input_w, v6.input_h), (480, 288))
        cpu = get("v4", use_dml=False)
        self.assertEqual((cpu.model_path, cpu.device), (v4.model_path, "cpu"))
        self.assertEqual(v4.device, "dml:2")

    def test_concurrent_requests_only_load_each_backend_once(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            models = list(pool.map(lambda dml: inland_ai.get_inland_segmenter(use_dml=dml), [True, False] * 8))
        for i, model in enumerate(models):
            self.assertIs(model, models[i % 2])
        self.assertEqual(self.runtime.CreateSessionFromArray.call_count, 2)

    def test_unavailable_provider_and_failed_warmup_report_cpu(self):
        self.append.return_value = False
        fish = coastal_ai.get_fish_detector()
        self.warmup.assert_not_called()
        self.append.return_value = True
        self.warmup.side_effect = ort_ctypes.OrtCtypesError("driver error")
        water = inland_ai.get_inland_segmenter()
        self.warmup.assert_called_once()
        self.runtime.ReleaseSession.assert_called_once()
        self.assertEqual(self.runtime.CreateSessionFromArray.call_count, 3)
        self.assertEqual((fish.device, water.device), ("cpu", "cpu"))
        self.assertEqual(water._net.execution_provider, "CPUExecutionProvider")
        self.assertEqual(ort_ctypes.current_ort_provider(), "dml_fallback_cpu")
        self.assertIs(inland_ai.get_inland_segmenter(), water)

    def test_opencv_fallback_and_closed_device(self):
        with patch.object(ort_ctypes, "get_ort_runtime", return_value=None), patch.object(
            coastal_ai.cv2.dnn, "readNetFromONNX",
        ):
            for factory in (coastal_ai.FishDetectorAI, inland_ai.InlandSegmenterAI):
                model = factory()
                self.assertEqual((model.backend, model.device), ("opencv_dnn", "opencv_dnn"))
                model.close()
                self.assertEqual((model.backend, model.device), ("none", "none"))

    def test_pond_override_does_not_change_other_models_or_bypass_task_setting(self):
        self.enterContext(patch.object(coastal_ai, "_COASTAL_SEGMENTERS", {}))
        self.enterContext(patch.object(coastal_ai, "_RETICLE_CLASSIFIERS", {}))
        coastal_ai.get_fish_detector(use_dml=False)
        inland_ai.get_inland_segmenter(use_dml=False)
        coastal_ai.get_coastal_segmenter()
        coastal_ai.get_reticle_classifier()
        self.assertEqual(self.append.call_count, 2)
        self.assertEqual(ort_ctypes.create_ort_session(b"ocr").backend_device, "dml:2")
        self.session.directml_enabled = False
        self.assertEqual(ort_ctypes.create_ort_session(b"ocr", use_dml=True).backend_device, "cpu")
        coastal_ai.get_coastal_segmenter()
        coastal_ai.get_reticle_classifier()
        self.assertEqual(self.append.call_count, 3)
        self.assertEqual(self.runtime.CreateSessionFromArray.call_count, 8)


if __name__ == "__main__":
    unittest.main()
