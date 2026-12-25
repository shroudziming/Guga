import unittest
from unittest.mock import patch

from guga.models.factory import create_chat_model


class LocalModelRoutingTest(unittest.TestCase):
    @patch.dict("os.environ", {"Guga_MODEL_PROVIDER": "local"})
    @patch("guga.models.factory.QwenVLChatModel")
    @patch("guga.models.factory.QwenChatModel")
    def test_text_and_vision_models_use_separate_adapters(self, text, vision):
        for model in ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"):
            self.assertIs(create_chat_model(model), text.return_value)
        self.assertIs(create_chat_model("Qwen/Qwen2.5-VL-3B-Instruct"), vision.return_value)
        self.assertEqual(text.call_count, 2)
        self.assertEqual(vision.call_count, 1)
