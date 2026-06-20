import os
import unittest
import json
from src.utils.logger import get_logger

class TestLogger(unittest.TestCase):
    
    def test_logger_creation(self):
        logger = get_logger("test_logger")
        self.assertIsNotNone(logger)
        
    def test_structured_log_output(self):
        logger = get_logger("test_logger")
        
        # Log a test message with extra attributes
        test_msg = "This is a unit test log message"
        logger.info(test_msg, extra={"extra_ctx": {"user_id": 42}})
        
        # Verify that pipeline.jsonl exists and contains our logged message
        log_file = "logs/pipeline.jsonl"
        self.assertTrue(os.path.exists(log_file))
        
        found = False
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if data.get("message") == test_msg:
                        found = True
                        self.assertEqual(data.get("logger"), "test_logger")
                        self.assertEqual(data.get("user_id"), 42)
                        break
                except json.JSONDecodeError:
                    continue
        self.assertTrue(found, "Log message with extra context was not found in the jsonl log file")

if __name__ == "__main__":
    unittest.main()
