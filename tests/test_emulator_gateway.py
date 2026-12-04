"""An emulator reconnect should present an actionable error to the dashboard."""
import importlib.util
from pathlib import Path
import socket
import sys
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'web'))
spec = importlib.util.spec_from_file_location('emulator_gateway', ROOT / 'web/server.py')
gateway = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gateway)


class EmulatorGateway(unittest.TestCase):
    def test_dns_failure_has_recovery_instructions(self):
        handler = object.__new__(gateway.Handler)
        handler.error = Mock()
        failure = URLError(socket.gaierror(-3, 'Temporary failure in name resolution'))
        with patch.object(gateway.urllib.request, 'urlopen', side_effect=failure):
            handler.proxy('http://bridge:8090/status')
        status, message = handler.error.call_args.args
        self.assertEqual(status, 503)
        self.assertIn('starting or reconnecting', message)
        self.assertIn('./start.sh', message)
        self.assertNotIn('name resolution', message)


if __name__ == '__main__':
    unittest.main()
