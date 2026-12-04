"""Guard the default startup contract without needing a running Docker daemon."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which('docker'), 'Docker Compose is not installed')
class DefaultStack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env.pop('BAXTER_EMULATOR', None)
        env.pop('COMPOSE_PROFILES', None)
        result = subprocess.run(
            ['docker', 'compose', '-f', str(root / 'compose.yaml'),
             '--env-file', str(root / '.env.example'), 'config', '--format', 'json'],
            env=env, capture_output=True, text=True, check=True,
        )
        cls.services = json.loads(result.stdout)['services']

    def test_emulator_is_in_default_stack(self):
        for name in ('master', 'virtual-baxter', 'bridge'):
            with self.subTest(service=name):
                self.assertIn(name, self.services)
                self.assertFalse(self.services[name].get('profiles'))
                self.assertIn('healthcheck', self.services[name])

    def test_dashboard_waits_for_emulator_readiness(self):
        edges = (
            ('virtual-baxter', 'master'), ('bridge', 'master'),
            ('bridge', 'virtual-baxter'), ('web', 'bridge'),
            ('studio', 'web'),
        )
        for service, dependency in edges:
            with self.subTest(service=service, dependency=dependency):
                self.assertEqual(
                    self.services[service]['depends_on'][dependency]['condition'],
                    'service_healthy',
                )


if __name__ == '__main__':
    unittest.main()
