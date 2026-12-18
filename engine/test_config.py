"""Integration test against a private engine. Never connect to the user's running app."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import socket

import soundfile as sf


class ConfigurationTest(unittest.TestCase):
    def api(self, path, body=None):
        data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        req = Request(self.base + '/api/' + path, data, {'Content-Type': 'application/json'})
        with urlopen(req, timeout=30) as response:
            return json.load(response)

    def wait(self, path, condition):
        end = time.monotonic() + 30
        while time.monotonic() < end:
            self.assertIsNone(self.process.poll())
            try:
                state = self.api(path)
                if condition(state):
                    return state
            except URLError:
                pass
            time.sleep(.05)
        self.fail(f'timed out waiting for {path}')

    def setUp(self):
        root = Path(os.environ.get('SECOND_LISTEN_DATA', '~/data/second-listen')).expanduser()
        self.audio = Path(os.environ.get('SECOND_LISTEN_TEST_AUDIO', root / 'test/1356.wav')).expanduser()
        if not self.audio.is_file():
            self.fail('Set SECOND_LISTEN_TEST_AUDIO to a 16 kHz mono speech WAV')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.base = f'http://127.0.0.1:{port}'
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        env = dict(os.environ, SECOND_LISTEN_DATA=folder.name)
        self.process = subprocess.Popen([sys.executable, Path(__file__).with_name('server.py'),
                                         '--no-check', '--port', str(port), '--sessions-folder', folder.name], env=env)
        self.addCleanup(self.process.wait)
        self.addCleanup(self.process.terminate)
        self.wait('health', lambda h: h['ready'])

    def test_hot_swap(self):
        base = self.api('config')
        self.assertFalse(base['check'])
        cancelled = self.api('start', {})['id']
        self.api('audio/' + cancelled, bytes(3200))
        self.assertEqual(self.api('cancel/' + cancelled, {}), {'cancelled': True})
        with self.assertRaises(HTTPError) as err:
            self.api('state/' + cancelled)
        self.assertEqual(err.exception.code, 404)
        self.assertFalse((self.folder / cancelled).exists())
        self.assertEqual(self.api('stats')['recording'], 0)
        self.assertEqual(base['version'], 'base')
        from huggingface_hub import snapshot_download
        weights = Path(snapshot_download('CohereLabs/cohere-transcribe-2.0-nano', local_files_only=True))
        candidate = self.folder / 'models/candidate'
        candidate.mkdir(parents=True)
        for file in weights.iterdir():
            (candidate / file.name).symlink_to(file)
        self.assertEqual(self.api('config', {'version': 'candidate'})['version'], 'candidate')
        self.assertEqual(self.api('config', {'version': 'base'}), base)
        for bad in [{'version': '../outside'}, {'version': 'missing'}, {'nano_bits': 2}, {'check': 1}, {'cache_limit_mb': -1}, {'port': 1},
                    {'redecode_ms': 0}, {'context_s': 35}, {'revise': 'false'}]:
            with self.assertRaises(HTTPError) as err:
                self.api('config', bad)
            self.assertEqual(err.exception.code, 400)
            self.assertEqual(self.api('config'), base)
        light = self.api('stats')['memory']['mlx_active_mb']
        sid = self.api('start', {})['id']
        with self.assertRaises(HTTPError) as err:
            self.api('config', {'nano_bits': 6, 'check': True})
        self.assertEqual(err.exception.code, 409)
        self.assertEqual(self.api('config'), base)
        change = dict(check=True, context_s=12.5, revise=False, join=False, redecode_ms=200, cache_limit_mb=64)
        self.assertEqual(self.api('config', change), base | change)
        self.assertTrue(self.api('health')['check_ready'])
        audio, sr = sf.read(self.audio, frames=16000 * 6, dtype='int16')
        self.assertEqual(sr, 16000)
        self.api('audio/' + sid, audio.tobytes())
        self.api('stop/' + sid, {})
        self.wait('state/' + sid, lambda s: s['done'])
        self.api('config', {'check': False})
        final = self.wait('state/' + sid, lambda s: not s['checks_pending'])
        self.assertTrue(final['segments'])
        self.assertTrue(all(g['check']['bits'] == 4 for g in final['segments']))
        self.assertFalse(self.api('health')['check_ready'])
        phrase = final['segments'][0]
        with urlopen(self.base + f"/api/segment/{sid}/{phrase['id']}/0") as response:
            clip, rate = sf.read(io.BytesIO(response.read()))
        self.assertEqual(rate, 16000)
        self.assertGreater(len(clip), 0)
        self.assertLessEqual(len(clip), len(audio))
        for bits in (6, 8, 16, 4):
            self.api('config', {'nano_bits': bits, 'check': True, 'check_bits': bits})
            h = self.api('health')
            self.assertEqual((h['nano_bits'], h['check_bits']), (bits, bits))
            self.assertGreater(self.api('stats')['memory']['mlx_active_mb'], light)
        self.assertEqual(self.api('config', base), base)
        self.assertLess(self.api('stats')['memory']['mlx_active_mb'], light + 100)
        self.api('save/' + sid, {'verified': False})
        saved = json.loads((self.folder / sid / 'session.json').read_text())
        self.assertEqual(saved['nano_bits'], 8)
        self.assertIsNotNone(saved['check_model'])
        self.assertEqual(self.api('state/' + sid)['segments'], final['segments'])


if __name__ == '__main__':
    unittest.main()
