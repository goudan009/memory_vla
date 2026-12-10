"""Validate the installable app assets through the actual HTTP handler."""
import json
import re
from pathlib import Path
import struct
import sys
import threading
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation/scripts'))
import view_results as viewer


def test_app_identity_and_assets_are_served_on_each_entry_page():
    with viewer.ThreadingHTTPServer(('127.0.0.1', 0), viewer.Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base + '/workbench.webmanifest') as response:
                assert response.headers.get_content_type() == 'application/manifest+json'
                assert response.headers['Cache-Control'] == 'no-cache'
                manifest = json.load(response)
            assert manifest['name'] == manifest['short_name'] == '4090 工作台'
            assert manifest['id'] == manifest['start_url'] == manifest['scope'] == '/'
            assert manifest['display'] == 'standalone'
            for icon in manifest['icons']:
                with urlopen(base + icon['src']) as response:
                    assert response.headers.get_content_type() == 'image/png'
                    body = response.read()
                assert body[:8] == b'\x89PNG\r\n\x1a\n'
                width, height = struct.unpack('>II', body[16:24])
                assert icon['sizes'] == f'{width}x{height}'
            with urlopen(base + '/workbench_install.js') as response:
                assert response.headers.get_content_type() == 'application/javascript'
                assert 'beforeinstallprompt' in response.read().decode()
            with urlopen(base + '/workbench_theme.css') as response:
                assert response.headers.get_content_type() == 'text/css'
                assert response.headers['Cache-Control'] == 'no-cache'
            for route, mime in [('/workbench_shell.js', 'application/javascript'), ('/workbench_shell.css', 'text/css')]:
                with urlopen(base + route) as response:
                    assert response.headers.get_content_type() == mime
            for route in ['/', '/workbench']:
                with urlopen(base + route) as response:
                    page = response.read().decode()
                assert '<title>4090 工作台</title>' in page
                assert 'rel="manifest" href="/workbench.webmanifest"' in page
                assert 'src="/workbench_install.js" defer' in page
                # Version numbers advance when static assets change. Verify
                # cache-busting and that the actual versioned URL is served.
                for attribute, asset, mime in (
                    ('href', 'workbench_theme.css', 'text/css'),
                    ('src', 'workbench_shell.js', 'application/javascript'),
                ):
                    match = re.search(rf'{attribute}="(/{re.escape(asset)}\?ui=[1-9][0-9]*)"', page)
                    assert match, f'{asset} lacks a versioned reference'
                    with urlopen(base + match.group(1)) as response:
                        assert response.headers.get_content_type() == mime
                        assert response.headers['Cache-Control'] == 'no-cache'
        finally:
            server.shutdown()
            thread.join(timeout=5)
