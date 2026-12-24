"""Offline checks for the Bash NAIP archive downloader; no network requests."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).with_name('download_naip_2018.sh')
URL_PREFIX = 'https://naipeuwest.blob.core.windows.net/naip/v002/ca/2018/'
RELATIVE_PATH = 'ca_060cm_2018/42123/m_4212360_sw_10_060_20181011_20190210.tif'


class DownloadNaipTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.script = self.root / SCRIPT.name
        shutil.copyfile(SCRIPT, self.script)
        self.lists = self.root / 'wget_files/2018'
        self.lists.mkdir(parents=True)
        self.output = self.root / 'output with spaces/2018'
        self.tile = self.output / RELATIVE_PATH
        self.calls = self.root / 'wget_calls.txt'
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        wget = self.bin / 'wget'
        wget.write_text('''#!/usr/bin/env bash
set -eu
printf '%s\\n' "$@" >> "$WGET_CALLS"
for argument in "$@"; do
    case "$argument" in
        --output-document=*) destination=${argument#--output-document=} ;;
    esac
done
printf 'downloaded' >> "$destination"
exit "${WGET_EXIT_CODE:-0}"
''')
        wget.chmod(0o755)
        self.env = {
            **os.environ,
            'PATH': f'{self.bin}{os.pathsep}{os.environ["PATH"]}',
            'WGET_CALLS': str(self.calls),
            'WGET_EXIT_CODE': '0',
        }
        (self.lists / 'files_0.txt').write_text(
            f'wget -N -O {RELATIVE_PATH} {URL_PREFIX}{RELATIVE_PATH}\n'
        )

    def run_script(self, *arguments, script=None):
        return subprocess.run(
            ['bash', str(script or self.script), *arguments],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def download(self):
        return self.run_script('--output-dir', str(self.output), '--part', '0')

    def test_bundled_lists_dry_run_and_partitioning(self):
        expected_counts = (2769, 2769, 2770, 2769)
        all_rows = set()
        for part, count in enumerate(expected_counts):
            result = self.run_script(
                '--output-dir', str(self.output), '--part', str(part), '--dry-run',
                script=SCRIPT,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = result.stdout.splitlines()
            self.assertEqual(len(rows), count)
            for row in rows:
                url, destination = row.split('\t')
                self.assertEqual(destination, str(self.output / url.removeprefix(URL_PREFIX)))
            all_rows.update(rows)
        result = self.run_script('--output-dir', str(self.output), '--dry-run', script=SCRIPT)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(all_rows), 11077)
        self.assertEqual(set(result.stdout.splitlines()), all_rows)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.calls.exists())

    def test_download_then_skip_completed_tile(self):
        result = self.download()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.tile.read_text(), 'downloaded')
        self.assertFalse(Path(f'{self.tile}.part').exists())
        calls = self.calls.read_text()
        self.assertIn('--continue\n', calls)
        self.assertIn(f'{URL_PREFIX}{RELATIVE_PATH}', calls)
        result = self.download()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls.read_text(), calls)
        self.assertIn('skipped: 1', result.stderr)

    def test_failed_transfer_is_resumed_before_publishing(self):
        self.env['WGET_EXIT_CODE'] = '4'
        result = self.download()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.tile.exists())
        partial = Path(f'{self.tile}.part')
        self.assertEqual(partial.read_text(), 'downloaded')
        self.env['WGET_EXIT_CODE'] = '0'
        result = self.download()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.tile.read_text(), 'downloadeddownloaded')
        self.assertFalse(partial.exists())

    def test_empty_final_tile_is_downloaded_again(self):
        self.tile.parent.mkdir(parents=True)
        self.tile.touch()
        result = self.download()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.tile.read_text(), 'downloaded')

    def test_reject_invalid_arguments(self):
        for arguments in ((), ('--output-dir',), ('--part', '4'), ('--unknown',)):
            with self.subTest(arguments=arguments):
                result = self.run_script(*arguments)
                self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.calls.exists())
        self.assertEqual(self.run_script('--help').returncode, 0)

    def test_reject_malformed_list_without_executing_it(self):
        (self.lists / 'files_0.txt').write_text('touch unexpected_file\n')
        result = self.download()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Invalid download entry', result.stderr)
        self.assertFalse((self.root / 'unexpected_file').exists())
        self.assertFalse(self.output.exists())
        self.assertFalse(self.calls.exists())


if __name__ == '__main__':
    unittest.main()
