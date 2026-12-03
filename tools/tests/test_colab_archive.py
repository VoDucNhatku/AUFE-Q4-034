"""Archive selection tests; no Google credentials, network or actual dataset."""
import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from tools.build_spatial_colab import parse_drive_file, resolve_archive, notebook_spec


class ArchiveSelectionTests(unittest.TestCase):
    def test_missing_archive_explains_account_access(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(FileNotFoundError, 'No GAIC.zip.*another Google account'):
                resolve_archive(root)

    def test_multiple_archives_have_distinct_error_and_paths(self):
        with tempfile.TemporaryDirectory() as root:
            for folder in ('first', 'second'):
                path = Path(root)/folder/'GAIC.zip'
                path.parent.mkdir()
                path.touch()
            with self.assertRaisesRegex(ValueError, 'Multiple GAIC.zip.*ARCHIVE_PATH'):
                resolve_archive(root)
            self.assertEqual(resolve_archive(root, str(path)), path)

    def test_single_archive_and_named_directory(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/'GAIC.zip').mkdir()
            path = Path(root)/'data'/'GAIC.zip'
            path.parent.mkdir()
            path.touch()
            self.assertEqual(resolve_archive(root), path)

    def test_explicit_missing_file_and_conflicting_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(FileNotFoundError, 'not a file visible'):
                resolve_archive(root, str(Path(root)/'missing.zip'))
            with self.assertRaisesRegex(ValueError, 'only one'):
                resolve_archive(root, 'some.zip', 'synthetic_archive_123')

    def test_drive_url_routes_to_authenticated_download(self):
        callback = Mock(return_value=Path('/synthetic/GAIC.zip'))
        link = 'https://drive.google.com/file/d/synthetic_archive_123/view'
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(resolve_archive(root, archive_drive_url=link, download=callback),
                             Path('/synthetic/GAIC.zip'))
        callback.assert_called_once_with(link, Path('/content/aufe-input/GAIC.zip'))

    def test_file_url_id_and_resource_key(self):
        for value in ('synthetic_archive_123',
                      'https://drive.google.com/file/d/synthetic_archive_123/view',
                      'https://drive.google.com/open?id=synthetic_archive_123'):
            self.assertEqual(parse_drive_file(value), ('synthetic_archive_123', ''))
        self.assertEqual(parse_drive_file('https://drive.google.com/file/d/synthetic_archive_123/view?resourcekey=test_key'),
                         ('synthetic_archive_123', 'test_key'))

    def test_folder_my_drive_and_external_urls_rejected(self):
        for value in ('https://drive.google.com/drive/my-drive',
                      'https://drive.google.com/drive/folders/synthetic_archive_123',
                      'https://example.invalid/file/d/synthetic_archive_123/view', 'invalid'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_drive_file(value)

    def test_generated_cell_contains_executable_helper_definitions(self):
        spec = notebook_spec('a3db7f754d548f760129f6dcfde95d16dbc6f077')
        cell = next(s['body'] for s in spec['sections'] if s['title']=='Mount Drive and inspect the archive')
        tree = ast.parse(cell)
        # Execute exactly the generated definitions, without mounting or authenticating.
        functions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)],type_ignores=[])
        namespace = {}
        exec(compile(functions,'generated-colab-helpers','exec'),namespace)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(FileNotFoundError,'No GAIC.zip'):
                namespace['resolve_archive'](root)
        self.assertIn('ARCHIVE_DRIVE_URL',cell)


if __name__ == '__main__':
    unittest.main()
