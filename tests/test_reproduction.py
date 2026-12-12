"""Lightweight checks on the archived thesis, with no training or pickle loads."""

import ast
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import re
import runpy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.clustering import compare_clusters_presence_dataset as presence
from scripts.clustering import compare_clusters_embedding_based_spectral as spectral
from scripts.embeddings import generate_unified_embeddings, remove_foods_from_embeddings, word_embeddings
from thesis import paths
from thesis.__main__ import catalog
from thesis.check import verify


class ArchiveTests(unittest.TestCase):
    def test_core_files(self):
        counts, failures = verify([])
        self.assertEqual(failures, [])
        self.assertEqual(counts["core"], 6)

    def test_source_and_notebook_syntax(self):
        pattern = re.compile(r"(?:[A-Za-z]:)?/(?:Users|home)/[^/]+/")
        for script in catalog().values():
            text = script.read_text(encoding="utf-8")
            self.assertNotRegex(text, pattern)
            compile(text, str(script), "exec")
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == "tick_params":
                        self.assertNotIn("ha", {kw.arg for kw in node.keywords})
                    if ast.unparse(node.func) in {"paths.read", "paths.write"}:
                        self.assertNotIsInstance(node.args[0], ast.Call)
        for file in (paths.ROOT / "notebooks").glob("*.ipynb"):
            notebook = json.loads(file.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    source = "".join(cell["source"])
                    self.assertNotRegex(source, pattern)
                    compile(source, str(file), "exec")

    def test_historical_name_mismatch(self):
        labels = paths.read("data/reference/clusters/flavordb_clusters/filtered_flavordb_clusters_683.txt")
        groups, foods = [], []
        with open(labels, encoding="utf-8") as file:
            for line in file:
                if line.startswith("Cluster"):
                    groups.append(line.strip())
                elif line.strip():
                    foods.extend(presence.split_foods(line.strip()))
        matrix = paths.read("data/processed/compounds_presence/foodname_compound_presence_0_1_filtered.csv")
        with open(matrix, encoding="utf-8", newline="") as file:
            rows = csv.reader(file, delimiter=";")
            self.assertEqual(len(next(rows)) - 1, 60428)
            names = [row[0] for row in rows]
        self.assertEqual((len(groups), len(foods), len(names)), (30, 683, 683))
        self.assertEqual(set(names) - set(foods), {"Cupuaçu", "Dragée"})
        self.assertEqual(set(foods) - set(names), {"Cupuacu", "Dragee"})
        self.assertEqual(len(set(foods) & set(names)), 681)

    def test_matching_with_unmatched_class(self):
        # The historical macro denominator excludes assignments to a dummy column.
        for module in (presence, spectral):
            got = module.clustering_precision_recall_hungarian([0, 0, 1, 2], [4, 4, 5, 5])
            np.testing.assert_allclose(got, [0.75, 1, 6/7, 0.75, 0.75, 0.75])

    def test_sum_and_mean_are_distinct(self):
        row = {"compound_embeddings_" + t: np.array([[i, 1], [i, 3]])
               for i, t in enumerate(("bitter", "sweet", "umami", "other"))}
        means = np.array([0, 2, 1, 2, 2, 2, 3, 2])
        np.testing.assert_array_equal(word_embeddings.concatenate_embeddings(row, 2), means)
        np.testing.assert_array_equal(generate_unified_embeddings.concatenate_embeddings(row, 2), 2 * means)


class RunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for context in (patch.object(paths, "RUNS", Path(tmp.name).resolve()),
                        patch.dict(os.environ, {"THESIS_INPUT_RUN": ""})):
            context.start()
            self.addCleanup(context.stop)

    def test_isolation(self):
        first = paths.start_run("test", name="first")
        file = Path(paths.write("data/processed/embeddings/file.pkl"))
        file.write_bytes(b"fixture")
        with self.assertRaises(FileExistsError):
            paths.start_run("test", name="first")
        with self.assertRaises(ValueError):
            paths.write("../archive.csv")
        with self.assertRaises(ValueError):
            paths.start_run("test", name="../escape")
        second = paths.start_run("test", previous="first")
        self.assertNotEqual(first, second)
        self.assertEqual(Path(paths.read("data/processed/embeddings/file.pkl")), file)
        # Missing members of a partial upstream grid must stay missing.
        self.assertFalse(Path(paths.read("data/processed/embeddings/final_unified_embeddings_50_2.pkl")).exists())
        self.assertTrue(Path(paths.read("data/raw/categories.json")).is_file())

    def test_input_families(self):
        paths.start_run("test")
        self.assertTrue(spectral.spectral_input(50, 7).endswith("/filtered_unified_embeddings_50_7.pkl"))
        self.assertTrue(remove_foods_from_embeddings.filter_path(50, 7, filtered=False).endswith("_sg0_neg15_ep10.pkl"))
        paths.start_run("test", variant="local-sum")
        self.assertTrue(spectral.spectral_input(50, 7).endswith("_50_7_sum_taste.pkl"))
        self.assertTrue(spectral.spectral_output().endswith("_UNIFIED_SUM.csv"))
        paths.start_run("test", variant="local-averaged")
        self.assertTrue(remove_foods_from_embeddings.filter_path(50, 7, filtered=True).endswith("_50_7_averaged_taste.pkl"))

    def test_replay_archival_tables(self):
        for name, output, archive in (
            ("categories_to_cluster_flavordb", "data/reference/clusters/flavordb_clusters",
             "data/reference/clusters/flavordb_clusters"),
            ("compare_cluster_files_flavordb_clusterspresence", "correspondence_files/root",
             "results/thesis/correspondence_files/root"),
        ):
            with self.subTest(program=name), contextlib.redirect_stdout(io.StringIO()):
                run = paths.start_run(name)
                runpy.run_path(str(catalog()[name]), run_name="__main__")
                files = list((run / output).iterdir())
                self.assertEqual(len(files), 2)
                for file in files:
                    self.assertEqual(file.read_bytes(), Path(paths.read(f"{archive}/{file.name}")).read_bytes())


if __name__ == "__main__":
    unittest.main()
