#!/usr/bin/env python3
# Copyright (C) 2026 J. Nathanael Philipp (jnphilipp) <jnathanael@philipp.land>
#
# Bikkuri, calculate the surprisal of words in texts.
#
# This file is part of bikkuri.
#
# bikkuri is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# bikkuri is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with bikkuri. If not, see <http://www.gnu.org/licenses/>
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for bikkuri."""

import unittest

from bikkuri.ngram import NGramFrequencyContextualEntropy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time


class ContextualEntropyTests(unittest.TestCase):
    """Contextual entropy tests."""

    def setUp(self) -> None:
        """Set up."""
        self.texts = [
            ["lorem", "ipsum", "doloret", "sit", "amet"],
            ["sit", "amet", "lorem"],
            ["lorem", "doloret", "amet"],
            ["ipsum", "sit", "amet"],
            ["doloret", "sit", "amet"],
            ["lorem", "ipsum", "doloret", "sit", "amet"],
            ["lorem", "ipsum", "sit", "amet", "sit", "amet"],
            ["amet", "doloret", "lorem", "amet"],
            ["ipsum", "sit", "amet", "doloret"],
            ["lorem", "doloret", "amet", "ipsum"],
        ]

        with open(
            "./resources/eng_news_2025_100K-sentences-tokenized.txt",
            "r",
            encoding="utf8",
        ) as f:
            self.eng_news_2025_100K = [line.strip().split(",") for line in f]

    def test_context_one(self) -> None:
        """Test contextual entropy with context of one."""
        model = NGramFrequencyContextualEntropy(1)
        model.train(self.texts)
        self.assertAlmostEqual(
            model.get_entropy_values()["lorem"], 1.8423709931771084, delta=1e-9
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["ipsum"], 1.4591479170272448, delta=1e-9
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["doloret"], 1.8423709931771084, delta=1e-9
        )
        self.assertEqual(model.get_entropy_values()["sit"], 0.0)
        self.assertAlmostEqual(
            model.get_entropy_values()["amet"], 1.780672129520887, delta=1e-9
        )

        entropy_texts = model.entropy(self.texts)
        self.assertAlmostEqual(entropy_texts[0][0][1], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[0][1][1], 1.4591479170272448, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[0][2][1], 1.8423709931771084, delta=1e-9)
        self.assertEqual(entropy_texts[0][3][1], 0.0)
        self.assertAlmostEqual(entropy_texts[0][4][1], 1.780672129520887, delta=1e-9)
        self.assertEqual(entropy_texts[1][0][1], 0.0)
        self.assertAlmostEqual(entropy_texts[1][1][1], 1.780672129520887, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[1][2][1], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[2][0][1], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[2][1][1], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[3][0][1], 1.4591479170272448, delta=1e-9)
        self.assertEqual(entropy_texts[3][1][1], 0.0)
        self.assertAlmostEqual(entropy_texts[3][2][1], 1.780672129520887, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[4][0][1], 1.8423709931771084, delta=1e-9)
        self.assertEqual(entropy_texts[4][1][1], 0.0)
        self.assertAlmostEqual(entropy_texts[4][2][1], 1.780672129520887, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[5][0][1], 1.8423709931771086, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[5][1][1], 1.4591479170272446, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[5][2][1], 1.8423709931771086, delta=1e-9)
        self.assertEqual(entropy_texts[5][3][1], 0.0)
        self.assertAlmostEqual(entropy_texts[5][4][1], 1.780672129520887, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[6][0][1], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[6][1][1], 1.4591479170272448, delta=1e-9)
        self.assertEqual(entropy_texts[6][2][1], 0.0)
        self.assertAlmostEqual(entropy_texts[6][3][1], 1.780672129520887, delta=1e-9)
        self.assertEqual(entropy_texts[6][4][1], 0.0)
        self.assertAlmostEqual(entropy_texts[6][5][1], 1.780672129520887, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[7][0][1], 1.780672129520887, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[7][1][1], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[7][2][1], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[7][3][1], 1.780672129520887, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[8][0][1], 1.4591479170272448, delta=1e-9)
        self.assertEqual(entropy_texts[8][1][1], 0.0)
        self.assertAlmostEqual(entropy_texts[8][2][1], 1.780672129520887, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[8][3][1], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[9][0][1], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[9][1][1], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[9][2][1], 1.780672129520887, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[9][3][1], 1.4591479170272448, delta=1e-9)

    def test_context_two(self) -> None:
        """Test contextual entropy with context of two."""
        model = NGramFrequencyContextualEntropy(2)
        model.train(self.texts)
        self.assertAlmostEqual(
            model.get_entropy_values()["_lorem"], 0.9709505944546686, delta=1e-9
        )
        self.assertEqual(model.get_entropy_values()["_ipsum"], 0.0)
        self.assertEqual(model.get_entropy_values()["_doloret"], 0.0)
        self.assertEqual(model.get_entropy_values()["_sit"], 0.0)
        self.assertEqual(model.get_entropy_values()["_amet"], 0.0)
        self.assertEqual(model.get_entropy_values()["amet_doloret"], 1.0)
        self.assertEqual(model.get_entropy_values()["amet_ipsum"], 0.0)
        self.assertEqual(model.get_entropy_values()["amet_lorem"], 0.0)
        self.assertEqual(model.get_entropy_values()["amet_sit"], 0.0)
        self.assertEqual(model.get_entropy_values()["doloret_amet"], 1.0)
        self.assertEqual(model.get_entropy_values()["doloret_sit"], 0.0)
        self.assertEqual(model.get_entropy_values()["lorem_amet"], 0.0)
        self.assertEqual(model.get_entropy_values()["lorem_doloret"], 0.0)
        self.assertAlmostEqual(
            model.get_entropy_values()["lorem_ipsum"], 0.9182958340544896, delta=1e-9
        )
        self.assertEqual(model.get_entropy_values()["ipsum_doloret"], 0.0)
        self.assertEqual(model.get_entropy_values()["ipsum_sit"], 0.0)
        self.assertAlmostEqual(
            model.get_entropy_values()["sit_amet"], 1.5487949406954, delta=1e-9
        )

        entropy_texts = model.entropy(self.texts)
        self.assertAlmostEqual(entropy_texts[0][0][1], 0.9709505944546686, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[0][1][1], 0.9182958340544896, delta=1e-9)
        self.assertEqual(entropy_texts[0][2][1], 0.0)
        self.assertEqual(entropy_texts[0][3][1], 0.0)
        self.assertAlmostEqual(entropy_texts[0][4][1], 1.5487949406953985, delta=1e-9)
        self.assertEqual(entropy_texts[1][0][1], 0.0)
        self.assertAlmostEqual(entropy_texts[1][1][1], 1.5487949406953985, delta=1e-9)
        self.assertEqual(entropy_texts[1][2][1], 0.0)
        self.assertAlmostEqual(entropy_texts[2][0][1], 0.9709505944546686, delta=1e-9)
        self.assertEqual(entropy_texts[2][1][1], 0.0)
        self.assertEqual(entropy_texts[3][0][1], 0.0)
        self.assertEqual(entropy_texts[3][1][1], 0.0)
        self.assertAlmostEqual(entropy_texts[3][2][1], 1.5487949406953985, delta=1e-9)
        self.assertEqual(entropy_texts[4][0][1], 0.0)
        self.assertEqual(entropy_texts[4][1][1], 0.0)
        self.assertAlmostEqual(entropy_texts[4][2][1], 1.5487949406953985, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[5][0][1], 0.9709505944546686, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[5][1][1], 0.9182958340544896, delta=1e-9)
        self.assertEqual(entropy_texts[5][2][1], 0.0)
        self.assertEqual(entropy_texts[5][3][1], 0.0)
        self.assertAlmostEqual(entropy_texts[5][4][1], 1.5487949406953985, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[6][0][1], 0.9709505944546686, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[6][1][1], 0.9182958340544896, delta=1e-9)
        self.assertEqual(entropy_texts[6][2][1], 0.0)
        self.assertAlmostEqual(entropy_texts[6][3][1], 1.5487949406953985, delta=1e-9)
        self.assertEqual(entropy_texts[6][4][1], 0.0)
        self.assertAlmostEqual(entropy_texts[6][5][1], 1.5487949406953985, delta=1e-9)
        self.assertEqual(entropy_texts[7][0][1], 0.0)
        self.assertEqual(entropy_texts[7][1][1], 1.0)
        self.assertEqual(entropy_texts[7][2][1], 0.0)
        self.assertEqual(entropy_texts[7][3][1], 0.0)
        self.assertEqual(entropy_texts[8][0][1], 0.0)
        self.assertEqual(entropy_texts[8][1][1], 0.0)
        self.assertAlmostEqual(entropy_texts[8][2][1], 1.5487949406953985, delta=1e-9)
        self.assertEqual(entropy_texts[8][3][1], 1.0)
        self.assertAlmostEqual(entropy_texts[9][0][1], 0.9709505944546686, delta=1e-9)
        self.assertEqual(entropy_texts[9][1][1], 0.0)
        self.assertEqual(entropy_texts[9][2][1], 1.0)
        self.assertEqual(entropy_texts[9][3][1], 0.0)

    def test_context_three(self) -> None:
        """Test contextual entropy with context of three."""
        model = NGramFrequencyContextualEntropy(3)
        model.train(self.texts)
        self.assertEqual(model.get_entropy_values()["__amet"], 0.0)
        self.assertEqual(model.get_entropy_values()["__ipsum"], 0.0)
        self.assertEqual(model.get_entropy_values()["__doloret"], 0.0)
        self.assertAlmostEqual(
            model.get_entropy_values()["__lorem"], 0.9709505944546686, delta=1e-09
        )
        self.assertEqual(model.get_entropy_values()["__sit"], 0.0)
        self.assertEqual(model.get_entropy_values()["_amet_doloret"], 0.0)
        self.assertEqual(model.get_entropy_values()["_doloret_sit"], 0.0)
        self.assertEqual(model.get_entropy_values()["_lorem_doloret"], 0.0)
        self.assertEqual(model.get_entropy_values()["_sit_amet"], 0.0)
        self.assertAlmostEqual(
            model.get_entropy_values()["_lorem_ipsum"], 0.9182958340544896, delta=1e-09
        )
        self.assertEqual(model.get_entropy_values()["_ipsum_sit"], 0.0)
        self.assertEqual(model.get_entropy_values()["amet_sit_amet"], 0.0)
        self.assertEqual(model.get_entropy_values()["amet_doloret_lorem"], 0.0)
        self.assertEqual(model.get_entropy_values()["doloret_amet_ipsum"], 0.0)
        self.assertEqual(model.get_entropy_values()["doloret_lorem_amet"], 0.0)
        self.assertEqual(model.get_entropy_values()["doloret_sit_amet"], 0.0)
        self.assertEqual(model.get_entropy_values()["ipsum_doloret_sit"], 0.0)
        self.assertAlmostEqual(
            model.get_entropy_values()["ipsum_sit_amet"], 1.584962500721156, delta=1e-09
        )
        self.assertEqual(model.get_entropy_values()["lorem_doloret_amet"], 1.0)
        self.assertEqual(model.get_entropy_values()["lorem_ipsum_doloret"], 0.0)
        self.assertEqual(model.get_entropy_values()["lorem_ipsum_sit"], 0.0)
        self.assertEqual(model.get_entropy_values()["sit_amet_doloret"], 0.0)
        self.assertEqual(model.get_entropy_values()["sit_amet_lorem"], 0.0)
        self.assertEqual(model.get_entropy_values()["sit_amet_sit"], 0.0)

        entropy_texts = model.entropy(self.texts)
        self.assertAlmostEqual(entropy_texts[0][0][1], 0.9709505944546686, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[0][1][1], 0.9182958340544896, delta=1e-9)
        self.assertEqual(entropy_texts[0][2][1], 0.0)
        self.assertEqual(entropy_texts[0][3][1], 0.0)
        self.assertEqual(entropy_texts[0][4][1], 0.0)
        self.assertEqual(entropy_texts[1][0][1], 0.0)
        self.assertEqual(entropy_texts[1][1][1], 0.0)
        self.assertEqual(entropy_texts[1][2][1], 0.0)
        self.assertAlmostEqual(entropy_texts[2][0][1], 0.9709505944546686, delta=1e-9)
        self.assertEqual(entropy_texts[2][1][1], 0.0)
        self.assertEqual(entropy_texts[3][0][1], 0.0)
        self.assertEqual(entropy_texts[3][1][1], 0.0)
        self.assertAlmostEqual(entropy_texts[3][2][1], 1.584962500721156, delta=1e-9)
        self.assertEqual(entropy_texts[4][0][1], 0.0)
        self.assertEqual(entropy_texts[4][1][1], 0.0)
        self.assertAlmostEqual(entropy_texts[4][2][1], 0.0)
        self.assertAlmostEqual(entropy_texts[5][0][1], 0.9709505944546686, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[5][1][1], 0.9182958340544896, delta=1e-9)
        self.assertEqual(entropy_texts[5][2][1], 0.0)
        self.assertEqual(entropy_texts[5][3][1], 0.0)
        self.assertEqual(entropy_texts[5][4][1], 0.0)
        self.assertAlmostEqual(entropy_texts[6][0][1], 0.9709505944546686, delta=1e-9)
        self.assertAlmostEqual(entropy_texts[6][1][1], 0.9182958340544896, delta=1e-9)
        self.assertEqual(entropy_texts[6][2][1], 0.0)
        self.assertAlmostEqual(entropy_texts[6][3][1], 1.584962500721156, delta=1e-9)
        self.assertEqual(entropy_texts[6][4][1], 0.0)
        self.assertEqual(entropy_texts[6][5][1], 0.0)
        self.assertEqual(entropy_texts[7][0][1], 0.0)
        self.assertEqual(entropy_texts[7][1][1], 0.0)
        self.assertEqual(entropy_texts[7][2][1], 0.0)
        self.assertEqual(entropy_texts[7][3][1], 0.0)
        self.assertEqual(entropy_texts[8][0][1], 0.0)
        self.assertEqual(entropy_texts[8][1][1], 0.0)
        self.assertAlmostEqual(entropy_texts[8][2][1], 1.584962500721156, delta=1e-9)
        self.assertEqual(entropy_texts[8][3][1], 0.0)
        self.assertAlmostEqual(entropy_texts[9][0][1], 0.9709505944546686, delta=1e-9)
        self.assertEqual(entropy_texts[9][1][1], 0.0)
        self.assertAlmostEqual(entropy_texts[9][2][1], 1.0, delta=1e-9)
        self.assertEqual(entropy_texts[9][3][1], 0.0)

    def test_wortschatz(self) -> None:
        """Test contextual entropy on eng_news_2025_100K corpus."""
        # context = 1
        model = NGramFrequencyContextualEntropy(1)
        start = time()
        model.train(self.eng_news_2025_100K)
        print(
            "contextual entropy (context=1) fit time for eng_news_2025_100K with: "
            + f"{time() - start}"
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["million"], 6.882494248556106, delta=1e-9
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["as"], 7.489671601289207, delta=1e-9
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["report"], 5.81250689264506, delta=1e-9
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["problem"], 4.956215857964339, delta=1e-9
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["we"], 6.4480505105172785, delta=1e-9
        )

        start = time()
        entropy_texts = model.entropy(self.eng_news_2025_100K)
        print(
            "contextual entropy (context=1) entropy runtime for eng_news_2025_100K "
            + f"with: {time() - start}"
        )
        self.assertAlmostEqual(entropy_texts[3][3][1], 6.882494248556106, delta=1e-9)
        self.assertAlmostEqual(
            entropy_texts[4384][12][1], 6.882494248556106, delta=1e-9
        )
        self.assertAlmostEqual(entropy_texts[16][10][1], 7.489671601289207, delta=1e-9)
        self.assertAlmostEqual(
            entropy_texts[50625][14][1], 7.489671601289207, delta=1e-9
        )
        self.assertAlmostEqual(entropy_texts[126][11][1], 5.81250689264506, delta=1e-9)
        self.assertAlmostEqual(
            entropy_texts[51707][19][1], 5.81250689264506, delta=1e-9
        )
        self.assertAlmostEqual(
            entropy_texts[49804][7][1], 4.956215857964339, delta=1e-9
        )
        self.assertAlmostEqual(
            entropy_texts[98878][6][1], 4.956215857964339, delta=1e-9
        )
        self.assertAlmostEqual(entropy_texts[12][17][1], 6.4480505105172785, delta=1e-9)
        self.assertAlmostEqual(
            entropy_texts[3145][29][1], 6.4480505105172785, delta=1e-9
        )

        # context = 2
        model = NGramFrequencyContextualEntropy(2)
        start = time()
        model.train(self.eng_news_2025_100K)
        print(
            "contextual entropy (context=2) fit time for eng_news_2025_100K: "
            + f"{time() - start}"
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["NUM_million"], 6.708069298333764, delta=1e-9
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["such_as"], 8.183560369784512, delta=1e-9
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["a_report"], 2.6349134152526053, delta=1e-9
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["major_problem"], 1.584962500721156, delta=1e-9
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["and_we"], 5.415150180751652, delta=1e-9
        )

        start = time()
        entropy_texts = model.entropy(self.eng_news_2025_100K)
        print(
            "contextual entropy (context=2) entropy runtime for "
            + f"eng_news_2025_100K with: {time() - start}"
        )
        self.assertAlmostEqual(entropy_texts[3][3][1], 6.708069298333764, delta=1e-9)
        self.assertAlmostEqual(
            entropy_texts[4384][12][1], 6.708069298333764, delta=1e-9
        )
        self.assertAlmostEqual(entropy_texts[16][10][1], 8.183560369784512, delta=1e-9)
        self.assertAlmostEqual(
            entropy_texts[50625][14][1], 8.183560369784512, delta=1e-9
        )
        self.assertAlmostEqual(
            entropy_texts[126][11][1], 2.6349134152526053, delta=1e-9
        )
        self.assertAlmostEqual(
            entropy_texts[51707][19][1], 2.6349134152526053, delta=1e-9
        )
        self.assertAlmostEqual(
            entropy_texts[49804][7][1], 1.584962500721156, delta=1e-9
        )
        self.assertAlmostEqual(
            entropy_texts[98878][6][1], 1.584962500721156, delta=1e-9
        )
        self.assertAlmostEqual(entropy_texts[12][17][1], 5.415150180751652, delta=1e-9)
        self.assertAlmostEqual(
            entropy_texts[3145][29][1], 5.415150180751652, delta=1e-9
        )

        # context = 3
        model = NGramFrequencyContextualEntropy(3)
        start = time()
        model.train(self.eng_news_2025_100K)
        print(
            "contextual entropy (context=3) fit time for eng_news_2025_100K: "
            + f"{time() - start}"
        )
        self.assertAlmostEqual(
            model.get_entropy_values()["the_NUM_million"], 4.681727678869737, delta=1e-9
        )
        self.assertEqual(model.get_entropy_values()["way_such_as"], 0.0)
        self.assertAlmostEqual(
            model.get_entropy_values()["in_a_report"], 0.26608434215313453, delta=1e-9
        )
        self.assertEqual(model.get_entropy_values()["a_major_problem"], 1.0)
        self.assertEqual(model.get_entropy_values()["next_and_we"], 0.0)

        start = time()
        entropy_texts = model.entropy(self.eng_news_2025_100K)
        print(
            "contextual entropy (context=3) entropy runtime for eng_news_2025_100K "
            + f"with: {time() - start}"
        )
        self.assertAlmostEqual(entropy_texts[3][3][1], 2.0, delta=1e-9)
        self.assertAlmostEqual(
            entropy_texts[4384][12][1], 4.681727678869736, delta=1e-9
        )
        self.assertEqual(entropy_texts[16][10][1], 0.0)
        self.assertEqual(entropy_texts[50625][14][1], 0.0)
        self.assertEqual(entropy_texts[126][11][1], 0.0)
        self.assertAlmostEqual(
            entropy_texts[51707][19][1], 0.26608434215313453, delta=1e-9
        )
        self.assertEqual(entropy_texts[49804][7][1], 1.0)
        self.assertEqual(entropy_texts[98878][6][1], 1.0)
        self.assertEqual(entropy_texts[12][17][1], 0.0)
        self.assertEqual(entropy_texts[3145][29][1], 0.0)

    def test_ngramfrequencysurprisal_from_into_str(self) -> None:
        """Test from_str and __str__."""
        model = NGramFrequencyContextualEntropy(1)
        self.assertEqual(NGramFrequencyContextualEntropy.from_str(str(model)), model)
        model.train(self.texts)
        self.assertEqual(NGramFrequencyContextualEntropy.from_str(str(model)), model)

        model = NGramFrequencyContextualEntropy(2)
        self.assertEqual(NGramFrequencyContextualEntropy.from_str(str(model)), model)
        model.train(self.texts)
        self.assertEqual(NGramFrequencyContextualEntropy.from_str(str(model)), model)

        with self.assertRaisesRegex(ValueError, r"Unrecognised format."):
            NGramFrequencyContextualEntropy.from_str("[]")

        with self.assertRaisesRegex(KeyError, r"__meta__"):
            NGramFrequencyContextualEntropy.from_str("{}")

        with self.assertRaisesRegex(KeyError, r"context"):
            NGramFrequencyContextualEntropy.from_str('{"__meta__":{"version":"0.0.0"}}')

        with self.assertRaisesRegex(KeyError, r"counts"):
            NGramFrequencyContextualEntropy.from_str(
                '{"__meta__":{"version":"0.0.0"},"context":1}'
            )

        with self.assertRaisesRegex(KeyError, r"suffix_counts"):
            NGramFrequencyContextualEntropy.from_str(
                '{"__meta__":{"version":"0.0.0"},"context":1,"counts":{}}'
            )

        with self.assertRaisesRegex(KeyError, r"entropy_values"):
            NGramFrequencyContextualEntropy.from_str(
                '{"__meta__":{"version":"0.0.0"},"context":1,"counts":{},'
                + '"suffix_counts":{}}'
            )

        self.assertEqual(
            str(
                NGramFrequencyContextualEntropy.from_str(
                    '{"__meta__":{"version":"0.0.0"},"context":1,"counts":{},'
                    + '"suffix_counts":{},"entropy_values":{}}'
                )
            ),
            '{"__meta__":{"version":"0.0.0"},"context":1,"counts":{},'
            + '"suffix_counts":{},"entropy_values":{}}',
        )

    def test_ngramfrequencysurprisal_load_save(self) -> None:
        """Test loading and saving."""
        with TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "contextual_entropy.json"
            model = NGramFrequencyContextualEntropy(1)
            model.save(path)
            self.assertEqual(NGramFrequencyContextualEntropy.load(path), model)
            model.train(self.texts)
            model.save(path)
            self.assertEqual(NGramFrequencyContextualEntropy.load(path), model)

            model = NGramFrequencyContextualEntropy(2)
            model.save(path)
            self.assertEqual(NGramFrequencyContextualEntropy.load(path), model)
            model.train(self.texts)
            model.save(path)
            self.assertEqual(NGramFrequencyContextualEntropy.load(path), model)

        with TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "contextual_entropy.json.gz"
            model = NGramFrequencyContextualEntropy(1)
            model.save(path)
            self.assertEqual(NGramFrequencyContextualEntropy.load(path), model)
            model.train(self.texts)
            model.save(path)
            self.assertEqual(NGramFrequencyContextualEntropy.load(path), model)

            model = NGramFrequencyContextualEntropy(2)
            model.save(path)
            self.assertEqual(NGramFrequencyContextualEntropy.load(path), model)
            model.train(self.texts)
            model.save(path)
            self.assertEqual(NGramFrequencyContextualEntropy.load(path), model)


if __name__ == "__main__":
    unittest.main()
