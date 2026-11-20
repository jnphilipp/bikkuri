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

from bikkuri import contextual_entropy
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

    def test_contextual_entropy(self) -> None:
        """Test contextual entropy."""
        # context = 1
        values = contextual_entropy(self.texts, 1)
        self.assertAlmostEqual(values["lorem"], 1.8423709931771084, delta=1e-9)
        self.assertAlmostEqual(values["ipsum"], 1.4591479170272448, delta=1e-9)
        self.assertAlmostEqual(values["doloret"], 1.8423709931771084, delta=1e-9)
        self.assertEqual(values["sit"], 0.0)
        self.assertAlmostEqual(values["amet"], 1.780672129520887, delta=1e-9)

        # context = 2
        values = contextual_entropy(self.texts, 2)
        self.assertAlmostEqual(values["lorem"], 2.235926350629032, delta=1e-9)
        self.assertAlmostEqual(values["ipsum"], 1.4591479170272446, delta=1e-9)
        self.assertAlmostEqual(values["doloret"], 2.1280852788913944, delta=1e-9)
        self.assertAlmostEqual(values["sit"], 1.5487949406953985, delta=1e-9)
        self.assertAlmostEqual(values["amet"], 1.9473387961875537, delta=1e-9)

        # context = 3
        values = contextual_entropy(self.texts, 3)
        self.assertAlmostEqual(values["lorem"], 2.5216406363433186, delta=1e-9)
        self.assertAlmostEqual(values["ipsum"], 2.2516291673878226, delta=1e-9)
        self.assertAlmostEqual(values["doloret"], 2.1280852788913944, delta=1e-9)
        self.assertAlmostEqual(values["sit"], 1.5487949406953985, delta=1e-9)
        self.assertAlmostEqual(values["amet"], 1.9473387961875537, delta=1e-9)

        # context = 1
        start = time()
        values = contextual_entropy(self.eng_news_2025_100K, 1)
        print(
            "contextual entropy runtime for eng_news_2025_100K with context=1: "
            + f"{time() - start}"
        )
        self.assertAlmostEqual(values["million"], 6.882494248556106, delta=1e-9)
        self.assertAlmostEqual(values["as"], 7.489671601289207, delta=1e-9)
        self.assertAlmostEqual(values["report"], 5.81250689264506, delta=1e-9)
        self.assertAlmostEqual(values["problem"], 4.956215857964339, delta=1e-9)
        self.assertAlmostEqual(values["we"], 6.4480505105172785, delta=1e-9)

        # context = 2
        start = time()
        values = contextual_entropy(self.eng_news_2025_100K, 2)
        print(
            "contextual entropy runtime for eng_news_2025_100K with context=2: "
            + f"{time() - start}"
        )
        self.assertAlmostEqual(values["million"], 8.756642614860082, delta=1e-9)
        self.assertAlmostEqual(values["as"], 12.031848623450957, delta=1e-9)
        self.assertAlmostEqual(values["report"], 7.682049196312378, delta=1e-9)
        self.assertAlmostEqual(values["problem"], 6.449930704285283, delta=1e-9)
        self.assertAlmostEqual(values["we"], 10.796571153014252, delta=1e-9)

        # context = 3
        start = time()
        values = contextual_entropy(self.eng_news_2025_100K, 3)
        print(
            "contextual entropy runtime for eng_news_2025_100K with context=3: "
            + f"{time() - start}"
        )
        self.assertAlmostEqual(values["million"], 9.02219225247866, delta=1e-9)
        self.assertAlmostEqual(values["as"], 13.05313236711925, delta=1e-9)
        self.assertAlmostEqual(values["report"], 8.65880756596732, delta=1e-9)
        self.assertAlmostEqual(values["problem"], 6.711890170778621, delta=1e-9)
        self.assertAlmostEqual(values["we"], 12.330019963035356, delta=1e-9)
