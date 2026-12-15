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

from bikkuri.ngram import NGramFrequencySurprisal
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time


class NGramFrquencySurprisalTests(unittest.TestCase):
    """NGramFrquencySurprisal tests."""

    def setUp(self) -> None:
        """Set up."""
        self.texts = [
            [
                "lorem",
                "ipsum",
                "dolor",
                "sit",
                "amet",
                "consectetur",
                "adipiscing",
                "elit",
                "sed",
                "do",
                "eiusmod",
                "tempor",
                "incididunt",
                "ut",
                "labore",
                "et",
                "dolore",
                "magna",
                "aliqua",
                "lectus",
                "vitae",
                "mi",
                "mauris",
                "facilisis",
                "luctus",
                "posuere",
                "elementum",
                "cursus",
                "fermentum",
                "non",
                "massa",
                "litora",
                "ultricies",
                "donec",
                "consectetur",
                "lectus",
                "sodales",
                "elementum",
                "facilisis",
                "fermentum",
                "senectus",
                "et",
                "mi",
                "lobortis",
                "iaculis",
                "fermentum",
                "ante",
                "consequat",
                "aptent",
                "quam",
                "ultricies",
                "sed",
                "libero",
            ],
            [
                "convallis",
                "fringilla",
                "dignissim",
                "massa",
                "arcu",
                "posuere",
                "in",
                "imperdiet",
                "eu",
                "at",
                "aenean",
                "sit",
                "sollicitudin",
                "arcu",
                "consectetur",
                "bibendum",
                "a",
                "class",
                "consequat",
                "nulla",
                "fusce",
                "donec",
                "fringilla",
                "lobortis",
                "vehicula",
                "tristique",
                "hac",
                "vestibulum",
                "aenean",
                "fusce",
                "hac",
                "eros",
                "pulvinar",
                "cubilia",
                "ultricies",
                "bibendum",
                "tempor",
                "at",
                "gravida",
                "malesuada",
            ],
            [
                "quam",
                "nullam",
                "eget",
                "est",
                "ac",
                "fusce",
                "elit",
                "eros",
                "tellus",
                "facilisis",
                "malesuada",
                "hendrerit",
                "lectus",
                "dictumst",
                "praesent",
                "sodales",
                "augue",
                "netus",
                "nullam",
                "eget",
                "justo",
                "duis",
                "nulla",
                "eros",
                "potenti",
                "at",
            ],
            [
                "sagittis",
                "non",
                "nullam",
                "maximus",
                "purus",
                "nisi",
                "ante",
                "sollicitudin",
                "etiam",
                "urna",
                "volutpat",
                "mauris",
                "semper",
                "sollicitudin",
                "felis",
                "aliquet",
                "nullam",
                "praesent",
                "vel",
                "curabitur",
                "habitasse",
                "condimentum",
                "metus",
                "eu",
                "pretium",
                "maximus",
                "tristique",
                "litora",
                "nisl",
                "quam",
                "purus",
                "facilisis",
                "laoreet",
                "dignissim",
            ],
            [
                "dui",
                "proin",
                "adipiscing",
                "consequat",
                "felis",
                "amet",
                "laoreet",
                "blandit",
                "laoreet",
                "porttitor",
                "litora",
                "in",
                "orci",
                "quis",
                "himenaeos",
                "nam",
                "adipiscing",
                "nisi",
                "metus",
                "pulvinar",
                "ante",
                "dignissim",
                "dolor",
                "dapibus",
                "a",
                "vivamus",
                "nisi",
            ],
            [
                "sit",
                "dapibus",
                "neque",
                "sapien",
                "cubilia",
                "porttitor",
                "egestas",
                "proin",
                "nunc",
                "purus",
                "nisi",
                "dapibus",
                "nunc",
                "venenatis",
                "cras",
                "mauris",
                "suscipit",
                "pellentesque",
                "netus",
                "porta",
                "vitae",
                "fermentum",
                "turpis",
                "arcu",
                "odio",
                "duis",
                "erat",
                "proin",
                "tellus",
                "lectus",
                "etiam",
                "vitae",
                "pulvinar",
                "magna",
                "turpis",
                "velit",
                "curabitur",
                "mauris",
                "suscipit",
                "turpis",
                "congue",
                "dui",
                "suscipit",
                "neque",
                "quam",
                "amet",
                "vestibulum",
                "quam",
                "class",
                "suspendisse",
                "torquent",
                "risus",
                "nisi",
                "laoreet",
                "tellus",
                "lectus",
                "interdum",
                "habitant",
                "molestie",
                "commodo",
                "tristique",
                "scelerisque",
            ],
            [
                "malesuada",
                "curabitur",
                "erat",
                "mauris",
                "tempor",
                "vel",
                "leo",
                "condimentum",
                "class",
                "pharetra",
                "platea",
                "justo",
                "rutrum",
                "egestas",
                "magna",
                "interdum",
                "per",
                "dolor",
                "aliquet",
                "vitae",
                "hac",
                "eleifend",
                "torquent",
                "maximus",
                "felis",
                "nullam",
                "ante",
                "elit",
                "etiam",
                "nisl",
                "mattis",
                "consectetur",
                "ipsum",
                "nisl",
                "semper",
                "accumsan",
            ],
            [
                "diam",
                "pulvinar",
                "conubia",
                "purus",
                "libero",
                "consequat",
                "turpis",
                "vulputate",
                "hac",
                "donec",
                "porttitor",
                "eleifend",
                "rhoncus",
                "volutpat",
                "leo",
                "sapien",
                "condimentum",
                "conubia",
                "rhoncus",
                "torquent",
                "commodo",
                "non",
            ],
            [
                "morbi",
                "etiam",
                "porta",
                "ornare",
                "posuere",
                "integer",
                "etiam",
                "purus",
                "pulvinar",
                "nullam",
                "justo",
                "amet",
                "arcu",
                "dictum",
                "vitae",
                "quisque",
                "etiam",
            ],
            [
                "feugiat",
                "massa",
                "maximus",
                "ultrices",
                "ipsum",
                "nec",
                "dui",
                "enim",
                "orci",
                "convallis",
                "est",
                "rhoncus",
                "nisi",
                "congue",
                "felis",
                "nisi",
                "euismod",
            ],
            [
                "lorem",
                "ipsum",
                "dolor",
                "sit",
                "amet",
                "consectetur",
                "adipiscing",
                "elit",
                "sed",
                "do",
                "eiusmod",
                "tempor",
                "incididunt",
                "ut",
                "labore",
                "et",
                "dolore",
                "magna",
                "aliqua",
            ],
            [
                "ante",
                "risus",
                "convallis",
                "ad",
                "euismod",
                "velit",
                "eleifend",
                "aenean",
                "fames",
                "curabitur",
                "semper",
                "lorem",
                "aptent",
                "tempus",
            ],
            [
                "accumsan",
                "maximus",
                "ultricies",
                "pretium",
                "condimentum",
                "molestie",
                "porta",
                "nec",
                "malesuada",
                "tempor",
            ],
            [
                "porttitor",
                "lacinia",
                "porttitor",
                "varius",
                "eleifend",
                "tempus",
                "curabitur",
            ],
            [
                "duis",
                "pulvinar",
                "taciti",
                "potenti",
                "vestibulum",
                "aptent",
                "hac",
                "purus",
                "maximus",
                "ut",
                "fringilla",
                "quisque",
                "donec",
                "tortor",
                "suspendisse",
            ],
        ]
        with open(
            "./resources/eng_news_2025_100K-sentences-tokenized.txt",
            "r",
            encoding="utf8",
        ) as f:
            self.eng_news_2025_100K = [line.strip().split(",") for line in f]

    def test_unigram_frequency_surprisal(self) -> None:
        """Test unigram surprisal."""
        model = NGramFrequencySurprisal(1)
        model.train(self.texts)
        self.assertEqual(
            [
                [
                    ("lorem", 7.05528243550119),
                    ("ipsum", 6.640244936222346),
                    ("dolor", 6.640244936222346),
                    ("sit", 6.640244936222346),
                    ("amet", 6.318316841334983),
                    ("consectetur", 6.318316841334983),
                    ("adipiscing", 6.640244936222346),
                ],
                [
                    ("feugiat", 8.640244936222345),
                    ("massa", 7.05528243550119),
                    ("maximus", 6.05528243550119),
                    ("ultrices", 8.640244936222345),
                    ("ipsum", 6.640244936222346),
                    ("nec", 7.640244936222346),
                ],
            ],
            model.surprisal(
                [
                    [
                        "lorem",
                        "ipsum",
                        "dolor",
                        "sit",
                        "amet",
                        "consectetur",
                        "adipiscing",
                    ],
                    [
                        "feugiat",
                        "massa",
                        "maximus",
                        "ultrices",
                        "ipsum",
                        "nec",
                    ],
                ]
            ),
        )
        self.assertEqual(
            [
                [
                    ("lorem", 7.05528243550119),
                    ("ipsum", 6.640244936222346),
                    ("dolor", 6.640244936222346),
                    ("sit", 6.640244936222346),
                    ("amet", 6.318316841334983),
                    ("foo", 8.643856189774725),
                    ("bar", 8.643856189774725),
                ]
            ],
            model.surprisal(
                [
                    [
                        "lorem",
                        "ipsum",
                        "dolor",
                        "sit",
                        "amet",
                        "foo",
                        "bar",
                    ]
                ]
            ),
        )

        with TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "unigram-frequency-surprisal.json"
            model.save(path)
            model2 = NGramFrequencySurprisal.load(path)
            self.assertEqual(model, model2)

            model3 = NGramFrequencySurprisal(1)
            start = time()
            model3.train(self.eng_news_2025_100K)
            print(f"unigram fit time for eng_news_2025_100K: {time() - start}")
            self.assertEqual(NGramFrequencySurprisal.from_str(str(model3)), model3)
            start = time()
            model3.surprisal(self.eng_news_2025_100K)
            print(f"unigram surprisal time for eng_news_2025_100K: {time() - start}")

    def test_bigram_frquency_surprisal(self) -> None:
        """Test bigram frequency surprisal."""
        model = NGramFrequencySurprisal(2)
        model.train(self.texts)
        self.assertEqual(
            [
                [
                    ("lorem", 2.9068905956085187),
                    ("ipsum", 0.5849625007211563),
                    ("dolor", 1.0),
                    ("sit", 1.0),
                    ("amet", 1.0),
                    ("consectetur", 1.3219280948873622),
                    ("adipiscing", 1.3219280948873622),
                ],
                [
                    ("feugiat", 3.9068905956085187),
                    ("massa", -0.0),
                    ("maximus", 1.5849625007211563),
                    ("ultrices", 2.584962500721156),
                    ("ipsum", -0.0),
                    ("nec", 2.0),
                ],
            ],
            model.surprisal(
                [
                    [
                        "lorem",
                        "ipsum",
                        "dolor",
                        "sit",
                        "amet",
                        "consectetur",
                        "adipiscing",
                    ],
                    [
                        "feugiat",
                        "massa",
                        "maximus",
                        "ultrices",
                        "ipsum",
                        "nec",
                    ],
                ]
            ),
        )
        self.assertEqual(
            [
                [
                    ("lorem", 2.9068905956085187),
                    ("ipsum", 0.5849625007211563),
                    ("dolor", 1.0),
                    ("sit", 1.0),
                    ("amet", 1.0),
                    ("foo", 2.584962500721156),
                    ("bar", 8.643856189774725),
                ]
            ],
            model.surprisal(
                [
                    [
                        "lorem",
                        "ipsum",
                        "dolor",
                        "sit",
                        "amet",
                        "foo",
                        "bar",
                    ]
                ]
            ),
        )

        with TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "bigram-frequency-surprisal.json"
            model.save(path)
            model2 = NGramFrequencySurprisal.load(path)
            self.assertEqual(model, model2)

            model3 = NGramFrequencySurprisal(2)
            start = time()
            model3.train(self.eng_news_2025_100K)
            print(f"bigram fit time for eng_news_2025_100K: {time() - start}")
            self.assertEqual(NGramFrequencySurprisal.from_str(str(model3)), model3)
            start = time()
            model3.surprisal(self.eng_news_2025_100K[:250])
            print(f"bigram surprisal time for eng_news_2025_100K: {time() - start}")

    def test_trigram_frquency_surprisal(self) -> None:
        """Test trigram frequency surprisal."""
        model = NGramFrequencySurprisal(3)
        model.train(self.texts)
        self.assertEqual(
            [
                [
                    ("lorem", 2.9068905956085187),
                    ("ipsum", -0.0),
                    ("dolor", 0.0),
                    ("sit", 0.0),
                    ("amet", 0.0),
                    ("consectetur", 0.0),
                    ("adipiscing", 0.0),
                ],
                [
                    ("feugiat", 3.9068905956085187),
                    ("massa", -0.0),
                    ("maximus", -0.0),
                    ("ultrices", -0.0),
                    ("ipsum", 0.0),
                    ("nec", 0.0),
                ],
            ],
            model.surprisal(
                [
                    [
                        "lorem",
                        "ipsum",
                        "dolor",
                        "sit",
                        "amet",
                        "consectetur",
                        "adipiscing",
                    ],
                    [
                        "feugiat",
                        "massa",
                        "maximus",
                        "ultrices",
                        "ipsum",
                        "nec",
                    ],
                ]
            ),
        )
        self.assertEqual(
            [
                [
                    ("lorem", 2.9068905956085187),
                    ("ipsum", -0.0),
                    ("dolor", -0.0),
                    ("sit", -0.0),
                    ("amet", -0.0),
                    ("foo", 1.5849625007211563),
                    ("bar", 8.643856189774725),
                ]
            ],
            model.surprisal(
                [
                    [
                        "lorem",
                        "ipsum",
                        "dolor",
                        "sit",
                        "amet",
                        "foo",
                        "bar",
                    ]
                ]
            ),
        )

        with TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "trigram-frequency-surprisal.json"
            model.save(path)
            model2 = NGramFrequencySurprisal.load(path)
            self.assertEqual(model, model2)

            model3 = NGramFrequencySurprisal(3)
            start = time()
            model3.train(self.eng_news_2025_100K)
            print(f"trigram fit time for eng_news_2025_100K: {time() - start}")
            self.assertEqual(NGramFrequencySurprisal.from_str(str(model3)), model3)
            start = time()
            model3.surprisal(self.eng_news_2025_100K[:250])
            print(f"trigram surprisal time for eng_news_2025_100K: {time() - start}")

    def test_ngramfrequencysurprisal_from_into_str(self) -> None:
        """Test from_str and __str__."""
        model = NGramFrequencySurprisal(1)
        self.assertEqual(NGramFrequencySurprisal.from_str(str(model)), model)
        model.train(self.texts)
        self.assertEqual(NGramFrequencySurprisal.from_str(str(model)), model)

        model = NGramFrequencySurprisal(2)
        self.assertEqual(NGramFrequencySurprisal.from_str(str(model)), model)
        model.train(self.texts)
        self.assertEqual(NGramFrequencySurprisal.from_str(str(model)), model)

        model = NGramFrequencySurprisal(3)
        self.assertEqual(NGramFrequencySurprisal.from_str(str(model)), model)
        model.train(self.texts)
        self.assertEqual(NGramFrequencySurprisal.from_str(str(model)), model)

        with self.assertRaisesRegex(ValueError, r"Unrecognised format."):
            NGramFrequencySurprisal.from_str("[]")

        with self.assertRaisesRegex(KeyError, r"__meta__"):
            NGramFrequencySurprisal.from_str("{}")

        with self.assertRaisesRegex(KeyError, r"n"):
            NGramFrequencySurprisal.from_str('{"__meta__":{"version":"0.0.0"}}')

        with self.assertRaisesRegex(KeyError, r"counts"):
            NGramFrequencySurprisal.from_str('{"__meta__":{"version":"0.0.0"},"n":1}')

        with self.assertRaisesRegex(KeyError, r"suffix_counts"):
            NGramFrequencySurprisal.from_str(
                '{"__meta__":{"version":"0.0.0"},"n":1,"counts":{}}'
            )

        with self.assertRaisesRegex(ValueError, r"Unrecognised format."):
            NGramFrequencySurprisal.from_str(
                '{"__meta__":{"version":"0.0.0"},"n":1,"counts":[],"suffix_counts":{}}'
            )

        self.assertEqual(
            str(
                NGramFrequencySurprisal.from_str(
                    '{"__meta__":{"version":"0.0.0"},"n":1,"counts":{},'
                    + '"suffix_counts":{}}'
                )
            ),
            '{"__meta__":{"version":"0.0.0"},"n":1,"counts":{},"suffix_counts":{}}',
        )

        with self.assertRaisesRegex(ValueError, r"Unrecognised format."):
            NGramFrequencySurprisal.from_str(
                '{"__meta__":{"version":"0.0.0"},"n":1,"counts":{"bar":1,"foo":2},'
                + '"suffix_counts":{"foo":{"bar":1}}}'
            )

        self.assertEqual(
            str(
                NGramFrequencySurprisal.from_str(
                    '{"__meta__":{"version":"0.0.0"},"n":2,"counts":{"bar":1,"foo":1},'
                    + '"suffix_counts":{"bar":{"foo":1},"foo":{}}}'
                )
            ),
            '{"__meta__":{"version":"0.0.0"},"n":2,"counts":{"bar":1,"foo":1},'
            + '"suffix_counts":{"bar":{"foo":1},"foo":{}}}',
        )

    def test_ngramfrequencysurprisal_load_save(self) -> None:
        """Test loading and saving."""
        with TemporaryDirectory() as tmp_dir:
            with open(Path(tmp_dir) / "ngramsurprisal.json", "w", encoding="utf8") as f:
                f.write("[]\n")

            with self.assertRaisesRegex(ValueError, r"Unrecognised format."):
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngramsurprisal.json")

            with open(Path(tmp_dir) / "ngramsurprisal.json", "w", encoding="utf8") as f:
                f.write("{}\n")

            with self.assertRaisesRegex(KeyError, r"__meta__"):
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngramsurprisal.json")

            with open(Path(tmp_dir) / "ngramsurprisal.json", "w", encoding="utf8") as f:
                f.write('{"__meta__":{"version":"0.0.0"}}\n')

            with self.assertRaisesRegex(KeyError, r"n"):
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngramsurprisal.json")

            with open(Path(tmp_dir) / "ngramsurprisal.json", "w", encoding="utf8") as f:
                f.write('{"__meta__":{"version":"0.0.0"},"n":2}\n')

            with self.assertRaisesRegex(KeyError, r"counts"):
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngramsurprisal.json")

            with open(Path(tmp_dir) / "ngramsurprisal.json", "w", encoding="utf8") as f:
                f.write('{"__meta__":{"version":"0.0.0"},"n":2,"counts":{}}\n')

            with self.assertRaisesRegex(KeyError, r"suffix_counts"):
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngramsurprisal.json")

            with open(Path(tmp_dir) / "ngramsurprisal.json", "w", encoding="utf8") as f:
                f.write(
                    '{"__meta__":{"version":"0.0.0"},"n":2,"counts":{},"suffix_counts"'
                    + ":{}}\n"
                )

            ngramsurprisal = NGramFrequencySurprisal.load(
                Path(tmp_dir) / "ngramsurprisal.json"
            )
            self.assertEqual(ngramsurprisal, NGramFrequencySurprisal(2))

            with open(Path(tmp_dir) / "ngramsurprisal.json", "w", encoding="utf8") as f:
                f.write(
                    '{"__meta__":{"version":"0.0.0"},"n":1,"counts":{"foo":1,"bar":2},'
                    + '"suffix_counts":{"bar":{"foo":2}}}\n'
                )

            with self.assertRaisesRegex(ValueError, r"Unrecognised format."):
                ngramsurprisal = NGramFrequencySurprisal.load(
                    Path(tmp_dir) / "ngramsurprisal.json"
                )

            model = NGramFrequencySurprisal(1)
            model.save(Path(tmp_dir) / "ngram.json")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json"), model
            )
            model.train(self.texts)
            model.save(Path(tmp_dir) / "ngram.json")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json"), model
            )

            model = NGramFrequencySurprisal(2)
            model.save(Path(tmp_dir) / "ngram.json")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json"), model
            )
            model.train(self.texts)
            model.save(Path(tmp_dir) / "ngram.json")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json"), model
            )

            model = NGramFrequencySurprisal(3)
            model.save(Path(tmp_dir) / "ngram.json")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json"), model
            )
            model.train(self.texts)
            model.save(Path(tmp_dir) / "ngram.json")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json"), model
            )

            with open(
                Path(tmp_dir) / "ngramsurprisal.json.gz", "w", encoding="utf8"
            ) as f:
                f.write("[]\n")

            with self.assertRaisesRegex(ValueError, r"Unrecognised format."):
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngramsurprisal.json.gz")

            with open(
                Path(tmp_dir) / "ngramsurprisal.json.gz", "w", encoding="utf8"
            ) as f:
                f.write("{}\n")

            with self.assertRaisesRegex(KeyError, r"__meta__"):
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngramsurprisal.json.gz")

            with open(
                Path(tmp_dir) / "ngramsurprisal.json.gz", "w", encoding="utf8"
            ) as f:
                f.write('{"__meta__":{"version":"0.0.0"}}\n')

            with self.assertRaisesRegex(KeyError, r"n"):
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngramsurprisal.json.gz")

            with open(
                Path(tmp_dir) / "ngramsurprisal.json.gz", "w", encoding="utf8"
            ) as f:
                f.write('{"__meta__":{"version":"0.0.0"},"n":2}\n')

            with self.assertRaisesRegex(KeyError, r"counts"):
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngramsurprisal.json.gz")

            with open(
                Path(tmp_dir) / "ngramsurprisal.json.gz", "w", encoding="utf8"
            ) as f:
                f.write('{"__meta__":{"version":"0.0.0"},"n":2,"counts":{}}\n')

            with self.assertRaisesRegex(KeyError, r"suffix_counts"):
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngramsurprisal.json.gz")

            with open(
                Path(tmp_dir) / "ngramsurprisal.json.gz", "w", encoding="utf8"
            ) as f:
                f.write(
                    '{"__meta__":{"version":"0.0.0"},"n":2,"counts":{},"suffix_counts"'
                    + ":{}}\n"
                )

            ngramsurprisal = NGramFrequencySurprisal.load(
                Path(tmp_dir) / "ngramsurprisal.json.gz"
            )
            self.assertEqual(ngramsurprisal, NGramFrequencySurprisal(2))

            with open(
                Path(tmp_dir) / "ngramsurprisal.json.gz", "w", encoding="utf8"
            ) as f:
                f.write(
                    '{"__meta__":{"version":"0.0.0"},"n":1,"counts":{"foo":1,"bar":2},'
                    + '"suffix_counts":{"bar":{"foo":2}}}\n'
                )

            with self.assertRaisesRegex(ValueError, r"Unrecognised format."):
                ngramsurprisal = NGramFrequencySurprisal.load(
                    Path(tmp_dir) / "ngramsurprisal.json.gz"
                )

            model = NGramFrequencySurprisal(1)
            model.save(Path(tmp_dir) / "ngram.json.gz")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json.gz"), model
            )
            model.train(self.texts)
            model.save(Path(tmp_dir) / "ngram.json.gz")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json.gz"), model
            )

            model = NGramFrequencySurprisal(2)
            model.save(Path(tmp_dir) / "ngram.json.gz")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json.gz"), model
            )
            model.train(self.texts)
            model.save(Path(tmp_dir) / "ngram.json.gz")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json.gz"), model
            )

            model = NGramFrequencySurprisal(3)
            model.save(Path(tmp_dir) / "ngram.json.gz")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json.gz"), model
            )
            model.train(self.texts)
            model.save(Path(tmp_dir) / "ngram.json.gz")
            self.assertEqual(
                NGramFrequencySurprisal.load(Path(tmp_dir) / "ngram.json.gz"), model
            )


if __name__ == "__main__":
    unittest.main()
