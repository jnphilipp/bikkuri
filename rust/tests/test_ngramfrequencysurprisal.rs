// Copyright (C) 2026 J. Nathanael Philipp (jnphilipp) <jnathanael@philipp.land>
//
// Bikkuri, calculate the surprisal of words in texts.
//
// This file is part of bikkuri.
//
// bikkuri is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// bikkuri is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with bikkuri. If not, see <http://www.gnu.org/licenses/>
//
// SPDX-License-Identifier: GPL-3.0-or-later

extern crate bikkuri;
extern crate tempdir;

use bikkuri::errors::Error;
use bikkuri::ngram::NGramFrequencySurprisal;
use bikkuri::traits::{Load, Save, Train};
use std::error;
use std::fs::File;
use std::io::prelude::*;
use std::io::{self, BufRead, BufReader};
use tempdir::TempDir;

fn get_texts() -> Vec<Vec<&'static str>> {
    vec![
        vec![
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
        vec![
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
        vec![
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
        vec![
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
        vec![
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
        vec![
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
        vec![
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
        vec![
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
        vec![
            "morbi", "etiam", "porta", "ornare", "posuere", "integer", "etiam", "purus",
            "pulvinar", "nullam", "justo", "amet", "arcu", "dictum", "vitae", "quisque", "etiam",
        ],
        vec![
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
        vec![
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
        vec![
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
        vec![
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
        vec![
            "porttitor",
            "lacinia",
            "porttitor",
            "varius",
            "eleifend",
            "tempus",
            "curabitur",
        ],
        vec![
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
}

fn read_sentences() -> io::Result<Vec<Vec<String>>> {
    let file = File::open("../resources/eng_news_2025_100K-sentences-tokenized.txt")?;
    let reader = BufReader::new(file);

    let mut texts = Vec::new();

    for line in reader.lines() {
        let line = line?;
        let text: Vec<String> = line
            .split(",")
            .map(|field| field.trim().to_string())
            .collect();

        texts.push(text);
    }

    Ok(texts)
}

#[test]
fn test_unigram_frequency_surprisal() -> Result<(), Box<dyn error::Error>> {
    let mut model = NGramFrequencySurprisal::new(1)?;
    assert!(
        model
            .surprisal(&[[
                "lorem",
                "ipsum",
                "dolor",
                "sit",
                "amet",
                "consectetur",
                "adipiscing",
            ]])
            .is_err()
    );
    let texts = get_texts();
    model.train(&texts)?;
    assert_eq!(
        vec![
            vec![
                ("lorem".to_string(), 7.05528243550119),
                ("ipsum".to_string(), 6.640244936222346),
                ("dolor".to_string(), 6.640244936222346),
                ("sit".to_string(), 6.640244936222346),
                ("amet".to_string(), 6.318316841334983),
                ("consectetur".to_string(), 6.318316841334983),
                ("adipiscing".to_string(), 6.640244936222346),
            ],
            vec![
                ("feugiat".to_string(), 8.640244936222345),
                ("massa".to_string(), 7.05528243550119),
                ("maximus".to_string(), 6.05528243550119),
                ("ultrices".to_string(), 8.640244936222345),
                ("ipsum".to_string(), 6.640244936222346),
                ("nec".to_string(), 7.640244936222346),
            ],
        ],
        model.surprisal(&vec![
            vec![
                "lorem",
                "ipsum",
                "dolor",
                "sit",
                "amet",
                "consectetur",
                "adipiscing",
            ],
            vec!["feugiat", "massa", "maximus", "ultrices", "ipsum", "nec",],
        ])?
    );
    assert_eq!(
        vec![vec![
            ("lorem".to_string(), 7.05528243550119),
            ("ipsum".to_string(), 6.640244936222346),
            ("dolor".to_string(), 6.640244936222346),
            ("sit".to_string(), 6.640244936222346),
            ("foo".to_string(), 8.643856189774725),
            ("bar".to_string(), 8.643856189774725),
        ]],
        model.surprisal(&[["lorem", "ipsum", "dolor", "sit", "foo", "bar"]])?
    );

    let dir = TempDir::new("ngram_test")?;
    let path = dir.path().join("unigram-frequency-surprisal.json");
    model.save(&path)?;

    let mut file = File::open(&path)?;
    let mut s = String::new();
    file.read_to_string(&mut s)?;

    let model2 = NGramFrequencySurprisal::load(&path)?;
    assert_eq!(model2, model);

    let mut model3 = NGramFrequencySurprisal::new(1)?;
    let texts = read_sentences()?;
    let start = std::time::Instant::now();
    model3.train(&texts)?;
    println!(
        "  unigram fit time for eng_news_2025_100K: {:?}",
        start.elapsed()
    );
    assert_eq!(
        model3.to_string().parse::<NGramFrequencySurprisal>()?,
        model3
    );
    let start = std::time::Instant::now();
    model3.surprisal(&texts)?;
    println!(
        "  unigram surprisal time for eng_news_2025_100K: {:?}",
        start.elapsed()
    );

    Ok(())
}

#[test]
fn test_bigram_surprisal() -> Result<(), Box<dyn error::Error>> {
    let mut model = NGramFrequencySurprisal::new(2)?;
    assert!(
        model
            .surprisal(&[[
                "lorem",
                "ipsum",
                "dolor",
                "sit",
                "amet",
                "consectetur",
                "adipiscing",
            ]])
            .is_err()
    );
    let texts = get_texts();
    model.train(&texts)?;
    assert_eq!(
        vec![
            vec![
                ("lorem".to_string(), 2.9068905956085187),
                ("ipsum".to_string(), 0.5849625007211563),
                ("dolor".to_string(), 1.0),
                ("sit".to_string(), 1.0),
                ("amet".to_string(), 1.0),
                ("consectetur".to_string(), 1.3219280948873622),
                ("adipiscing".to_string(), 1.3219280948873622),
            ],
            vec![
                ("feugiat".to_string(), 3.9068905956085187),
                ("massa".to_string(), 0.0),
                ("maximus".to_string(), 1.5849625007211563),
                ("ultrices".to_string(), 2.584962500721156),
                ("ipsum".to_string(), 0.0),
                ("nec".to_string(), 2.0),
            ],
        ],
        model.surprisal(&vec![
            vec![
                "lorem",
                "ipsum",
                "dolor",
                "sit",
                "amet",
                "consectetur",
                "adipiscing",
            ],
            vec!["feugiat", "massa", "maximus", "ultrices", "ipsum", "nec",],
        ])?
    );
    assert_eq!(
        vec![vec![
            ("lorem".to_string(), 2.9068905956085187),
            ("ipsum".to_string(), 0.5849625007211563),
            ("dolor".to_string(), 1.0),
            ("sit".to_string(), 1.0),
            ("amet".to_string(), 1.0),
            ("foo".to_string(), 2.584962500721156),
            ("bar".to_string(), 8.643856189774725),
        ]],
        model.surprisal(&[["lorem", "ipsum", "dolor", "sit", "amet", "foo", "bar"]])?
    );

    let dir = TempDir::new("ngram_test")?;
    let path = dir.path().join("bigram-frequency-surprisal.json");
    model.save(&path)?;

    let mut file = File::open(&path)?;
    let mut s = String::new();
    file.read_to_string(&mut s)?;

    let model2 = NGramFrequencySurprisal::load(&path)?;
    assert_eq!(model2, model);

    let mut model3 = NGramFrequencySurprisal::new(2)?;
    let texts = read_sentences()?;
    let start = std::time::Instant::now();
    model3.train(&texts)?;
    println!(
        "  bigram fit time for eng_news_2025_100K: {:?}",
        start.elapsed()
    );
    assert_eq!(
        model3.to_string().parse::<NGramFrequencySurprisal>()?,
        model3
    );
    let first_250: Vec<_> = texts.iter().take(250).cloned().collect();
    let start = std::time::Instant::now();
    model3.surprisal(&first_250)?;
    println!(
        "  bigram surprisal time for eng_news_2025_100K: {:?}",
        start.elapsed()
    );

    Ok(())
}

#[test]
fn test_trigram_frequency_surprisal() -> Result<(), Box<dyn error::Error>> {
    let mut model = NGramFrequencySurprisal::new(3)?;
    assert!(
        model
            .surprisal(&[[
                "lorem",
                "ipsum",
                "dolor",
                "sit",
                "amet",
                "consectetur",
                "adipiscing",
            ]])
            .is_err()
    );
    let texts = get_texts();
    model.train(&texts)?;
    assert_eq!(
        vec![
            vec![
                ("lorem".to_string(), 2.9068905956085187),
                ("ipsum".to_string(), 0.0),
                ("dolor".to_string(), 0.0),
                ("sit".to_string(), 0.0),
                ("amet".to_string(), 0.0),
                ("consectetur".to_string(), 0.0),
                ("adipiscing".to_string(), 0.0),
            ],
            vec![
                ("feugiat".to_string(), 3.9068905956085187),
                ("massa".to_string(), 0.0),
                ("maximus".to_string(), 0.0),
                ("ultrices".to_string(), 0.0),
                ("ipsum".to_string(), 0.0),
                ("nec".to_string(), 0.0),
            ],
        ],
        model.surprisal(&vec![
            vec![
                "lorem",
                "ipsum",
                "dolor",
                "sit",
                "amet",
                "consectetur",
                "adipiscing",
            ],
            vec!["feugiat", "massa", "maximus", "ultrices", "ipsum", "nec",],
        ])?
    );
    assert_eq!(
        vec![vec![
            ("lorem".to_string(), 2.9068905956085187),
            ("ipsum".to_string(), 0.0),
            ("dolor".to_string(), 0.0),
            ("sit".to_string(), 0.0),
            ("amet".to_string(), 0.0),
            ("foo".to_string(), 1.5849625007211563),
            ("bar".to_string(), 8.643856189774725),
        ]],
        model.surprisal(&[["lorem", "ipsum", "dolor", "sit", "amet", "foo", "bar"]])?
    );

    let dir = TempDir::new("ngram_test")?;
    let path = dir.path().join("trigram-frequency-surprisal.json");
    model.save(&path)?;

    let mut file = File::open(&path)?;
    let mut s = String::new();
    file.read_to_string(&mut s)?;

    let model2 = NGramFrequencySurprisal::load(&path)?;
    assert_eq!(model2, model);

    let mut model3 = NGramFrequencySurprisal::new(3)?;
    let texts = read_sentences()?;
    let start = std::time::Instant::now();
    model3.train(&texts)?;
    println!(
        "  trigram fit time for eng_news_2025_100K: {:?}",
        start.elapsed()
    );
    assert_eq!(
        model3.to_string().parse::<NGramFrequencySurprisal>()?,
        model3
    );
    let first_250: Vec<_> = texts.iter().take(250).cloned().collect();
    let start = std::time::Instant::now();
    model3.surprisal(&first_250)?;
    println!(
        "  trigram surprisal time for eng_news_2025_100K: {:?}",
        start.elapsed()
    );

    Ok(())
}

#[test]
fn test_from_into_str() -> Result<(), Box<dyn error::Error>> {
    let texts = get_texts();
    let mut model = NGramFrequencySurprisal::new(1)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);
    model.train(&texts)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);

    let mut model = NGramFrequencySurprisal::new(2)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);
    model.train(&texts)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);

    let mut model = NGramFrequencySurprisal::new(3)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);
    model.train(&texts)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);

    let p = "".parse::<NGramFrequencySurprisal>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::UnrecognisedFormat)));

    let p = "[]".parse::<NGramFrequencySurprisal>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::UnrecognisedFormat)));

    let p = "{}".parse::<NGramFrequencySurprisal>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::MissingKey(_))));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"}}".parse::<NGramFrequencySurprisal>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::MissingKey(_))));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"n\":2}".parse::<NGramFrequencySurprisal>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::MissingKey(_))));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"n\":2,\"counts\":[]}"
        .parse::<NGramFrequencySurprisal>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::MissingKey(_))));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"n\":2,\"counts\":{}}"
        .parse::<NGramFrequencySurprisal>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::MissingKey(_))));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"n\":2,\"counts\":[],\"suffix_counts\":[]}"
        .parse::<NGramFrequencySurprisal>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::UnrecognisedFormat)));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"n\":2,\"counts\":{},\"suffix_counts\":{}}"
        .parse::<NGramFrequencySurprisal>();
    assert!(p.is_ok());
    assert_eq!(p.unwrap(), NGramFrequencySurprisal::new(2)?);

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"n\":1,\"counts\":{\"foo\":1,\"bar\":2},\"suffix_counts\":{\"bar\":{\"foo\":2}}}"
        .parse::<NGramFrequencySurprisal>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::UnrecognisedFormat)));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"n\":2,\"counts\":{\"foo\":1,\"bar\":2},\"suffix_counts\":{\"bar\":{\"foo\":2}}}"
        .parse::<NGramFrequencySurprisal>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::UnrecognisedFormat)));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"n\":2,\"counts\":{\"foo\":1,\"bar\":2},\"suffix_counts\":{\"bar\":{\"foo\":2},\"foo\":{\"_\":1}}}".parse::<NGramFrequencySurprisal>();
    assert!(p.is_ok());

    Ok(())
}

#[test]
fn tpuest_save_and_load() -> Result<(), Box<dyn error::Error>> {
    let texts = get_texts();
    let tmp_dir = TempDir::new("ngram_test")?;
    let path = tmp_dir.path().join("ngram_surprisal.json");

    write!(File::create(&path)?, "[]")?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::UnrecognisedFormat)));

    write!(File::create(&path)?, "{{}}")?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::MissingKey(_))));

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}}}}"
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::MissingKey(_))));

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}},\"n\":2}}"
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::MissingKey(_))));

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}},\"n\":2,\"counts\":{{}}}}"
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::MissingKey(_))));

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}},\"n\":2,\"counts\":{{}},\"suffix_counts\":{{}}}}"
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_ok());
    assert_eq!(NGramFrequencySurprisal::new(2)?, r.unwrap());

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}},\"n\":1,\"counts\":{{\"foo\":1,\"bar\":2}},\"suffix_counts\":{{\"bar\":{{\"foo\":2}}}}}}",
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::UnrecognisedFormat)));

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}},\"n\":2,\"counts\":{{\"foo\":1,\"bar\":2}},\"suffix_counts\":{{\"bar\":{{\"foo\":2}},\"foo\":{{\"_\":1}}}}}}"
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_ok());

    let mut model = NGramFrequencySurprisal::new(1)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);
    model.train(&texts)?;
    model.save(&path)?;
    assert_eq!(NGramFrequencySurprisal::load(&path)?, model);

    let mut model = NGramFrequencySurprisal::new(2)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);
    model.train(&texts)?;
    model.save(&path)?;
    assert_eq!(NGramFrequencySurprisal::load(&path)?, model);

    let mut model = NGramFrequencySurprisal::new(3)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);
    model.train(&texts)?;
    model.save(&path)?;
    assert_eq!(NGramFrequencySurprisal::load(&path)?, model);

    let path = tmp_dir.path().join("ngram_surprisal.json.gz");
    write!(File::create(&path)?, "[]")?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::UnrecognisedFormat)));

    write!(File::create(&path)?, "{{}}")?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::MissingKey(_))));

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}}}}"
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::MissingKey(_))));

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}},\"n\":2}}"
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::MissingKey(_))));

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}},\"n\":2,\"counts\":{{}}}}"
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::MissingKey(_))));

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}},\"n\":2,\"counts\":{{}},\"suffix_counts\":{{}}}}"
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_ok());
    assert_eq!(NGramFrequencySurprisal::new(2)?, r.unwrap());

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}},\"n\":1,\"counts\":{{\"foo\":1,\"bar\":2}},\"suffix_counts\":{{\"bar\":{{\"foo\":2}}}}}}",
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::UnrecognisedFormat)));

    write!(
        File::create(&path)?,
        "{{\"__meta__\":{{\"version\":\"0.0.0\"}},\"n\":2,\"counts\":{{\"foo\":1,\"bar\":2}},\"suffix_counts\":{{\"bar\":{{\"foo\":2}},\"foo\":{{\"_\":1}}}}}}"
    )?;
    let r = NGramFrequencySurprisal::load(&path);
    assert!(r.is_ok());

    let mut model = NGramFrequencySurprisal::new(1)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);
    model.train(&texts)?;
    model.save(&path)?;
    assert_eq!(NGramFrequencySurprisal::load(&path)?, model);

    let mut model = NGramFrequencySurprisal::new(2)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);
    model.train(&texts)?;
    model.save(&path)?;
    assert_eq!(NGramFrequencySurprisal::load(&path)?, model);

    let mut model = NGramFrequencySurprisal::new(3)?;
    assert_eq!(model.to_string().parse::<NGramFrequencySurprisal>()?, model);
    model.train(&texts)?;
    model.save(&path)?;
    assert_eq!(NGramFrequencySurprisal::load(&path)?, model);

    Ok(())
}
