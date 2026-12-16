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

#[macro_use]
extern crate approx;
extern crate bikkuri;
extern crate tempdir;

use bikkuri::errors::Error;
use bikkuri::ngram::NGramFrequencyContextualEntropy;
use bikkuri::traits::{Load, Save, Train};
use std::error;
use std::fs::File;
use std::io::prelude::*;
use std::io::{self, BufRead, BufReader};
use tempdir::TempDir;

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

fn texts() -> Vec<Vec<String>> {
    vec![
        vec![
            "lorem".to_string(),
            "ipsum".to_string(),
            "doloret".to_string(),
            "sit".to_string(),
            "amet".to_string(),
        ],
        vec!["sit".to_string(), "amet".to_string(), "lorem".to_string()],
        vec![
            "lorem".to_string(),
            "doloret".to_string(),
            "amet".to_string(),
        ],
        vec!["ipsum".to_string(), "sit".to_string(), "amet".to_string()],
        vec!["doloret".to_string(), "sit".to_string(), "amet".to_string()],
        vec![
            "lorem".to_string(),
            "ipsum".to_string(),
            "doloret".to_string(),
            "sit".to_string(),
            "amet".to_string(),
        ],
        vec![
            "lorem".to_string(),
            "ipsum".to_string(),
            "sit".to_string(),
            "amet".to_string(),
            "sit".to_string(),
            "amet".to_string(),
        ],
        vec![
            "amet".to_string(),
            "doloret".to_string(),
            "lorem".to_string(),
            "amet".to_string(),
        ],
        vec![
            "ipsum".to_string(),
            "sit".to_string(),
            "amet".to_string(),
            "doloret".to_string(),
        ],
        vec![
            "lorem".to_string(),
            "doloret".to_string(),
            "amet".to_string(),
            "ipsum".to_string(),
        ],
    ]
}

#[test]
fn test_context_one() -> Result<(), Box<dyn error::Error>> {
    let mut model = NGramFrequencyContextualEntropy::new(1)?;
    let texts = texts();
    model.train(&texts)?;
    assert_relative_eq!(
        *model.get_entropy_values().get("lorem").unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("ipsum").unwrap(),
        1.4591479170272448,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("doloret").unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_eq!(*model.get_entropy_values().get("sit").unwrap(), 0.);
    assert_relative_eq!(
        *model.get_entropy_values().get("amet").unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    let entropy_texts = model.entropy(&texts)?;
    assert_relative_eq!(
        entropy_texts[0][0].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[0][1].1.unwrap(),
        1.4591479170272448,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[0][2].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[0][3].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[0][4].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[1][0].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[1][1].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[1][2].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[2][0].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[2][1].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[3][0].1.unwrap(),
        1.4591479170272448,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[3][1].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[3][2].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[4][0].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[4][1].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[4][2].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[5][0].1.unwrap(),
        1.8423709931771086,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[5][1].1.unwrap(),
        1.4591479170272446,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[5][2].1.unwrap(),
        1.8423709931771086,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[5][3].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[5][4].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[6][0].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[6][1].1.unwrap(),
        1.4591479170272448,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[6][2].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[6][3].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[6][4].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[6][5].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[7][0].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[7][1].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[7][2].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[7][3].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[8][0].1.unwrap(),
        1.4591479170272448,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[8][1].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[8][2].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[8][3].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[9][0].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[9][1].1.unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[9][2].1.unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[9][3].1.unwrap(),
        1.4591479170272448,
        epsilon = 1e-9
    );

    Ok(())
}

#[test]
fn test_context_two() -> Result<(), Box<dyn error::Error>> {
    let mut model = NGramFrequencyContextualEntropy::new(2)?;
    let texts = texts();
    model.train(&texts)?;
    assert_relative_eq!(
        *model.get_entropy_values().get("_lorem").unwrap(),
        0.970950594454669,
        epsilon = 1e-9
    );
    assert_eq!(*model.get_entropy_values().get("_ipsum").unwrap(), 0.);
    assert_eq!(*model.get_entropy_values().get("_doloret").unwrap(), 0.);
    assert_eq!(*model.get_entropy_values().get("_sit").unwrap(), 0.);
    assert_eq!(*model.get_entropy_values().get("_amet").unwrap(), 0.);
    assert_relative_eq!(
        *model.get_entropy_values().get("lorem_ipsum").unwrap(),
        0.91829583405449,
        epsilon = 1e-9
    );
    assert_eq!(
        *model.get_entropy_values().get("lorem_doloret").unwrap(),
        0.
    );
    assert_eq!(*model.get_entropy_values().get("lorem_amet").unwrap(), 0.);
    assert_eq!(
        *model.get_entropy_values().get("ipsum_doloret").unwrap(),
        0.
    );
    assert_eq!(*model.get_entropy_values().get("ipsum_sit").unwrap(), 0.);
    assert_eq!(
        *model.get_entropy_values().get("doloret_lorem").unwrap(),
        0.
    );
    assert_eq!(*model.get_entropy_values().get("doloret_sit").unwrap(), 0.);
    assert_eq!(*model.get_entropy_values().get("doloret_amet").unwrap(), 1.);
    assert_relative_eq!(
        *model.get_entropy_values().get("sit_amet").unwrap(),
        1.5487949406954,
        epsilon = 1e-9
    );
    assert_eq!(*model.get_entropy_values().get("amet_lorem").unwrap(), 0.);
    assert_eq!(*model.get_entropy_values().get("amet_ipsum").unwrap(), 0.);
    assert_eq!(*model.get_entropy_values().get("amet_doloret").unwrap(), 1.);
    assert_eq!(*model.get_entropy_values().get("amet_sit").unwrap(), 0.);

    let entropy_texts = model.entropy(&texts)?;
    assert_relative_eq!(
        entropy_texts[0][0].1.unwrap(),
        0.9709505944546686,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[0][1].1.unwrap(),
        0.9182958340544896,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[0][2].1.unwrap(), 0.);
    assert_eq!(entropy_texts[0][3].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[0][4].1.unwrap(),
        1.5487949406953985,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[1][0].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[1][1].1.unwrap(),
        1.5487949406953985,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[1][2].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[2][0].1.unwrap(),
        0.9709505944546686,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[2][1].1.unwrap(), 0.);
    assert_eq!(entropy_texts[3][0].1.unwrap(), 0.);
    assert_eq!(entropy_texts[3][1].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[3][2].1.unwrap(),
        1.5487949406953985,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[4][0].1.unwrap(), 0.);
    assert_eq!(entropy_texts[4][1].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[4][2].1.unwrap(),
        1.5487949406953985,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[5][0].1.unwrap(),
        0.9709505944546686,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[5][1].1.unwrap(),
        0.9182958340544896,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[5][2].1.unwrap(), 0.);
    assert_eq!(entropy_texts[5][3].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[5][4].1.unwrap(),
        1.5487949406953985,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[6][0].1.unwrap(),
        0.9709505944546686,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[6][1].1.unwrap(),
        0.9182958340544896,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[6][2].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[6][3].1.unwrap(),
        1.5487949406953985,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[6][4].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[6][5].1.unwrap(),
        1.5487949406953985,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[7][0].1.unwrap(), 0.);
    assert_eq!(entropy_texts[7][1].1.unwrap(), 1.);
    assert_eq!(entropy_texts[7][2].1.unwrap(), 0.);
    assert_eq!(entropy_texts[7][3].1.unwrap(), 0.);
    assert_eq!(entropy_texts[8][0].1.unwrap(), 0.);
    assert_eq!(entropy_texts[8][1].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[8][2].1.unwrap(),
        1.5487949406953985,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[8][3].1.unwrap(), 1.);
    assert_relative_eq!(
        entropy_texts[9][0].1.unwrap(),
        0.9709505944546686,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[9][1].1.unwrap(), 0.);
    assert_eq!(entropy_texts[9][2].1.unwrap(), 1.);
    assert_eq!(entropy_texts[9][3].1.unwrap(), 0.);

    Ok(())
}

#[test]
fn test_context_three() -> Result<(), Box<dyn error::Error>> {
    let mut model = NGramFrequencyContextualEntropy::new(3)?;
    let texts = texts();
    model.train(&texts)?;
    assert_eq!(*model.get_entropy_values().get("__amet").unwrap(), 0.);
    assert_eq!(*model.get_entropy_values().get("__ipsum").unwrap(), 0.);
    assert_eq!(*model.get_entropy_values().get("__doloret").unwrap(), 0.);
    assert_relative_eq!(
        *model.get_entropy_values().get("__lorem").unwrap(),
        0.9709505944546686,
        epsilon = 1e-09
    );
    assert_eq!(*model.get_entropy_values().get("__sit").unwrap(), 0.);
    assert_eq!(
        *model.get_entropy_values().get("_amet_doloret").unwrap(),
        0.
    );
    assert_eq!(*model.get_entropy_values().get("_doloret_sit").unwrap(), 0.);
    assert_eq!(
        *model.get_entropy_values().get("_lorem_doloret").unwrap(),
        0.
    );
    assert_eq!(*model.get_entropy_values().get("_sit_amet").unwrap(), 0.);
    assert_relative_eq!(
        *model.get_entropy_values().get("_lorem_ipsum").unwrap(),
        0.9182958340544896,
        epsilon = 1e-09
    );
    assert_eq!(*model.get_entropy_values().get("_ipsum_sit").unwrap(), 0.);
    assert_eq!(
        *model.get_entropy_values().get("amet_sit_amet").unwrap(),
        0.
    );
    assert_eq!(
        *model
            .get_entropy_values()
            .get("amet_doloret_lorem")
            .unwrap(),
        0.
    );
    assert_eq!(
        *model
            .get_entropy_values()
            .get("doloret_amet_ipsum")
            .unwrap(),
        0.
    );
    assert_eq!(
        *model
            .get_entropy_values()
            .get("doloret_lorem_amet")
            .unwrap(),
        0.
    );
    assert_eq!(
        *model.get_entropy_values().get("doloret_sit_amet").unwrap(),
        0.
    );
    assert_eq!(
        *model.get_entropy_values().get("ipsum_doloret_sit").unwrap(),
        0.
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("ipsum_sit_amet").unwrap(),
        1.584962500721156,
        epsilon = 1e-09
    );
    assert_eq!(
        *model
            .get_entropy_values()
            .get("lorem_doloret_amet")
            .unwrap(),
        1.
    );
    assert_eq!(
        *model
            .get_entropy_values()
            .get("lorem_ipsum_doloret")
            .unwrap(),
        0.
    );
    assert_eq!(
        *model.get_entropy_values().get("lorem_ipsum_sit").unwrap(),
        0.
    );
    assert_eq!(
        *model.get_entropy_values().get("sit_amet_doloret").unwrap(),
        0.
    );
    assert_eq!(
        *model.get_entropy_values().get("sit_amet_lorem").unwrap(),
        0.
    );
    assert_eq!(*model.get_entropy_values().get("sit_amet_sit").unwrap(), 0.);

    let entropy_texts = model.entropy(&texts)?;
    assert_relative_eq!(
        entropy_texts[0][0].1.unwrap(),
        0.9709505944546686,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[0][1].1.unwrap(),
        0.9182958340544896,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[0][2].1.unwrap(), 0.);
    assert_eq!(entropy_texts[0][3].1.unwrap(), 0.);
    assert_eq!(entropy_texts[0][4].1.unwrap(), 0.);
    assert_eq!(entropy_texts[1][0].1.unwrap(), 0.);
    assert_eq!(entropy_texts[1][1].1.unwrap(), 0.);
    assert_eq!(entropy_texts[1][2].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[2][0].1.unwrap(),
        0.9709505944546686,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[2][1].1.unwrap(), 0.);
    assert_eq!(entropy_texts[3][0].1.unwrap(), 0.);
    assert_eq!(entropy_texts[3][1].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[3][2].1.unwrap(),
        1.584962500721156,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[4][0].1.unwrap(), 0.);
    assert_eq!(entropy_texts[4][1].1.unwrap(), 0.);
    assert_relative_eq!(entropy_texts[4][2].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[5][0].1.unwrap(),
        0.9709505944546686,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[5][1].1.unwrap(),
        0.9182958340544896,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[5][2].1.unwrap(), 0.);
    assert_eq!(entropy_texts[5][3].1.unwrap(), 0.);
    assert_eq!(entropy_texts[5][4].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[6][0].1.unwrap(),
        0.9709505944546686,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[6][1].1.unwrap(),
        0.9182958340544896,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[6][2].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[6][3].1.unwrap(),
        1.584962500721156,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[6][4].1.unwrap(), 0.);
    assert_eq!(entropy_texts[6][5].1.unwrap(), 0.);
    assert_eq!(entropy_texts[7][0].1.unwrap(), 0.);
    assert_eq!(entropy_texts[7][1].1.unwrap(), 0.);
    assert_eq!(entropy_texts[7][2].1.unwrap(), 0.);
    assert_eq!(entropy_texts[7][3].1.unwrap(), 0.);
    assert_eq!(entropy_texts[8][0].1.unwrap(), 0.);
    assert_eq!(entropy_texts[8][1].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[8][2].1.unwrap(),
        1.584962500721156,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[8][3].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[9][0].1.unwrap(),
        0.9709505944546686,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[9][1].1.unwrap(), 0.);
    assert_relative_eq!(entropy_texts[9][2].1.unwrap(), 1., epsilon = 1e-9);
    assert_eq!(entropy_texts[9][3].1.unwrap(), 0.);

    Ok(())
}

#[test]
fn test_wortschatz() -> Result<(), Box<dyn error::Error>> {
    let texts = read_sentences()?;
    // context = 1
    let mut model = NGramFrequencyContextualEntropy::new(1)?;
    let start = std::time::Instant::now();
    model.train(&texts)?;
    println!(
        "  contextual entropy (context=1) fit runtime for eng_news_2025_100K: {:?}",
        start.elapsed()
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("million").unwrap(),
        6.882494248556106,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("as").unwrap(),
        7.489671601289207,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("report").unwrap(),
        5.81250689264506,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("problem").unwrap(),
        4.956215857964339,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("we").unwrap(),
        6.4480505105172785,
        epsilon = 1e-9
    );

    let start = std::time::Instant::now();
    let entropy_texts = model.entropy(&texts)?;
    println!(
        "  contextual entropy (context=1) entropy runtime for eng_news_2025_100K: {:?}",
        start.elapsed()
    );
    assert_relative_eq!(
        entropy_texts[3][3].1.unwrap(),
        6.882494248556106,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[4384][12].1.unwrap(),
        6.882494248556106,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[16][10].1.unwrap(),
        7.489671601289207,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[50625][14].1.unwrap(),
        7.489671601289207,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[126][11].1.unwrap(),
        5.81250689264506,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[51707][19].1.unwrap(),
        5.81250689264506,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[49804][7].1.unwrap(),
        4.956215857964339,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[98878][6].1.unwrap(),
        4.956215857964339,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[12][17].1.unwrap(),
        6.4480505105172785,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[3145][29].1.unwrap(),
        6.4480505105172785,
        epsilon = 1e-9
    );

    // context = 2
    let mut model = NGramFrequencyContextualEntropy::new(2)?;
    let start = std::time::Instant::now();
    model.train(&texts)?;
    println!(
        "  contextual entropy (context=2) fit runtime for eng_news_2025_100K: {:?}",
        start.elapsed()
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("NUM_million").unwrap(),
        6.70806929833376,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("such_as").unwrap(),
        8.183560369784512,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("a_report").unwrap(),
        2.6349134152526053,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("major_problem").unwrap(),
        1.584962500721156,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("and_we").unwrap(),
        5.415150180751652,
        epsilon = 1e-9
    );

    let start = std::time::Instant::now();
    let entropy_texts = model.entropy(&texts)?;
    println!(
        "  contextual entropy (context=2) entropy runtime for eng_news_2025_100K: {:?}",
        start.elapsed()
    );
    assert_relative_eq!(
        entropy_texts[3][3].1.unwrap(),
        6.70806929833376,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[4384][12].1.unwrap(),
        6.70806929833376,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[16][10].1.unwrap(),
        8.183560369784512,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[50625][14].1.unwrap(),
        8.183560369784512,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[126][11].1.unwrap(),
        2.6349134152526053,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[51707][19].1.unwrap(),
        2.6349134152526053,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[49804][7].1.unwrap(),
        1.584962500721156,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[98878][6].1.unwrap(),
        1.584962500721156,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[12][17].1.unwrap(),
        5.415150180751652,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        entropy_texts[3145][29].1.unwrap(),
        5.415150180751652,
        epsilon = 1e-9
    );

    // context = 3
    let mut model = NGramFrequencyContextualEntropy::new(3)?;
    let start = std::time::Instant::now();
    model.train(&texts)?;
    println!(
        "  contextual entropy (context=3) fit time for eng_news_2025_100K: {:?}",
        start.elapsed()
    );
    assert_relative_eq!(
        *model.get_entropy_values().get("the_NUM_million").unwrap(),
        4.681727678869737,
        epsilon = 1e-9
    );
    assert_eq!(*model.get_entropy_values().get("ways_such_as").unwrap(), 0.);
    assert_relative_eq!(
        *model.get_entropy_values().get("in_a_report").unwrap(),
        0.26608434215313453,
        epsilon = 1e-9
    );
    assert_eq!(
        *model.get_entropy_values().get("a_major_problem").unwrap(),
        1.
    );
    assert_eq!(*model.get_entropy_values().get("next_and_we").unwrap(), 0.);

    let start = std::time::Instant::now();
    let entropy_texts = model.entropy(&texts)?;
    println!(
        "  contextual entropy (context=3) entropy runtime for eng_news_2025_100K: {:?}",
        start.elapsed()
    );
    assert_relative_eq!(entropy_texts[3][3].1.unwrap(), 2.0, epsilon = 1e-9);
    assert_relative_eq!(
        entropy_texts[4384][12].1.unwrap(),
        4.681727678869736,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[16][10].1.unwrap(), 0.);
    assert_eq!(entropy_texts[50625][14].1.unwrap(), 0.);
    assert_eq!(entropy_texts[126][11].1.unwrap(), 0.);
    assert_relative_eq!(
        entropy_texts[51707][19].1.unwrap(),
        0.26608434215313453,
        epsilon = 1e-9
    );
    assert_eq!(entropy_texts[49804][7].1.unwrap(), 1.);
    assert_eq!(entropy_texts[98878][6].1.unwrap(), 1.);
    assert_eq!(entropy_texts[12][17].1.unwrap(), 0.);
    assert_eq!(entropy_texts[3145][29].1.unwrap(), 0.);

    Ok(())
}

#[test]
fn test_from_into_str() -> Result<(), Box<dyn error::Error>> {
    let texts = texts();
    let mut model = NGramFrequencyContextualEntropy::new(1)?;
    assert_eq!(
        model
            .to_string()
            .parse::<NGramFrequencyContextualEntropy>()?,
        model
    );
    model.train(&texts)?;
    assert_eq!(
        model
            .to_string()
            .parse::<NGramFrequencyContextualEntropy>()?,
        model
    );

    let mut model = NGramFrequencyContextualEntropy::new(2)?;
    assert_eq!(
        model
            .to_string()
            .parse::<NGramFrequencyContextualEntropy>()?,
        model
    );
    model.train(&texts)?;
    assert_eq!(
        model
            .to_string()
            .parse::<NGramFrequencyContextualEntropy>()?,
        model
    );

    let p = "".parse::<NGramFrequencyContextualEntropy>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::UnrecognisedFormat)));

    let p = "[]".parse::<NGramFrequencyContextualEntropy>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::UnrecognisedFormat)));

    let p = "{}".parse::<NGramFrequencyContextualEntropy>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::MissingKey(_))));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"}}".parse::<NGramFrequencyContextualEntropy>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::MissingKey(_))));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"context\":2}"
        .parse::<NGramFrequencyContextualEntropy>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::MissingKey(_))));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"context\":2,\"counts\":{}}"
        .parse::<NGramFrequencyContextualEntropy>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::MissingKey(_))));

    let p =
        "{\"__meta__\":{\"version\":\"0.0.0\"},\"context\":2,\"counts\":{},\"suffix_counts\":{}}"
            .parse::<NGramFrequencyContextualEntropy>();
    assert!(p.is_err());
    assert!(matches!(p, Err(Error::MissingKey(_))));

    let p = "{\"__meta__\":{\"version\":\"0.0.0\"},\"context\":2,\"counts\":{},\"suffix_counts\":{},\"entropy_values\":{}}".parse::<NGramFrequencyContextualEntropy>();
    assert!(p.is_ok());

    Ok(())
}

#[test]
fn test_save_and_load() -> Result<(), Box<dyn error::Error>> {
    let texts = texts();
    let tmp_dir = TempDir::new("ngram_test")?;
    let path = tmp_dir.path().join("context_entropy.json");

    write!(File::create(&path)?, "[]")?;
    let r = NGramFrequencyContextualEntropy::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::UnrecognisedFormat)));

    write!(File::create(&path)?, "{{}}")?;
    let r = NGramFrequencyContextualEntropy::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::MissingKey(_))));

    let mut model = NGramFrequencyContextualEntropy::new(2)?;
    model.train(&texts)?;
    model.save(&path)?;
    assert_eq!(NGramFrequencyContextualEntropy::load(&path)?, model);

    let path = tmp_dir.path().join("context_entropy.json.gz");

    write!(File::create(&path)?, "[]")?;
    let r = NGramFrequencyContextualEntropy::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::UnrecognisedFormat)));

    write!(File::create(&path)?, "{{}}")?;
    let r = NGramFrequencyContextualEntropy::load(&path);
    assert!(r.is_err());
    assert!(matches!(r, Err(Error::MissingKey(_))));

    let mut model = NGramFrequencyContextualEntropy::new(2)?;
    model.train(&texts)?;
    model.save(&path)?;
    assert_eq!(NGramFrequencyContextualEntropy::load(&path)?, model);

    Ok(())
}
