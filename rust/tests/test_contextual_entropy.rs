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
#[macro_use]
extern crate approx;

use bikkuri::contextual_entropy;
use std::error;
use std::fs::File;
use std::io::{self, BufRead, BufReader};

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
fn test_contextual_entropy() -> Result<(), Box<dyn error::Error>> {
    let texts = vec![
        vec!["lorem", "ipsum", "doloret", "sit", "amet"],
        vec!["sit", "amet", "lorem"],
        vec!["lorem", "doloret", "amet"],
        vec!["ipsum", "sit", "amet"],
        vec!["doloret", "sit", "amet"],
        vec!["lorem", "ipsum", "doloret", "sit", "amet"],
        vec!["lorem", "ipsum", "sit", "amet", "sit", "amet"],
        vec!["amet", "doloret", "lorem", "amet"],
        vec!["ipsum", "sit", "amet", "doloret"],
        vec!["lorem", "doloret", "amet", "ipsum"],
    ];
    // context = 1
    let values = contextual_entropy(&texts, 1)?;
    assert_relative_eq!(
        *values.get("lorem").unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("ipsum").unwrap(),
        1.4591479170272448,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("doloret").unwrap(),
        1.8423709931771084,
        epsilon = 1e-9
    );
    assert_eq!(*values.get("sit").unwrap(), 0.);
    assert_relative_eq!(
        *values.get("amet").unwrap(),
        1.780672129520887,
        epsilon = 1e-9
    );

    // context = 2
    let values = contextual_entropy(&texts, 2)?;
    assert_relative_eq!(
        *values.get("lorem").unwrap(),
        2.235926350629032,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("ipsum").unwrap(),
        1.4591479170272446,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("doloret").unwrap(),
        2.1280852788913944,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("sit").unwrap(),
        1.5487949406953985,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("amet").unwrap(),
        1.9473387961875537,
        epsilon = 1e-9
    );

    // context = 3
    let values = contextual_entropy(&texts, 3)?;
    assert_relative_eq!(
        *values.get("lorem").unwrap(),
        2.5216406363433186,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("ipsum").unwrap(),
        2.2516291673878226,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("doloret").unwrap(),
        2.1280852788913944,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("sit").unwrap(),
        1.5487949406953985,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("amet").unwrap(),
        1.9473387961875537,
        epsilon = 1e-9
    );

    let texts = read_sentences()?;
    // context = 1
    let start = std::time::Instant::now();
    let values = contextual_entropy(&texts, 1)?;
    println!(
        "  contextual entropy runtime for eng_news_2025_100K with context=1: {:?}",
        start.elapsed()
    );
    assert_relative_eq!(
        *values.get("million").unwrap(),
        6.882494248556106,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("as").unwrap(),
        7.489671601289207,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("report").unwrap(),
        5.81250689264506,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("problem").unwrap(),
        4.956215857964339,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("we").unwrap(),
        6.4480505105172785,
        epsilon = 1e-9
    );

    // context = 2
    let start = std::time::Instant::now();
    let values = contextual_entropy(&texts, 2)?;
    println!(
        "  contextual entropy runtime for eng_news_2025_100K with context=2: {:?}",
        start.elapsed()
    );
    assert_relative_eq!(
        *values.get("million").unwrap(),
        8.756642614860082,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("as").unwrap(),
        12.031848623450957,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("report").unwrap(),
        7.682049196312378,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("problem").unwrap(),
        6.449930704285283,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("we").unwrap(),
        10.796571153014252,
        epsilon = 1e-9
    );

    // context = 3
    let start = std::time::Instant::now();
    let values = contextual_entropy(&texts, 3)?;
    println!(
        "  contextual entropy runtime for eng_news_2025_100K with context=3: {:?}",
        start.elapsed()
    );
    assert_relative_eq!(
        *values.get("million").unwrap(),
        9.02219225247866,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("as").unwrap(),
        13.05313236711925,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("report").unwrap(),
        8.65880756596732,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("problem").unwrap(),
        6.711890170778621,
        epsilon = 1e-9
    );
    assert_relative_eq!(
        *values.get("we").unwrap(),
        12.330019963035356,
        epsilon = 1e-9
    );

    Ok(())
}
