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

use std::collections::HashMap;
use std::sync::mpsc::{self, SendError};
use std::thread;

pub use errors::Error;
pub use ngram::NGramFrequencySurprisal;

pub mod errors;
pub mod ngram;

/// Calculate the contextual entropy for each word, based on the frequency of the words.
/// `context` defines the number of words used as context
/// Based on Wilcox et. al., Testing the Predictions of Surprisal Theory in 11 Languages, https://doi.org/10.1162/tacl a 00612
pub fn contextual_entropy<T, U, S: AsRef<str>>(
    texts: &T,
    context: usize,
) -> Result<HashMap<String, f64>, Error>
where
    U: Sync,
    S: AsRef<str> + Sync,
    for<'a> &'a T: IntoIterator<Item = &'a U>,
    for<'a> &'a U: IntoIterator<Item = &'a S>,
{
    if context == 0 {
        return Err(Error::EmptyContext);
    }

    let texts: Vec<&U> = texts.into_iter().collect();
    let num_workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .max(1);
    let chunk_size = (texts.len() / num_workers).max(10);

    // word frequencies
    let mut counts: HashMap<String, f64> = HashMap::new();
    // for each word (prefix) all suffixes with their frequencies
    let mut suffix_counts: HashMap<String, HashMap<String, f64>> = HashMap::new();
    thread::scope(|scope| -> Result<(), Error> {
        let (sender, receiver) =
            mpsc::channel::<(HashMap<String, f64>, HashMap<String, HashMap<String, f64>>)>();

        let handles: Vec<_> = texts
            .chunks(chunk_size)
            .map(|chunk| {
                let sender = sender.clone();
                scope.spawn(move || -> Result<(), SendError<(HashMap<String, f64>, HashMap<String, HashMap<String, f64>>)>> {
                    let mut counts: HashMap<String, f64> = HashMap::new();
                    let mut suffix_counts: HashMap<String, HashMap<String, f64>> = HashMap::new();
                    for text in chunk {
                        for(i,  word) in (*text).into_iter().enumerate() {
                            *counts
                                .entry(word.as_ref().to_string())
                                .or_insert(0.) += 1.;

                            let suffix: String = (*text)
                                .into_iter()
                                .skip(i + 1)
                                .take(context)
                                .map(|w| w.as_ref())
                                .collect::<Vec<_>>()
                                .join("_");
                            *suffix_counts
                                .entry(word.as_ref().to_string())
                                .or_default()
                                .entry(suffix)
                                .or_insert(0.) += 1.;
                        }
                    }
                    sender.send((counts, suffix_counts))?;
                    Ok(())
                })
            }).collect();

        drop(sender);

        for (pcounts, psuffix_counts) in receiver {
            for (word, count) in pcounts {
                *counts.entry(word).or_insert(0.) += count;
            }

            for (word, prefixes) in psuffix_counts {
                let suffix = suffix_counts.entry(word).or_default();
                for (prefix, count) in prefixes {
                    *suffix.entry(prefix).or_insert(0.) += count;
                }
            }
        }

        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(_send_error)) => {
                    return Err(Error::WorkerSend);
                }
                Err(_panic_payload) => {
                    return Err(Error::WorkerPanicked);
                }
            }
        }

        Ok(())
    })?;

    let items: Vec<(String, f64)> = counts
        .iter()
        .map(|(word, count)| (word.clone(), *count))
        .collect();
    let suffix_counts = &suffix_counts;
    let mut values: HashMap<String, f64> = HashMap::new();
    thread::scope(|scope| -> Result<HashMap<String, f64>, Error> {
        let (sender, receiver) = mpsc::channel::<HashMap<String, f64>>();

        let handles: Vec<_> = items
            .chunks(chunk_size)
            .map(|chunk| {
                let sender = sender.clone();
                scope.spawn(move || -> Result<(), SendError<HashMap<String, f64>>> {
                    let mut values: HashMap<String, f64> = HashMap::new();

                    for (word, word_count) in chunk {
                        values.insert(
                            word.clone(),
                            suffix_counts
                                .get(word)
                                .map(|prefixes| {
                                    prefixes
                                        .iter()
                                        .map(|(_prefix, &count)| {
                                            let p = count / word_count;
                                            if p > 0.0 { -(p * p.log2()) } else { 0.0 }
                                        })
                                        .sum()
                                })
                                .unwrap_or(0.0),
                        );
                    }

                    sender.send(values)?;
                    Ok(())
                })
            })
            .collect();

        drop(sender);

        for pvalues in receiver {
            for (word, value) in pvalues {
                values.insert(word, value);
            }
        }

        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(_send_error)) => {
                    return Err(Error::WorkerSend);
                }
                Err(_panic_payload) => {
                    return Err(Error::WorkerPanicked);
                }
            }
        }

        Ok(values)
    })
}
