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

use crate::errors::Error;

use std::collections::HashMap;
use std::sync::mpsc::{self, SendError};
use std::thread;

/// Calculate the contextual entropy for each word, based on the frequency of the words.
/// `context` defines the number of words used as context
/// Based on Wilcox et. al., Testing the Predictions of Surprisal Theory in 11 Languages, https://doi.org/10.1162/tacl a 00612
#[derive(Clone, Debug)]
pub struct ContextualEntropy {
    context: usize,
    counts: HashMap<String, i64>,
    suffix_counts: HashMap<String, HashMap<String, i64>>,
    entropy_values: HashMap<String, f64>,
}

impl ContextualEntropy {
    /// Create new ContextutalEntropy with given context, which needs to be at least 1.
    pub fn new(context: usize) -> Result<ContextualEntropy, Error> {
        if context == 0 {
            return Err(Error::EmptyContext);
        }
        Ok(ContextualEntropy {
            context,
            counts: HashMap::new(),
            suffix_counts: HashMap::new(),
            entropy_values: HashMap::new(),
        })
    }

    /// Get context.
    pub fn get_context(&self) -> &usize {
        &self.context
    }

    /// Get entropy values.
    pub fn get_entropy_values(&self) -> &HashMap<String, f64> {
        &self.entropy_values
    }

    /// Calculate the underlying frequencies for the later entropy calculations.
    /// Multiple calls will update the frequencies.
    pub fn fit<T, U, S: AsRef<str>>(&mut self, texts: &T) -> Result<(), Error>
    where
        U: Sync,
        S: AsRef<str> + Sync,
        for<'a> &'a T: IntoIterator<Item = &'a U>,
        for<'a> &'a U: IntoIterator<Item = &'a S>,
    {
        if self.context == 0 {
            return Err(Error::EmptyContext);
        }

        let context = self.context;
        let texts: Vec<&U> = texts.into_iter().collect();
        let num_workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .max(1);
        let chunk_size = (texts.len() / num_workers).max(10);

        thread::scope(|scope| -> Result<(), Error> {
            let (sender, receiver) =
                mpsc::channel::<(HashMap<String, i64>, HashMap<String, HashMap<String, i64>>)>();

            let handles: Vec<_> = texts
                .chunks(chunk_size)
                .map(|chunk| {
                    let sender = sender.clone();
                    scope.spawn(move || -> Result<(), SendError<(HashMap<String, i64>, HashMap<String, HashMap<String, i64>>)>> {
                        let mut counts: HashMap<String, i64> = HashMap::new();
                        let mut suffix_counts: HashMap<String, HashMap<String, i64>> = HashMap::new();
                        for text in chunk {
                            let mut padded: Vec<&str> = Vec::new();
                            padded.extend(std::iter::repeat("").take(context - 1));
                            padded.extend((*text).into_iter().map(|w| w.as_ref()));
                            padded.push("");
                            for (i, word) in padded.iter().enumerate() {
                                if word.is_empty() {
                                    continue;
                                }
                                *counts
                                    .entry(padded[i - (context - 1)..=i].join("_"))
                                    .or_insert(0) += 1;

                                let suffix = padded.get(i + 1).copied().unwrap_or("");
                                *suffix_counts
                                    .entry(padded[i - (context - 1)..=i].join("_"))
                                    .or_default()
                                    .entry(suffix.to_string())
                                    .or_insert(0) += 1;
                            }
                        }
                        sender.send((counts, suffix_counts))?;
                        Ok(())
                    })
                }).collect();

            drop(sender);

            for (pcounts, psuffix_counts) in receiver {
                for (word, count) in pcounts {
                    *self.counts.entry(word).or_insert(0) += count;
                }

                for (word, prefixes) in psuffix_counts {
                    let suffix = self.suffix_counts.entry(word).or_default();
                    for (prefix, count) in prefixes {
                        *suffix.entry(prefix).or_insert(0) += count;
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

        let items: Vec<(String, i64)> = self
            .counts
            .iter()
            .map(|(word, count)| (word.clone(), *count))
            .collect();
        let suffix_counts = &self.suffix_counts;
        let mut entropy_values: HashMap<String, f64> = HashMap::new();
        self.entropy_values = thread::scope(|scope| -> Result<HashMap<String, f64>, Error> {
            let (sender, receiver) = mpsc::channel::<HashMap<String, f64>>();

            let handles: Vec<_> = items
                .chunks(chunk_size)
                .map(|chunk| {
                    let sender = sender.clone();
                    scope.spawn(move || -> Result<(), SendError<HashMap<String, f64>>> {
                        let mut entropy_values: HashMap<String, f64> = HashMap::new();

                        for (word, word_count) in chunk {
                            entropy_values.insert(
                                word.clone(),
                                suffix_counts
                                    .get(word)
                                    .map(|prefixes| {
                                        prefixes
                                            .iter()
                                            .map(|(_prefix, &count)| {
                                                let p: f64 = (count as f64) / (*word_count as f64);
                                                if p > 0.0 { -(p * p.log2()) } else { 0.0 }
                                            })
                                            .sum()
                                    })
                                    .unwrap_or(0.0),
                            );
                        }

                        sender.send(entropy_values)?;
                        Ok(())
                    })
                })
                .collect();

            drop(sender);

            for pvalues in receiver {
                for (word, value) in pvalues {
                    entropy_values.insert(word, value);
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

            Ok(entropy_values)
        })?;

        Ok(())
    }

    /// Calculate the contextual entropy for each word in each given text.
    pub fn entropy<T, U, S: AsRef<str>>(
        &self,
        texts: &T,
    ) -> Result<Vec<Vec<(String, Option<f64>)>>, Error>
    where
        U: Sync,
        S: AsRef<str> + Sync,
        for<'a> &'a T: IntoIterator<Item = &'a U>,
        for<'a> &'a U: IntoIterator<Item = &'a S>,
    {
        if self.context == 0 {
            return Err(Error::EmptyContext);
        }
        if self.counts.is_empty() || self.suffix_counts.is_empty() || self.entropy_values.is_empty()
        {
            return Err(Error::ModelUntrained);
        }

        let context = self.context;
        let texts: Vec<&U> = texts.into_iter().collect();

        let num_workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            - 1;
        let chunk_size = (texts.len() / num_workers).max(10);
        thread::scope(|scope| -> Result<Vec<Vec<(String, Option<f64>)>>, Error> {
            let (sender, receiver) = mpsc::channel::<(usize, Vec<Vec<(String, Option<f64>)>>)>();

            let handles: Vec<_> = texts
                .chunks(chunk_size)
                .enumerate()
                .map(|(chunk_index, chunk)| {
                    let sender = sender.clone();
                    scope.spawn(
                        move || -> Result<(), SendError<(usize, Vec<Vec<(String, Option<f64>)>>)>> {
                            let mut entropy_texts: Vec<Vec<(String, Option<f64>)>> = vec![];
                            for text in chunk {
                                let mut entropy_text: Vec<(String, Option<f64>)> = vec![];
                                let mut padded: Vec<&str> = Vec::new();
                                padded.extend(std::iter::repeat("").take(context - 1));
                                padded.extend((*text).into_iter().map(|w| w.as_ref()));
                                padded.push("");
                                for (i, word) in padded.iter().enumerate() {
                                    if word.is_empty() {
                                        continue;
                                    }

                                    entropy_text.push(
                                        (
                                            word.to_string(),
                                            self.entropy_values.get(
                                                &padded[i - (context - 1)..=i].join("_")
                                            ).copied()
                                        )
                                    );
                                }
                                entropy_texts.push(entropy_text);
                            }
                            sender.send((chunk_index, entropy_texts))?;
                            Ok(())
                        },
                    )
                })
                .collect();

            drop(sender);

            let mut entropy_texts: Vec<Vec<(String, Option<f64>)>> = vec![vec![]; texts.len()];
            for (chunk_index, stexts) in receiver {
                for (j, stext) in stexts.into_iter().enumerate() {
                    let i = chunk_index * chunk_size + j;
                    entropy_texts[i] = stext;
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

            Ok(entropy_texts)
        })
    }
}

impl PartialEq for ContextualEntropy {
    fn eq(&self, other: &Self) -> bool {
        self.context == other.context
            && self.counts == other.counts
            && self.suffix_counts == other.suffix_counts
            && self.entropy_values == other.entropy_values
    }
}
