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
use crate::traits::{Load, Save, Train};
use crate::utils::{escape, unescape};

use regex::Regex;
use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, SendError};
use std::thread;
use time::{UtcDateTime, format_description::well_known::Rfc3339};

/// Calculate the contextual entropy for each word, based on the frequency of the words.
/// `context` defines the number of words used as context (n-grams)
/// Based on Wilcox et. al., Testing the Predictions of Surprisal Theory in 11 Languages, https://doi.org/10.1162/tacl a 00612
#[derive(Clone, Debug)]
pub struct NGramFrequencyContextualEntropy {
    context: usize,
    counts: HashMap<String, i64>,
    suffix_counts: HashMap<String, HashMap<String, i64>>,
    entropy_values: HashMap<String, f64>,
    meta: HashMap<String, String>,
}

impl NGramFrequencyContextualEntropy {
    /// Create new contextutal entropy with given context, which needs to be at least 1.
    pub fn new(context: usize) -> Result<NGramFrequencyContextualEntropy, Error> {
        if context == 0 {
            return Err(Error::EmptyContext);
        }
        let now = UtcDateTime::now();
        let meta: HashMap<String, String> = HashMap::from([
            ("version".to_string(), env!("CARGO_PKG_VERSION").to_string()),
            ("created_at".to_string(), now.format(&Rfc3339).unwrap()),
        ]);
        Ok(NGramFrequencyContextualEntropy {
            context,
            counts: HashMap::new(),
            suffix_counts: HashMap::new(),
            entropy_values: HashMap::new(),
            meta,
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
            .saturating_sub(1)
            .max(1);
        let chunk_size = texts.len().div_ceil(num_workers * 4).max(16);
        let chunks: Vec<&_> = texts.chunks(chunk_size).collect();
        let next_chunk = AtomicUsize::new(0);
        thread::scope(|scope| -> Result<Vec<Vec<(String, Option<f64>)>>, Error> {
            let (sender, receiver) = mpsc::channel::<(usize, Vec<Vec<(String, Option<f64>)>>)>();
            let handles: Vec<_> = (0..num_workers)
                .map(|_| {
                    let chunks_ref = &chunks;
                    let next = &next_chunk;
                    let sender = sender.clone();
                    scope.spawn(
                        move || -> Result<(), SendError<(usize, Vec<Vec<(String, Option<f64>)>>)>> {
                        loop {
                            let chunk_index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(chunk) = chunks_ref.get(chunk_index) else { break };
                            let mut entropy_texts: Vec<Vec<(String, Option<f64>)>> = vec![];
                            for text in *chunk {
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
                        }
                        Ok(())
                    })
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

impl Load for NGramFrequencyContextualEntropy {}
impl Save for NGramFrequencyContextualEntropy {}

impl Train for NGramFrequencyContextualEntropy {
    /// Calculate the underlying frequencies for the later entropy calculations.
    /// Multiple calls will update the frequencies.
    fn train<T, U, S: AsRef<str>>(&mut self, texts: &T) -> Result<(), Error>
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
            .saturating_sub(1)
            .max(1);
        let chunk_size = texts.len().div_ceil(num_workers * 4).max(16);
        let chunks: Vec<&_> = texts.chunks(chunk_size).collect();
        let next_chunk = AtomicUsize::new(0);
        thread::scope(|scope| -> Result<(), Error> {
            let (sender, receiver) =
                mpsc::channel::<(HashMap<String, i64>, HashMap<String, HashMap<String, i64>>)>();
            let handles: Vec<_> = (0..num_workers)
                .map(|_| {
                    let chunks_ref = &chunks;
                    let next = &next_chunk;
                    let sender = sender.clone();
                    scope.spawn(move || -> Result<(), SendError<(HashMap<String, i64>, HashMap<String, HashMap<String, i64>>)>> {
                        let mut counts: HashMap<String, i64> = HashMap::new();
                        let mut suffix_counts: HashMap<String, HashMap<String, i64>> = HashMap::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            let Some(chunk) = chunks_ref.get(idx) else { break };
                            for text in *chunk {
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

        let chunk_size = texts.len().div_ceil(num_workers * 4).max(16);
        let items: Vec<(String, i64)> = self
            .counts
            .iter()
            .map(|(word, count)| (word.clone(), *count))
            .collect();
        let chunks: Vec<&[(String, i64)]> = items.chunks(chunk_size).collect();
        let next_chunk = AtomicUsize::new(0);
        let suffix_counts = &self.suffix_counts;
        self.entropy_values = thread::scope(|scope| -> Result<HashMap<String, f64>, Error> {
            let (sender, receiver) = mpsc::channel::<HashMap<String, f64>>();
            let handles: Vec<_> = (0..num_workers)
                .map(|_| {
                    let chunks_ref = &chunks;
                    let next = &next_chunk;
                    let sender = sender.clone();
                    scope.spawn(move || -> Result<(), SendError<HashMap<String, f64>>> {
                        loop {
                            let chunk_index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(chunk) = chunks_ref.get(chunk_index) else {
                                break;
                            };
                            let mut entropy_values: HashMap<String, f64> = HashMap::new();
                            for (word, word_count) in *chunk {
                                entropy_values.insert(
                                    word.clone(),
                                    suffix_counts
                                        .get(word)
                                        .map(|prefixes| {
                                            prefixes
                                                .iter()
                                                .map(|(_prefix, &count)| {
                                                    let p: f64 =
                                                        (count as f64) / (*word_count as f64);
                                                    if p > 0.0 { -(p * p.log2()) } else { 0.0 }
                                                })
                                                .sum()
                                        })
                                        .unwrap_or(0.0),
                                );
                            }
                            sender.send(entropy_values)?;
                        }
                        Ok(())
                    })
                })
                .collect();

            drop(sender);

            let mut entropy_values = HashMap::new();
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
}

impl fmt::Display for NGramFrequencyContextualEntropy {
    /// Display a n-gram frequency surprisal as a JSON str.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{{\"__meta__\":{{")?;
        let mut keys: Vec<String> = self.meta.clone().into_keys().collect();
        keys.sort_unstable();
        let mut iter = keys.iter().peekable();
        while let Some(key) = iter.next() {
            write!(
                f,
                "\"{}\":\"{}\"",
                escape(key),
                escape(self.meta.get(key).unwrap())
            )?;
            if !iter.peek().is_none() {
                write!(f, ",")?;
            }
        }

        write!(f, "}},\"context\":{},\"counts\":{{", self.context)?;
        let mut keys: Vec<String> = self.counts.clone().into_keys().collect();
        keys.sort_unstable();
        let mut iter = keys.iter().peekable();
        while let Some(key) = iter.next() {
            write!(f, "\"{}\":{}", escape(key), self.counts.get(key).unwrap())?;
            if !iter.peek().is_none() {
                write!(f, ",")?;
            }
        }

        write!(f, "}},\"suffix_counts\":{{")?;
        keys = self.suffix_counts.clone().into_keys().collect();
        keys.sort_unstable();
        let mut iter = keys.iter().peekable();
        while let Some(key) = iter.next() {
            write!(f, "\"{}\":{{", escape(key))?;

            let mut skeys: Vec<String> = self
                .suffix_counts
                .get(key)
                .unwrap()
                .clone()
                .into_keys()
                .collect();
            skeys.sort_unstable();
            let mut siter = skeys.iter().peekable();
            while let Some(skey) = siter.next() {
                write!(
                    f,
                    "\"{}\":{}",
                    escape(skey),
                    self.suffix_counts.get(key).unwrap().get(skey).unwrap()
                )?;
                if !siter.peek().is_none() {
                    write!(f, ",")?;
                }
            }

            write!(f, "}}")?;
            if !iter.peek().is_none() {
                write!(f, ",")?;
            }
        }

        write!(f, "}},\"entropy_values\":{{")?;
        let mut keys: Vec<String> = self.entropy_values.clone().into_keys().collect();
        keys.sort_unstable();
        let mut iter = keys.iter().peekable();
        while let Some(key) = iter.next() {
            write!(
                f,
                "\"{}\":{}",
                escape(key),
                self.entropy_values.get(key).unwrap()
            )?;
            if !iter.peek().is_none() {
                write!(f, ",")?;
            }
        }

        write!(f, "}}}}")?;
        Ok(())
    }
}

impl FromStr for NGramFrequencyContextualEntropy {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let re = Regex::new(
            r#"^\{"__meta__":(?<meta>\{.*\}),"context":(?<context>\d+),"counts":(?<counts>\{.*\}),"suffix_counts":(?<suffix_counts>\{.*\}),"entropy_values":(?<entropy_values>\{.*\})\}\s*$"#,
        )?;

        match re.captures(s) {
            Some(caps) => {
                let context: usize = caps["context"].parse()?;
                if context == 0 {
                    return Err(Error::EmptyContext);
                }

                let mut meta: HashMap<String, String> = HashMap::new();
                let re = Regex::new(
                    r#""(?<key>(?:\\\\\"|[^"])*?)":"(?<value>(?:\\\\\"|[^"])*?)"(,|\})"#,
                )?;
                for (_, [key, value, _]) in re.captures_iter(&caps["meta"]).map(|c| c.extract()) {
                    meta.insert(unescape(&key)?, unescape(&value)?);
                }

                let num_workers = thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(2)
                    .saturating_sub(1)
                    .max(1);

                let re = Regex::new(r#""(?<word>(?:\\\\\"|[^"])*?)":(?<count>\d+)(,|\})"#)?;
                let matches: Vec<_> = re
                    .captures_iter(&caps["counts"])
                    .map(|c| c.extract())
                    .collect();
                let chunk_size = matches.len().div_ceil(num_workers * 4).max(16);
                let chunks: Vec<&_> = matches.chunks(chunk_size).collect();
                let next_chunk = AtomicUsize::new(0);
                let counts: HashMap<String, i64> =
                    thread::scope(|scope| -> Result<HashMap<String, i64>, Error> {
                        let handles: Vec<_> = (0..num_workers)
                            .map(|_| {
                                let chunks_ref = &chunks;
                                let next = &next_chunk;
                                scope.spawn(move || -> Result<HashMap<String, i64>, Error> {
                                    let mut counts: HashMap<String, i64> = HashMap::new();
                                    loop {
                                        let chunk_index = next.fetch_add(1, Ordering::Relaxed);
                                        let Some(chunk) = chunks_ref.get(chunk_index) else {
                                            break;
                                        };
                                        for (_, [word, count, _]) in *chunk {
                                            *counts.entry(unescape(&word)?).or_insert(0) +=
                                                count.parse::<i64>()?;
                                        }
                                    }
                                    Ok(counts)
                                })
                            })
                            .collect();
                        let mut counts: HashMap<String, i64> = HashMap::new();
                        for handle in handles {
                            let chunk_counts =
                                handle.join().map_err(|_| Error::WorkerPanicked)??;
                            counts.extend(chunk_counts);
                        }
                        Ok(counts)
                    })?;

                let counts_ref = &counts;
                let re =
                    Regex::new(r#""(?<word>(?:\\\\\"|[^"])*?)":\{(?<suffixes>[^\}]*)\}(,|\})"#)?;
                let matches: Vec<_> = re
                    .captures_iter(&caps["suffix_counts"])
                    .map(|c| c.extract())
                    .collect();
                let chunk_size = matches.len().div_ceil(num_workers * 4).max(16);
                let chunks: Vec<&_> = matches.chunks(chunk_size).collect();
                let next_chunk = AtomicUsize::new(0);
                let re = &Regex::new(r#""(?<suffix>(?:\\\\\"|[^"])*?)":(?<count>\d+)(,|$)"#)?;
                let suffix_counts: HashMap<String, HashMap<String, i64>> = thread::scope(
                    |scope| -> Result<HashMap<String, HashMap<String, i64>>, Error> {
                        let handles: Vec<_> = (0..num_workers)
                        .map(|_| {
                            let chunks_ref = &chunks;
                            let next = &next_chunk;
                            scope.spawn(move || -> Result<HashMap<String, HashMap<String, i64>>, Error> {
                                let mut suffix_counts: HashMap<String, HashMap<String, i64>> = HashMap::new();
                                loop {
                                    let chunk_index = next.fetch_add(1, Ordering::Relaxed);
                                    let Some(chunk) = chunks_ref.get(chunk_index) else { break };
                                    for (_, [word, suffixes, _]) in *chunk {
                                        let word = unescape(word)?;
                                        if !counts_ref.contains_key(&word) {
                                            return Err(Error::MissingKey(word));
                                        }

                                        let mut scounts: HashMap<String, i64> = HashMap::new();
                                        for (_, [suffix, count, _]) in re.captures_iter(&suffixes).map(|c| c.extract())
                                        {
                                            scounts.insert(unescape(&suffix)?, count.parse::<i64>()?);
                                        }
                                        suffix_counts.insert(word, scounts);
                                    }
                                }
                                Ok(suffix_counts)
                            })
                        })
                        .collect();
                        let mut suffix_counts: HashMap<String, HashMap<String, i64>> =
                            HashMap::new();
                        for handle in handles {
                            let chunk_suffix_counts =
                                handle.join().map_err(|_| Error::WorkerPanicked)??;
                            suffix_counts.extend(chunk_suffix_counts);
                        }
                        Ok(suffix_counts)
                    },
                )?;

                let re = Regex::new(r#""(?<word>(?:\\\\\"|[^"])*?)":(?<entropy>[-\d\.]+)(,|\})"#)?;
                let matches: Vec<_> = re
                    .captures_iter(&caps["entropy_values"])
                    .map(|c| c.extract())
                    .collect();
                let chunk_size = matches.len().div_ceil(num_workers * 4).max(16);
                let chunks: Vec<&_> = matches.chunks(chunk_size).collect();
                let next_chunk = AtomicUsize::new(0);
                let entropy_values: HashMap<String, f64> =
                    thread::scope(|scope| -> Result<HashMap<String, f64>, Error> {
                        let handles: Vec<_> = (0..num_workers)
                            .map(|_| {
                                let chunks_ref = &chunks;
                                let next = &next_chunk;
                                scope.spawn(move || -> Result<HashMap<String, f64>, Error> {
                                    let mut entropy_values: HashMap<String, f64> = HashMap::new();
                                    loop {
                                        let chunk_index = next.fetch_add(1, Ordering::Relaxed);
                                        let Some(chunk) = chunks_ref.get(chunk_index) else {
                                            break;
                                        };
                                        for (_, [word, entropy, _]) in *chunk {
                                            *entropy_values
                                                .entry(unescape(&word)?)
                                                .or_insert(0.) += entropy.parse::<f64>()?;
                                        }
                                    }
                                    Ok(entropy_values)
                                })
                            })
                            .collect();
                        let mut entropy_values: HashMap<String, f64> = HashMap::new();
                        for handle in handles {
                            let chunk_entropy_values =
                                handle.join().map_err(|_| Error::WorkerPanicked)??;
                            entropy_values.extend(chunk_entropy_values);
                        }
                        Ok(entropy_values)
                    })?;

                if counts.len() != suffix_counts.len()
                    || !counts.keys().all(|k| suffix_counts.contains_key(k))
                {
                    return Err(Error::UnrecognisedFormat);
                } else if (counts.len() == 0 && entropy_values.len() > 0)
                    || (counts.len() > 0 && entropy_values.len() == 0)
                {
                    return Err(Error::UnrecognisedFormat);
                }

                Ok(NGramFrequencyContextualEntropy {
                    context,
                    counts,
                    suffix_counts,
                    entropy_values,
                    meta,
                })
            }
            None => {
                let re = Regex::new(r#"^\{"#)?;
                if re.is_match(s) {
                    let re = Regex::new(r#"^\{"__meta__":"#)?;
                    if re.is_match(s) {
                        let re = Regex::new(r#"^\{"__meta__":.+?,"context":"#)?;
                        if re.is_match(s) {
                            let re = Regex::new(r#"^\{"__meta__":.+?,"context":\d+,"counts":"#)?;
                            if re.is_match(s) {
                                let re = Regex::new(
                                    r#"^\{"__meta__":.+?,"context":\d+,"counts":.+?,"suffix_counts":"#,
                                )?;
                                if re.is_match(s) {
                                    let re = Regex::new(
                                        r#"^\{"__meta__":.+?,"context":\d+,"counts":.+?,"suffix_counts":.+?,"entropy_values":"#,
                                    )?;
                                    if re.is_match(s) {
                                        Err(Error::UnrecognisedFormat)
                                    } else {
                                        Err(Error::MissingKey("entropy_values".to_string()))
                                    }
                                } else {
                                    Err(Error::MissingKey("suffix_counts".to_string()))
                                }
                            } else {
                                Err(Error::MissingKey("counts".to_string()))
                            }
                        } else {
                            Err(Error::MissingKey("context".to_string()))
                        }
                    } else {
                        Err(Error::MissingKey("__meta__".to_string()))
                    }
                } else {
                    Err(Error::UnrecognisedFormat)
                }
            }
        }
    }
}

impl PartialEq for NGramFrequencyContextualEntropy {
    fn eq(&self, other: &Self) -> bool {
        self.context == other.context
            && self.meta == other.meta
            && self.counts == other.counts
            && self.suffix_counts == other.suffix_counts
            && self.entropy_values == other.entropy_values
    }
}
