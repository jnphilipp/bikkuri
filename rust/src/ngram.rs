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
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::iter::repeat_n;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, SendError};
use std::thread;
use time::{UtcDateTime, format_description::well_known::Rfc3339};

/// Calculates the surprisal of words, using Shannon Information, based on n-gram frequency.
#[derive(Clone, Debug)]
pub struct NGramFrequencySurprisal {
    n: usize,
    counts: HashMap<String, i64>,
    suffix_counts: HashMap<String, HashMap<String, i64>>,
    meta: HashMap<String, String>,
}

impl NGramFrequencySurprisal {
    pub fn new(n: usize) -> Result<NGramFrequencySurprisal, Error> {
        if n == 0 {
            return Err(Error::ZeroNGram);
        }
        let now = UtcDateTime::now();
        let meta: HashMap<String, String> = HashMap::from([
            ("version".to_string(), env!("CARGO_PKG_VERSION").to_string()),
            ("created_at".to_string(), now.format(&Rfc3339).unwrap()),
        ]);
        Ok(NGramFrequencySurprisal {
            n,
            counts: HashMap::new(),
            suffix_counts: HashMap::new(),
            meta,
        })
    }

    /// Get n.
    pub fn get_n(&self) -> &usize {
        &self.n
    }

    /// Calculate the surprisal for each word in each given text.
    pub fn surprisal<T, U, S: AsRef<str>>(
        &self,
        texts: &T,
    ) -> Result<Vec<Vec<(String, f64)>>, Error>
    where
        U: Sync,
        S: AsRef<str> + Sync,
        for<'a> &'a T: IntoIterator<Item = &'a U>,
        for<'a> &'a U: IntoIterator<Item = &'a S>,
    {
        if self.n == 0 {
            return Err(Error::ZeroNGram);
        }
        if self.counts.is_empty() {
            return Err(Error::ModelUntrained);
        }

        let n = self.n;
        let prefix_count = |prefix: &String| -> f64 {
            self.suffix_counts
                .values()
                .map(|v| v.get(prefix).copied().unwrap_or(0) as f64)
                .sum()
        };
        let texts: Vec<&U> = texts.into_iter().collect();
        let total: f64 = self.counts.values().map(|&v| v as f64).sum();

        let num_workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .saturating_sub(1)
            .max(1);
        let chunk_size = texts.len().div_ceil(num_workers * 4).max(16);
        let chunks: Vec<&_> = texts.chunks(chunk_size).collect();
        let next_chunk = AtomicUsize::new(0);
        thread::scope(|scope| -> Result<Vec<Vec<(String, f64)>>, Error> {
            let (sender, receiver) = mpsc::channel::<(usize, Vec<Vec<(String, f64)>>)>();
            let handles: Vec<_> = (0..num_workers)
                .map(|_| {
                    let chunks_ref = &chunks;
                    let next = &next_chunk;
                    let sender = sender.clone();
                    scope.spawn(
                        move || -> Result<(), SendError<(usize, Vec<Vec<(String, f64)>>)>> {
                            loop {
                                let chunk_index = next.fetch_add(1, Ordering::Relaxed);
                                let Some(chunk) = chunks_ref.get(chunk_index) else {
                                    break;
                                };
                                let mut surprisal_texts: Vec<Vec<(String, f64)>> = vec![];
                                for text in *chunk {
                                    let mut surprisal_text = vec![];
                                    let mut parts: VecDeque<String> =
                                        repeat_n("_".to_string(), n - 1).collect();
                                    for word in *text {
                                        let p: f64;
                                        let w = word.as_ref().to_string();
                                        if self.n == 1 {
                                            if self.counts.contains_key(&w) {
                                                p = *self.counts.get(&w).unwrap() as f64 / total;
                                            } else {
                                                p = 1.0 / (total + 1.0);
                                            }
                                        } else {
                                            let prefix: String = parts
                                                .iter()
                                                .map(String::as_str)
                                                .collect::<Vec<_>>()
                                                .join("_");
                                            if self.suffix_counts.contains_key(&w)
                                                && self
                                                    .suffix_counts
                                                    .get(&w)
                                                    .unwrap()
                                                    .contains_key(&prefix)
                                            {
                                                p = *self
                                                    .suffix_counts
                                                    .get(&w)
                                                    .unwrap()
                                                    .get(&prefix)
                                                    .unwrap()
                                                    as f64
                                                    / prefix_count(&prefix);
                                            } else if self.suffix_counts.contains_key(&w) {
                                                p = *self.counts.get(&w).unwrap() as f64 / total;
                                            } else if prefix_count(&prefix) == 0.0 {
                                                p = 1.0 / (total + 1.0)
                                            } else {
                                                p = 1.0 / (prefix_count(&prefix) + 1.0);
                                            }
                                            parts.pop_front();
                                            parts.push_back(w.clone());
                                        }
                                        surprisal_text.push((w, -p.log2()));
                                    }
                                    surprisal_texts.push(surprisal_text);
                                }
                                sender.send((chunk_index, surprisal_texts))?;
                            }
                            Ok(())
                        },
                    )
                })
                .collect();

            drop(sender);

            let mut surprisal_texts: Vec<Vec<(String, f64)>> = vec![vec![]; texts.len()];
            for (chunk_index, stexts) in receiver {
                for (j, stext) in stexts.into_iter().enumerate() {
                    let i = chunk_index * chunk_size + j;
                    surprisal_texts[i] = stext;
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

            Ok(surprisal_texts)
        })
    }
}

impl Load for NGramFrequencySurprisal {}
impl Save for NGramFrequencySurprisal {}

impl Train for NGramFrequencySurprisal {
    /// Calculate the underlying frequencies for the later surprisal calculations.
    /// Multiple calls will update the frequencies.
    fn train<T, U, S: AsRef<str>>(&mut self, texts: &T) -> Result<(), Error>
    where
        U: Sync,
        S: AsRef<str> + Sync,
        for<'a> &'a T: IntoIterator<Item = &'a U>,
        for<'a> &'a U: IntoIterator<Item = &'a S>,
    {
        if self.n == 0 {
            return Err(Error::ZeroNGram);
        }

        let n = self.n;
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
                        loop {
                            let chunk_index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(chunk) = chunks_ref.get(chunk_index) else { break };
                            let mut counts: HashMap<String, i64> = HashMap::new();
                            let mut suffix_counts: HashMap<String, HashMap<String, i64>> = HashMap::new();
                            for text in *chunk {
                                let mut parts: VecDeque<String> = repeat_n("_".to_string(), n - 1).collect();
                                for word in *text {
                                    *counts
                                        .entry(word.as_ref().to_string())
                                        .or_insert(0) += 1;
                                    if n > 1 {
                                        let prefix: String = parts.iter().map(String::as_str).collect::<Vec<_>>().join("_");
                                        *suffix_counts
                                            .entry(word.as_ref().to_string())
                                            .or_default()
                                            .entry(prefix)
                                            .or_insert(0) += 1;
                                        parts.pop_front();
                                        parts.push_back(word.as_ref().to_string());
                                    }
                                }
                            }
                            sender.send((counts, suffix_counts))?;
                        }
                        Ok(())
                    })
                }).collect();

            drop(sender);

            for (counts, suffix_counts) in receiver {
                for (word, count) in counts {
                    *self.counts.entry(word).or_insert(0) += count;
                }

                for (word, prefixes) in suffix_counts {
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
        })
    }
}

impl fmt::Display for NGramFrequencySurprisal {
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

        write!(f, "}},\"n\":{},\"counts\":{{", self.n)?;
        let mut keys: Vec<String> = self.counts.clone().into_keys().collect();
        keys.sort_unstable();
        let mut iter = keys.iter().peekable();
        while let Some(key) = iter.next() {
            write!(f, "\"{}\":{}", key, self.counts[key])?;
            if !iter.peek().is_none() {
                write!(f, ",")?;
            }
        }

        write!(f, "}},\"suffix_counts\":{{")?;
        keys = self.suffix_counts.clone().into_keys().collect();
        keys.sort_unstable();
        let mut iter = keys.iter().peekable();
        while let Some(key) = iter.next() {
            write!(f, "\"{}\":{{", key)?;

            let mut skeys: Vec<String> = self.suffix_counts[key].clone().into_keys().collect();
            skeys.sort_unstable();
            let mut siter = skeys.iter().peekable();
            while let Some(skey) = siter.next() {
                write!(f, "\"{}\":{}", skey, self.suffix_counts[key][skey])?;
                if !siter.peek().is_none() {
                    write!(f, ",")?;
                }
            }

            write!(f, "}}")?;
            if !iter.peek().is_none() {
                write!(f, ",")?;
            }
        }

        write!(f, "}}}}")?;
        Ok(())
    }
}

impl FromStr for NGramFrequencySurprisal {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let re = Regex::new(
            r#"^\{"__meta__":(?<meta>\{.*\}),"n":(?<n>\d+),\"counts\":(?<counts>\{.*\}),\"suffix_counts\":(?<suffix_counts>\{.*\})\}\s*$"#,
        )?;

        match re.captures(s) {
            Some(caps) => {
                let n: usize = caps["n"].parse()?;
                if n == 0 {
                    return Err(Error::ZeroNGram);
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

                if n > 1
                    && (counts.len() != suffix_counts.len()
                        || !counts.keys().all(|k| suffix_counts.contains_key(k)))
                {
                    return Err(Error::UnrecognisedFormat);
                } else if n == 1 && suffix_counts.len() > 0 {
                    return Err(Error::UnrecognisedFormat);
                }

                Ok(NGramFrequencySurprisal {
                    n,
                    counts,
                    suffix_counts,
                    meta,
                })
            }
            None => {
                let re = Regex::new(r#"^\{"#)?;
                if re.is_match(s) {
                    let re = Regex::new(r#"^\{"__meta__":"#)?;
                    if re.is_match(s) {
                        let re = Regex::new(r#"^\{"__meta__":.+?,"n":"#)?;
                        if re.is_match(s) {
                            let re = Regex::new(r#"^\{"__meta__":.+?,"n":\d+,"counts":"#)?;
                            if re.is_match(s) {
                                let re = Regex::new(
                                    r#"^\{"__meta__":.+?,"n":\d+,"counts":.+?,"suffix_counts":"#,
                                )?;
                                if re.is_match(s) {
                                    Err(Error::UnrecognisedFormat)
                                } else {
                                    Err(Error::MissingKey("suffix_counts".to_string()))
                                }
                            } else {
                                Err(Error::MissingKey("counts".to_string()))
                            }
                        } else {
                            Err(Error::MissingKey("n".to_string()))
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

impl PartialEq for NGramFrequencySurprisal {
    fn eq(&self, other: &Self) -> bool {
        self.n == other.n
            && self.counts == other.counts
            && self.suffix_counts == other.suffix_counts
    }
}
