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
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::str::FromStr;

/// Load from a file and parse using `FromStr`.
pub trait Load: Sized + FromStr {
    fn load(path: &Path) -> Result<Self, Error>
    where
        Error: From<Self::Err>,
    {
        let raw = std::fs::read(path)?;
        let contents = {
            let mut gz = GzDecoder::new(&raw[..]);
            if gz.header().is_some() {
                let mut s = String::new();
                gz.read_to_string(&mut s)?;
                s
            } else {
                String::from_utf8(raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            }
        };
        Ok(contents.parse::<Self>()?)
    }
}

/// Save to a file using `fmt::Display` representation.
pub trait Save: fmt::Display {
    /// Save to a file.
    fn save(&self, path: &Path) -> io::Result<()> {
        let mut file = File::create(path)?;
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
        {
            let mut encoder = GzEncoder::new(file, Compression::default());
            write!(encoder, "{}", self)?;
            encoder.finish()?;
        } else {
            write!(file, "{}", self)?;
        }

        Ok(())
    }
}

/// Add train function.
pub trait Train {
    fn train<T, U, S: AsRef<str>>(&mut self, texts: &T) -> Result<(), Error>
    where
        U: Sync,
        S: AsRef<str> + Sync,
        for<'a> &'a T: IntoIterator<Item = &'a U>,
        for<'a> &'a U: IntoIterator<Item = &'a S>;
}
