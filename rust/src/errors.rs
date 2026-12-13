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

use regex;
use std::error;
use std::fmt;
use std::io;
use std::num::ParseFloatError;
use std::num::ParseIntError;

/// Error
#[derive(Debug)]
pub enum Error {
    EmptyContext,
    Io(io::Error),
    InvalidCodePoint(u32),
    InvalidEscape(char),
    InvalidHexDigit(char),
    InvalidLowSurrogate(u32),
    Message(String),
    MissingKey(String),
    ModelUntrained,
    ParseFloat(ParseFloatError),
    ParseInt(ParseIntError),
    Regex(regex::Error),
    TralingBackslash,
    TruncatedUnicodeEscape,
    UnpairedHighSurrogate(u32),
    UnpairedLowSurrogate(u32),
    UnrecognisedFormat,
    WorkerPanicked,
    WorkerSend,
    ZeroNGram,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::EmptyContext => write!(f, "Context cannot be empty."),
            Error::Io(e) => e.fmt(f),
            Error::InvalidCodePoint(value) => write!(f, "Invalid code point {value}."),
            Error::InvalidEscape(value) => write!(f, "Invalid escape {value}."),
            Error::InvalidHexDigit(digit) => write!(f, "Invalud hex digit {digit}."),
            Error::InvalidLowSurrogate(value) => write!(f, "Invalid low surrogate {value}"),
            Error::Message(msg) => write!(f, "{}", msg),
            Error::MissingKey(key) => write!(f, "Missing value for {key}."),
            Error::ModelUntrained => write!(f, "The model is untrained and cannot be used yet."),
            Error::ParseFloat(e) => e.fmt(f),
            Error::ParseInt(e) => e.fmt(f),
            Error::Regex(e) => e.fmt(f),
            Error::TralingBackslash => write!(f, "Trailing backslash."),
            Error::TruncatedUnicodeEscape => write!(f, "Truncated \\u escape."),
            Error::UnpairedHighSurrogate(value) => write!(f, "Unpaired high surrogate {value}"),
            Error::UnpairedLowSurrogate(value) => write!(f, "Unpaired low surrogate {value}"),
            Error::UnrecognisedFormat => write!(f, "Unrecognised format."),
            Error::WorkerPanicked => write!(f, "A worker panicked."),
            Error::WorkerSend => write!(f, "One or more workers failed to send their results."),
            Error::ZeroNGram => write!(f, "N-gram needs to be non zero."),
        }
    }
}

impl error::Error for Error {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match *self {
            Error::EmptyContext => None,
            Error::Io(ref e) => Some(e),
            Error::InvalidCodePoint(_) => None,
            Error::InvalidEscape(_) => None,
            Error::InvalidHexDigit(_) => None,
            Error::InvalidLowSurrogate(_) => None,
            Error::Message(_) => None,
            Error::MissingKey(_) => None,
            Error::ModelUntrained => None,
            Error::ParseFloat(ref e) => Some(e),
            Error::ParseInt(ref e) => Some(e),
            Error::Regex(ref e) => Some(e),
            Error::TralingBackslash => None,
            Error::TruncatedUnicodeEscape => None,
            Error::UnpairedHighSurrogate(_) => None,
            Error::UnpairedLowSurrogate(_) => None,
            Error::UnrecognisedFormat => None,
            Error::WorkerPanicked => None,
            Error::WorkerSend => None,
            Error::ZeroNGram => None,
        }
    }
}

impl From<regex::Error> for Error {
    fn from(err: regex::Error) -> Error {
        Error::Regex(err)
    }
}

impl From<ParseFloatError> for Error {
    fn from(err: ParseFloatError) -> Error {
        Error::ParseFloat(err)
    }
}

impl From<ParseIntError> for Error {
    fn from(err: ParseIntError) -> Error {
        Error::ParseInt(err)
    }
}

impl From<String> for Error {
    fn from(err: String) -> Error {
        Error::Message(err)
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Error {
        Error::Io(err)
    }
}
