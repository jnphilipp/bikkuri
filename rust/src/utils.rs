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

// Escape a string for use in a JSON-file.
pub fn escape<S: AsRef<str>>(unescaped: S) -> String {
    let mut escaped = String::with_capacity(unescaped.as_ref().len());
    for c in unescaped.as_ref().chars() {
        match c {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            '\u{08}' => escaped.push_str("\\b"),
            '\u{0C}' => escaped.push_str("\\f"),
            c if (c as u32) < 0x20 => escaped.push_str(&format!("\\u{:04x}", c as u32)),
            c => escaped.push(c),
        }
    }
    escaped
}

fn read_hex4<I: Iterator<Item = char>>(chars: &mut I) -> Result<u32, Error> {
    let mut value = 0u32;
    for _ in 0..4 {
        let c = chars.next().ok_or(Error::TruncatedUnicodeEscape)?;
        let digit = c.to_digit(16).ok_or_else(|| Error::InvalidHexDigit(c))?;
        value = (value << 4) | digit;
    }
    Ok(value)
}

/// Unescape a string from a JSON-file.
pub fn unescape<S: AsRef<str>>(escaped: &S) -> Result<String, Error> {
    let mut unescaped = String::with_capacity(escaped.as_ref().len());
    let mut chars = escaped.as_ref().chars().peekable();

    while let Some(c) = chars.next() {
        if c != '\\' {
            unescaped.push(c);
            continue;
        }
        match chars.next() {
            Some('"') => unescaped.push('"'),
            Some('\\') => unescaped.push('\\'),
            Some('/') => unescaped.push('/'),
            Some('n') => unescaped.push('\n'),
            Some('r') => unescaped.push('\r'),
            Some('t') => unescaped.push('\t'),
            Some('b') => unescaped.push('\u{08}'),
            Some('f') => unescaped.push('\u{0C}'),
            Some('u') => {
                let cp = read_hex4(&mut chars)?;
                if (0xD800..=0xDBFF).contains(&cp) {
                    // High surrogate: must be followed by a \uXXXX low surrogate.
                    if chars.next() != Some('\\') || chars.next() != Some('u') {
                        return Err(Error::UnpairedHighSurrogate(cp));
                    }
                    let low = read_hex4(&mut chars)?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(Error::InvalidLowSurrogate(low));
                    }
                    let scalar = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    unescaped.push(char::from_u32(scalar).ok_or(Error::InvalidCodePoint(cp))?);
                } else if (0xDC00..=0xDFFF).contains(&cp) {
                    return Err(Error::UnpairedLowSurrogate(cp));
                } else {
                    unescaped.push(char::from_u32(cp).ok_or(Error::InvalidCodePoint(cp))?);
                }
            }
            Some(other) => return Err(Error::InvalidEscape(other)),
            None => return Err(Error::TralingBackslash),
        }
    }
    Ok(unescaped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_escape() {
        assert_eq!(escape(r#"a"b"#), r#"a\"b"#);
        assert_eq!(escape(r#"a\nb"#), r#"a\\nb"#);
        assert_eq!(escape(r#"a\\b"#), r#"a\\\\b"#);
        assert_eq!(escape(r#"a\\"b"#), r#"a\\\\\"b"#);
    }

    #[test]
    fn test_escape_unescape() {
        let original = "hi \"there\"\n😀";
        assert_eq!(unescape(&escape(original)).unwrap(), original);
        let original = "hi\\:testäöüß´ds'";
        assert_eq!(unescape(&escape(original)).unwrap(), original);
    }
}
